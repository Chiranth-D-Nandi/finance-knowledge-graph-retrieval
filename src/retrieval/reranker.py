"""Cross-Encoder Reranker supporting BAAI/bge-reranker-v2-m3 and MS-MARCO models (PyTorch or ONNX)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import settings
from src.retrieval.embeddings import resolve_device

logger = logging.getLogger("fin_nexus.reranker")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class CrossEncoderReranker:
    """
    Joint Cross-Encoder Reranker (default: BAAI/bge-reranker-v2-m3).
    Supports 'torch' (eager PyTorch), 'onnx' (quantized CPU ONNX Runtime, ~271 MB RSS
    on ms-marco-MiniLM-L-6-v2 without PyTorch), 'none' (RRF pass-through), or 'auto'.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        backend: Optional[str] = None,
    ):
        self.model_name = model_name or settings.RERANKER_MODEL
        self.device = resolve_device(device)
        self.backend = (backend or settings.RERANKER_BACKEND or "auto").lower()
        self._model: Any = None
        self._onnx_session: Any = None
        self._onnx_tokenizer: Any = None

    def _resolve_backend(self) -> str:
        if self.backend in {"onnx", "torch", "none"}:
            return self.backend
        # 'auto': prefer torch if already installed & not explicitly disabled; else onnxruntime
        try:
            import sentence_transformers  # noqa: F401
            import torch  # noqa: F401

            return "torch"
        except ImportError:
            try:
                import onnxruntime  # noqa: F401
                import tokenizers  # noqa: F401

                return "onnx"
            except ImportError:
                logger.warning("Neither torch nor onnxruntime installed; falling back to RERANKER_BACKEND=none.")
                return "none"

    def _get_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder reranker '%s' on %s...", self.model_name, self.device)
            kwargs: Dict[str, Any] = {"device": self.device, "max_length": 512}
            if self.device == "cuda" and torch.cuda.is_available():
                kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
            try:
                self._model = CrossEncoder(
                    self.model_name,
                    local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
                    **kwargs,
                )
            except Exception as exc:
                logger.warning("Retrying CrossEncoder load (%s)...", exc)
                try:
                    self._model = CrossEncoder(self.model_name, **kwargs)
                except torch.cuda.OutOfMemoryError:
                    logger.warning("CUDA OOM loading reranker; falling back to CPU.")
                    self.device = "cpu"
                    self._model = CrossEncoder(self.model_name, device="cpu", max_length=512)
        return self._model

    def _get_onnx_session(self):
        if self._onnx_session is None or self._onnx_tokenizer is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
            tok_path = hf_hub_download(self.model_name, "tokenizer.json", local_files_only=local_only)
            model_path = None
            for candidate in ("onnx/model_quint8_avx2.onnx", "onnx/model_qint8_avx2.onnx", "onnx/model.onnx", "model.onnx"):
                try:
                    model_path = hf_hub_download(self.model_name, candidate, local_files_only=local_only)
                    logger.info("Loaded ONNX reranker '%s' (%s)", self.model_name, candidate)
                    break
                except Exception:
                    continue
            if model_path is None:
                raise RuntimeError(f"No ONNX weights found in '{self.model_name}' on Hugging Face Hub.")

            tok = Tokenizer.from_file(tok_path)
            tok.enable_truncation(max_length=256)
            tok.enable_padding(length=None)
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            self._onnx_tokenizer = tok
            self._onnx_session = ort.InferenceSession(model_path, sess_opts, providers=["CPUExecutionProvider"])
        return self._onnx_session, self._onnx_tokenizer

    def _predict_onnx(self, pairs: List[List[str]], batch_size: int = 16) -> np.ndarray:
        session, tokenizer = self._get_onnx_session()
        input_names = {inp.name for inp in session.get_inputs()}
        all_logits: List[np.ndarray] = []

        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            encoded = tokenizer.encode_batch([(q, d) for q, d in batch])
            ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
            mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
            feeds: Dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.asarray([e.type_ids for e in encoded], dtype=np.int64)
            outputs = session.run(None, feeds)
            logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            all_logits.append(logits)

        return np.concatenate(all_logits, axis=0) if all_logits else np.empty(0, dtype=np.float32)

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 10,
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """
        Rerank top-N candidate chunks jointly with query.
        Returns top-K items sorted by cross-encoder relevance probability.
        """
        if not candidates:
            return []

        active_backend = self._resolve_backend()
        if active_backend == "none":
            out = []
            for cand in candidates[:top_k]:
                item = dict(cand)
                item["rerank_score"] = round(float(item.get("rrf_score", item.get("score", 0.0))), 4)
                out.append(item)
            return out

        pairs = [[query, c["text"]] for c in candidates]
        if active_backend == "onnx":
            scores_np = self._predict_onnx(pairs, batch_size=batch_size)
        else:
            import torch

            model = self._get_model()
            with torch.inference_mode():
                if self.device == "cuda" and torch.cuda.is_available():
                    with torch.autocast("cuda", dtype=torch.float16):
                        scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
                else:
                    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            scores_np = np.atleast_1d(np.asarray(scores, dtype=np.float32))

        if np.any(scores_np < 0.0) or np.any(scores_np > 1.0):
            probs = _sigmoid(scores_np)
        else:
            probs = scores_np

        scored_candidates = []
        for cand, score in zip(candidates, probs):
            item = dict(cand)
            item["rerank_score"] = round(float(score), 4)
            scored_candidates.append(item)

        scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored_candidates[:top_k]
