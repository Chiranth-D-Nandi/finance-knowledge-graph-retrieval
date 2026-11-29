"""Cross-Encoder Reranker supporting BAAI/bge-reranker-v2-m3 and MS-MARCO models."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from src.config import settings

logger = logging.getLogger("fin_nexus.reranker")


class CrossEncoderReranker:
    """
    Joint Cross-Encoder Reranker (default: BAAI/bge-reranker-v2-m3).
    Applies calibrated relevance scoring across top-N fused candidates.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name or settings.RERANKER_MODEL
        self.device = device or ("cuda" if torch.cuda.is_available() and settings.DEVICE == "cuda" else "cpu")
        self._model = None

    def _get_model(self):
        if self._model is None:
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

        model = self._get_model()
        pairs = [[query, c["text"]] for c in candidates]

        with torch.inference_mode():
            if self.device == "cuda" and torch.cuda.is_available():
                with torch.autocast("cuda", dtype=torch.float16):
                    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            else:
                scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

        scores_np = np.atleast_1d(np.asarray(scores, dtype=np.float32))
        # Apply sigmoid if logits are outside [0, 1]
        if np.any(scores_np < 0.0) or np.any(scores_np > 1.0):
            probs = torch.sigmoid(torch.from_numpy(scores_np)).numpy()
        else:
            probs = scores_np

        scored_candidates = []
        for cand, score in zip(candidates, probs):
            item = dict(cand)
            item["rerank_score"] = round(float(score), 4)
            scored_candidates.append(item)

        scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored_candidates[:top_k]
