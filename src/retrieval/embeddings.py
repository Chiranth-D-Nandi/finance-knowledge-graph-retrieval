"""Shared query embedding helper with lazy PyTorch/SentenceTransformer and HF Inference API support."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional, Tuple

import httpx
import numpy as np

from src.config import settings

logger = logging.getLogger("fin_nexus.embeddings")


def _normalize_l2(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    return arr


def encode_query_hf_api(
    query: str,
    model_name: str,
    hf_token: Optional[str] = None,
    timeout_s: float = 20.0,
) -> np.ndarray:
    """Encode a query via Hugging Face Inference API with zero local PyTorch RAM."""
    formatted = f"Represent this sentence for searching relevant passages: {query}"
    url = f"https://router.huggingface.co/hf-inference/models/{model_name}/pipeline/feature-extraction"
    headers = {"Content-Type": "application/json"}
    token = hf_token or settings.HF_TOKEN or os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    resp = httpx.post(
        url,
        headers=headers,
        json={"inputs": formatted, "options": {"wait_for_model": True}},
        timeout=timeout_s,
    )
    resp.raise_for_status()
    data = resp.json()
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0)
    return _normalize_l2(arr)


def resolve_device(requested: Optional[str] = None) -> str:
    """Resolve compute device without importing torch at module import time."""
    if requested:
        return requested
    if os.environ.get("FORCE_CPU") == "1" or settings.DEVICE != "cuda":
        return "cpu"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def encode_query_vector(
    query: str,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    backend: Optional[str] = None,
    cached_model: Any = None,
) -> Tuple[np.ndarray, Any]:
    """
    Encode query into a normalized float32 embedding using either:
      - 'hf_api': remote Hugging Face Inference API (no local PyTorch/weights)
      - 'torch': local SentenceTransformer
      - 'auto': local SentenceTransformer if torch is installed, else hf_api
    Returns (embedding_vec, updated_cached_model).
    """
    mname = model_name or settings.EMBEDDING_MODEL
    mode = (backend or settings.EMBEDDING_BACKEND or "auto").lower()

    if mode == "hf_api":
        return encode_query_hf_api(query, mname), cached_model

    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError:
        if mode == "torch":
            raise
        logger.info("torch/sentence-transformers unavailable; using HF Inference API for '%s'.", mname)
        return encode_query_hf_api(query, mname), cached_model

    dev = resolve_device(device)
    model = cached_model
    if model is None:
        try:
            model = SentenceTransformer(
                mname,
                device=dev,
                local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
            )
        except Exception:
            model = SentenceTransformer(mname, device=dev)

    formatted = f"Represent this sentence for searching relevant passages: {query}"
    with torch.inference_mode():
        if dev == "cuda" and torch.cuda.is_available():
            with torch.autocast("cuda", dtype=torch.float16):
                emb = model.encode(formatted, normalize_embeddings=True)
        else:
            emb = model.encode(formatted, normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32).reshape(-1), model
