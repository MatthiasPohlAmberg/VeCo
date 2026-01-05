"""
embedding.py
-------------
Embedding helpers and fallbacks for veco_ai.

- FallbackSentenceEmbedder: deterministic hash-based vectoriser
- get_default_embedder(): returns a sentence-embedder (SBERT or fallback)
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Sequence

import numpy as np

from .deps import HAS_TORCH

try:
    from sentence_transformers import SentenceTransformer  # type: ignore[import]
    _HAS_SBERT = True
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore[assignment]
    _HAS_SBERT = False


class FallbackSentenceEmbedder:
    """
    Deterministic hashing-based embedder used when sentence-transformers is
    unavailable or explicitly disabled.

    NOTE: This is not semantically meaningful, aber stabil und reproduzierbar.
    """

    def __init__(self, dim: int = 384):
        self._dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        texts: Sequence[str],
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for idx, text in enumerate(texts):
            digest = hashlib.sha256((text or "").encode("utf-8", errors="ignore")).digest()
            expanded = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
            repeats = int(np.ceil(self._dim / expanded.size))
            tiled = np.tile(expanded, repeats)[: self._dim]
            vec = tiled / 255.0
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            vectors[idx] = vec
        return vectors


class _ModelCache:
    sbert: Any | None = None


def get_default_embedder(
    fallback_dim: int = 384,
    force_fallback: bool = False,
) -> tuple[Any, int]:
    """
    Returns: (embedder, embedding_dim)
    embedder must implement:
        - get_sentence_embedding_dimension()
        - encode(list[str], convert_to_numpy=True, normalize_embeddings=False)
    """
    logger = logging.getLogger("veco.embedding")
    if force_fallback or not _HAS_SBERT:
        emb = FallbackSentenceEmbedder(dim=fallback_dim)
        logger.info("Using fallback embedder (hash-based), dim=%s", emb.get_sentence_embedding_dimension())
        return emb, emb.get_sentence_embedding_dimension()

    if _ModelCache.sbert is None:
        _ModelCache.sbert = SentenceTransformer("all-MiniLM-L6-v2")
        if HAS_TORCH:
            # Wenn eine GPU da ist, können wir diese optional nutzen
            import torch  # type: ignore[import]
            if torch.cuda.is_available():
                try:
                    _ModelCache.sbert = _ModelCache.sbert.to("cuda")
                    logger.info("SentenceTransformer moved to CUDA")
                except Exception as exc:
                    logger.warning("CUDA für SentenceTransformer nicht nutzbar, fallback CPU: %s", exc)
            else:
                logger.info("SentenceTransformer using CPU (CUDA nicht verfügbar)")

    dim = int(_ModelCache.sbert.get_sentence_embedding_dimension())
    try:
        device = str(getattr(_ModelCache.sbert, "device", "unknown"))
    except Exception:
        device = "unknown"
    logger.debug("Default embedder ready: model=all-MiniLM-L6-v2, dim=%s, device=%s", dim, device)
    return _ModelCache.sbert, dim
