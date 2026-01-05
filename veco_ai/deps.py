"""
deps.py
--------
Centralised handling of optional heavy dependencies for veco_ai.

This module:
- Tries to import heavy libs (torch, torchvision, whisper, faiss, ollama, moviepy)
- Exposes simple flags like HAS_TORCH, HAS_TORCHVISION, HAS_WHISPER, HAS_FAISS, HAS_OLLAMA, HAS_MOVIEPY
- Ensures that veco_ai.py can focus on logic, not import gymnastics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# Torch -------------------------------------------------------------------

try:
    import torch  # type: ignore[import]
    HAS_TORCH = True
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

if TYPE_CHECKING:  # pragma: no cover - for type checkers only
    import torch


# Torchvision -------------------------------------------------------------

try:
    import torchvision  # type: ignore[import]
    from torchvision import transforms  # type: ignore[import]
    HAS_TORCHVISION = True
except Exception:  # pragma: no cover
    torchvision = None  # type: ignore[assignment]
    transforms = None  # type: ignore[assignment]
    HAS_TORCHVISION = False

if TYPE_CHECKING:  # pragma: no cover
    import torchvision
    import torchvision.transforms


# Whisper -----------------------------------------------------------------

try:
    import whisper  # type: ignore[import]
    HAS_WHISPER = True
except Exception:  # pragma: no cover
    whisper = None  # type: ignore[assignment]
    HAS_WHISPER = False

try:
    from faster_whisper import WhisperModel  # type: ignore[import]
    HAS_FASTER_WHISPER = True
except Exception:  # pragma: no cover
    WhisperModel = None  # type: ignore[assignment]
    HAS_FASTER_WHISPER = False

if TYPE_CHECKING:  # pragma: no cover
    import whisper
    from faster_whisper import WhisperModel as _WhisperModel


# FAISS -------------------------------------------------------------------

try:
    from faiss import IndexFlatL2, IndexIDMap  # type: ignore[import]
    HAS_FAISS = True
except Exception:  # pragma: no cover
    IndexFlatL2 = None  # type: ignore[assignment]
    IndexIDMap = None  # type: ignore[assignment]
    HAS_FAISS = False

if TYPE_CHECKING:  # pragma: no cover
    from faiss import IndexFlatL2 as _IndexFlatL2
    from faiss import IndexIDMap as _IndexIDMap


# Ollama ------------------------------------------------------------------

try:
    import ollama  # type: ignore[import]
    HAS_OLLAMA = True
except Exception:  # pragma: no cover
    ollama = None  # type: ignore[assignment]
    HAS_OLLAMA = False

if TYPE_CHECKING:  # pragma: no cover
    import ollama


# MoviePy (Video) ---------------------------------------------------------

try:
    from moviepy.editor import VideoFileClip  # type: ignore[import]
    HAS_MOVIEPY = True
except Exception:  # pragma: no cover
    VideoFileClip = None  # type: ignore[assignment]
    HAS_MOVIEPY = False

if TYPE_CHECKING:  # pragma: no cover
    from moviepy.editor import VideoFileClip as _VideoFileClip
