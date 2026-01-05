"""
audio.py
---------
Audio- und Video-Handling für veco_ai.

- Whisper-Loading
- Audio-Transkription
- Video -> Audio -> Transkription
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Tuple

from .deps import HAS_WHISPER, HAS_FASTER_WHISPER, HAS_MOVIEPY, whisper, WhisperModel, VideoFileClip
import logging
logger = logging.getLogger("veco.audio")


def _load_faster_whisper(model_size: str, device: str) -> Tuple[Any | None, str]:
    if not HAS_FASTER_WHISPER or WhisperModel is None:
        return None, "unavailable"
    try:
        compute_type = "float16" if device == "cuda" else "int8_float16"
        logger.debug("Loading faster-whisper size=%s device=%s compute_type=%s", model_size, device, compute_type)
        model = WhisperModel(model_size, device=device, compute_type=compute_type)  # type: ignore[call-arg]
        logger.info("faster-whisper loaded: %s on %s (%s)", model_size, device, compute_type)
        return model, "faster"
    except Exception:
        logger.exception("faster-whisper load failed for size=%s device=%s", model_size, device)
        return None, "error"


def _load_openai_whisper(model_size: str, device: str) -> Tuple[Any | None, str]:
    if not HAS_WHISPER or whisper is None:
        return None, "unavailable"
    try:
        logger.debug("Loading openai-whisper size=%s on device=%s", model_size, device)
        m = whisper.load_model(model_size, device=device)  # type: ignore[union-attr]
        logger.info("openai-whisper loaded: %s (device=%s)", model_size, device)
        return m, "whisper"
    except Exception:
        logger.exception("openai-whisper load failed for size=%s device=%s", model_size, device)
        return None, "error"


def load_whisper_model(model_size: str, device: str = "cpu") -> Any | None:
    # Prefer faster-whisper on GPU if available
    if device == "cuda":
        model, kind = _load_faster_whisper(model_size, device)
        if model is not None:
            return model
        model, kind = _load_openai_whisper(model_size, device)
        if model is not None:
            return model
        logger.warning("CUDA load failed for faster/openai whisper - falling back to CPU.")
    else:
        kind = ""

    # CPU fallbacks
    model, kind = _load_faster_whisper(model_size, "cpu")
    if model is not None:
        return model
    model, kind = _load_openai_whisper(model_size, "cpu")
    if model is not None:
        return model

    logger.error("Keine Whisper-Implementierung konnte geladen werden (size=%s).", model_size)
    return None


def transcribe_audio_file(model: Any | None, path: str, language: str = "de") -> str:
    if model is None:
        name = Path(path).name
        return f"[AUDIO transcription unavailable: {name}]"
    try:
        logger.debug("Transcribing audio file: %s (lang=%s)", path, language)
        if HAS_FASTER_WHISPER and isinstance(model, WhisperModel):
            segments, info = model.transcribe(path, language=language)  # type: ignore[call-arg]
            pieces = [seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()]
            text = " ".join(pieces).strip()
        else:
            result = model.transcribe(path, language=language)  # type: ignore[call-arg]
            text = (result.get("text", "") or "").strip()
        if not text:
            name = Path(path).name
            return f"[AUDIO transcription empty: {name}]"
        logger.debug("Transcription result length=%d for %s", len(text), path)
        return text
    except Exception:
        name = Path(path).name
        logger.exception("Transcription failed for %s", path)
        return f"[AUDIO transcription failed: {name}]"


def extract_text_from_video(model: Any | None, inputfile: str) -> str:
    if not HAS_MOVIEPY or VideoFileClip is None:
        return "[VIDEO transcription unavailable: moviepy not installed]"
    with tempfile.TemporaryDirectory(prefix="veco_vid_") as tmpdir:
        base = Path(inputfile).stem
        tmp_wav = os.path.join(tmpdir, f"{base}.wav")
        logger.debug("Extracting audio from video: %s -> %s", inputfile, tmp_wav)
        clip = VideoFileClip(inputfile)  # type: ignore[operator]
        try:
            clip.audio.write_audiofile(tmp_wav, verbose=False, logger=None)  # type: ignore[union-attr]
            return transcribe_audio_file(model, tmp_wav)
        except Exception:
            name = Path(inputfile).name
            logger.exception("Video transcription failed for %s", inputfile)
            return f"[VIDEO transcription failed: {name}]"
        finally:
            try:
                clip.close()  # type: ignore[union-attr]
            except Exception:
                pass
            try:
                if getattr(clip, "audio", None) is not None:
                    clip.audio.close()  # type: ignore[union-attr]
            except Exception:
                pass
