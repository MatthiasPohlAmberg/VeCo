"""
veco_ai.py - Refactored main module for the veco-ai toolkit.

- Cleaned structure and clearer separation of concerns
- Safer model initialisation (Whisper, SentenceTransformer, torchvision)
- Robust optional integrations (Ollama, diarization, pic_describe, storages)
- JSON fallback storage + optional SQLite / Mongo via external storages.py
- Extraction for: text / pdf / docx / pptx / images (OCR + optional vision)
                 audio / video (Whisper, optional diarization)
- RAG helper with FAISS + Ollama

Public entry point: class Vectorize
"""

from __future__ import annotations

import json
import hashlib
import importlib
import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING, Optional
import types

import numpy as np

# --- Optional heavy deps (guarded imports) ---------------------------------

try:
    import torch  # type: ignore
    _TORCH_OK = True
except Exception:
    _TORCH_OK = False

    # Fake torch-Modul für Pylance, damit alle Attribute existieren
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: False,
            current_device=lambda: 0,
            get_device_name=lambda idx: "CPU"
        ),
        no_grad=lambda: types.SimpleNamespace(__enter__=lambda s: None, __exit__=lambda s, a, b, c: None),
        Tensor=object,
        tensor=lambda *args, **kwargs: None,
        softmax=lambda *args, **kwargs: None,
        topk=lambda *args, **kwargs: None,
        from_numpy=lambda *args, **kwargs: None,
    )
if TYPE_CHECKING:
    import torch  # type: ignore

try:
    import whisper  # type: ignore
    _WHISPER_OK = True
except Exception:
    _WHISPER_OK = False

    # Fake Whisper-Modul für Pylance
    whisper = types.SimpleNamespace(
        load_model=lambda *args, **kwargs: None,
        Whisper=types.SimpleNamespace,
        decoding=types.SimpleNamespace(
            DecodingOptions=types.SimpleNamespace
        ),
        transcribe=lambda *args, **kwargs: {"text": ""}
    )
if TYPE_CHECKING:
    import whisper  # type: ignore

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:  # pragma: no cover - import guard
    SentenceTransformer = None  # type: ignore
    _SENTENCE_TRANSFORMERS_IMPORT_ERROR = exc
else:
    _SENTENCE_TRANSFORMERS_IMPORT_ERROR = None

try:
    from faiss import IndexFlatL2, IndexIDMap
except Exception:
    IndexFlatL2 = None  # type: ignore
    IndexIDMap = None   # type: ignore

if TYPE_CHECKING:
    from faiss import IndexFlatL2 as _IndexFlatL2_Type
    from faiss import IndexIDMap as _IndexIDMap_Type

import pdfplumber
import pytesseract
from PIL import Image
from docx import Document
from pptx import Presentation

try:
    from moviepy.editor import VideoFileClip
except Exception as exc:  # pragma: no cover - import guard
    VideoFileClip = None  # type: ignore
    _MOVIEPY_IMPORT_ERROR = exc
else:
    _MOVIEPY_IMPORT_ERROR = None

# Optional Ollama integration
try:
    import ollama
except Exception:  # pragma: no cover - ollama is optional
    ollama = None

# Optional: torchvision-based image classification
try:
    import torchvision
    from torchvision import transforms
    _VISION_OK = True
except Exception:
    _VISION_OK = False

    # Fake module objects für Pylance, damit Attribute existieren
    torchvision = types.SimpleNamespace(
        models=types.SimpleNamespace(
            ResNet50_Weights=None,
            resnet50=None,
        )
    )
    transforms = types.SimpleNamespace(
        Compose=None,
        Resize=None,
        CenterCrop=None,
        ToTensor=None,
        Normalize=None,
    )

if TYPE_CHECKING:
    import torchvision  # type: ignore
    import torchvision.models  # type: ignore
    import torchvision.transforms  # type: ignore


# --- Logging ---------------------------------------------------------------

logger = logging.getLogger("veco")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


# --- Utilities -------------------------------------------------------------

def _require_dependency(module, name: str, import_error: Exception | None):
    """Raise a clear error if a mandatory dependency is missing."""
    if module is None:
        message = (
            f"The library '{name}' is required for this feature. "
            "Please install it as documented in the README/requirements."
        )
        if import_error is not None:
            raise RuntimeError(message) from import_error
        raise RuntimeError(message)


def _try_import_storages():
    """Lazy import of optional storages.py for SQLite/Mongo backends."""
    try:
        return importlib.import_module("storages")
    except Exception:
        return None


def _try_import_diarization():
    """Lazy import of optional diarization module veco_diarization.py."""
    try:
        return importlib.import_module("veco_diarization")
    except Exception:
        return None


def _try_import_pic_describe():
    """Lazy import of optional veco_pic_describe (image captioning)."""
    try:
        return importlib.import_module("veco_pic_describe")
    except Exception:
        return None


def _relpath(p: str) -> str:
    """Return a path relative to the current working directory when possible."""
    try:
        if os.path.isabs(p):
            return os.path.relpath(p, start=os.getcwd())
        return p
    except Exception:
        return p


# --- Simple deterministic fallback embedder --------------------------------


class FallbackSentenceEmbedder:
    """
    Deterministic hashing-based embedder used when sentence-transformers is
    unavailable or explicitly disabled.

    NOTE: This is **not** semantically meaningful, but provides stable
    vectors with a fixed dimension to keep the rest of the pipeline working.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(
        self,
        texts: Sequence[str],
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for idx, text in enumerate(texts):
            digest = hashlib.sha256((text or "").encode("utf-8", errors="ignore")).digest()
            expanded = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
            repeats = int(np.ceil(self.dim / expanded.size))
            tiled = np.tile(expanded, repeats)[: self.dim]
            vec = tiled / 255.0
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            vectors[idx] = vec
        return vectors


# --- Cosmetic CLI spinner --------------------------------------------------


class Spinner:
    """Small CLI spinner for longer operations (purely cosmetic)."""

    spinner_cycle = ["|", "/", "-", "\\"]

    def __init__(self, message: str = "Processing"):
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.message = message

    def _run(self):
        i = 0
        while not self._stop.is_set():
            sys.stdout.write(f"\r{self.message} {self.spinner_cycle[i % len(self.spinner_cycle)]}")
            sys.stdout.flush()
            time.sleep(0.08)
            i += 1
        # Clear line
        sys.stdout.write("\r" + " " * (len(self.message) + 2) + "\r")
        sys.stdout.flush()

    def start(self):
        if not self._thread.is_alive():
            try:
                self._thread.start()
            except RuntimeError:
                pass

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            try:
                self._thread.join(timeout=0.2)
            except RuntimeError:
                pass


# --- Chunking --------------------------------------------------------------


def chunk_text(text: str, chunk_chars: int = 1800, overlap_chars: int = 200) -> List[str]:
    """
    Simple character-based chunking with overlap.

    - Prefers cutting on sentence boundaries ('.', '!', '?') when possible.
    - Rough rule: 1800 chars ~ 500-700 tokens.
    """
    text = (text or "").strip()
    if not text:
        return []

    chunks: List[str] = []
    n = len(text)
    i = 0

    sentence_breaks = ".!?\n"

    while i < n:
        end = min(i + chunk_chars, n)
        # Try to find a sentence boundary in the last 40% of the window
        search_start = i + int(0.6 * (end - i))
        search_start = min(search_start, end)
        cut = -1
        for pos in range(end - 1, search_start - 1, -1):
            if text[pos] in sentence_breaks:
                cut = pos + 1
                break

        if cut == -1 or cut <= i:
            cut = end

        chunk = text[i:cut].strip()
        if chunk:
            chunks.append(chunk)

        if cut >= n:
            break

        i = max(0, cut - overlap_chars)

    return chunks


# --- Vision helpers --------------------------------------------------------


class VisionHelper:
    """Handle optional torchvision-based classification and external captions."""

    def __init__(self):
        self._vision_cls = None
        self._vision_tf = None
        self._vision_disabled = not _VISION_OK

    def _ensure_model(self):
        if self._vision_disabled or self._vision_cls is not None:
            return
        if not _VISION_OK:
            self._vision_disabled = True
            return

        try:
            weights = torchvision.models.ResNet50_Weights.DEFAULT
            model = torchvision.models.resnet50(weights=weights)
            if torch is not None and torch.cuda.is_available():
                model = model.to("cuda")
            model.eval()
            self._vision_cls = model
            self._vision_tf = weights.transforms()
        except Exception:
            # Fallback: try legacy API
            try:
                model = torchvision.models.resnet50(pretrained=True)
                if torch is not None and torch.cuda.is_available():
                    model = model.to("cuda")
                model.eval()
                self._vision_cls = model
                self._vision_tf = transforms.Compose(
                    [
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225],
                        ),
                    ]
                )
            except Exception as e:
                logger.warning("Image classification init failed: %s", e)
                self._vision_disabled = True

    def classify(self, inputfile: str, topk: int = 5) -> Optional[str]:
        self._ensure_model()
        if self._vision_disabled or self._vision_cls is None or self._vision_tf is None:
            return None

        try:
            img = Image.open(inputfile).convert("RGB")
            x = self._vision_tf(img).unsqueeze(0)  # Pylance denkt: img = PIL.Image
            if torch is not None and torch.cuda.is_available():
                x = x.to("cuda")
            with torch.no_grad():
                logits = self._vision_cls(x)
                probs = torch.softmax(logits, dim=1)[0]
                k = min(topk, probs.shape[0])
                topv, topi = torch.topk(probs, k=k)
                try:
                    labels = torchvision.models.ResNet50_Weights.DEFAULT.meta["categories"]
                except Exception:
                    labels = [f"class_{i}" for i in range(probs.shape[0])]
                pairs = [
                    f"{labels[int(i)]} ({float(v):.2%})"
                    for v, i in zip(topv, topi)
                ]
                return "Bildklassifikation (Top): " + ", ".join(pairs)
        except Exception as e:
            logger.warning("Image classification failed: %s", e)
            return None

    def caption_external(self, inputfile: str, **kwargs) -> Optional[str]:
        mod = _try_import_pic_describe()
        if mod is None:
            return None
        try:
            if hasattr(mod, "describe") and callable(mod.describe):
                txt = mod.describe(inputfile, **kwargs)
            elif hasattr(mod, "run") and callable(mod.run):
                txt = mod.run(inputfile, **kwargs)
            else:
                logger.warning("veco_pic_describe has neither describe() nor run().")
                return None
            txt = (txt or "").strip()
            return f"Bildbeschreibung: {txt}" if txt else None
        except Exception as e:
            logger.warning("External image caption failed: %s", e)
            return None


# --- Global model cache ----------------------------------------------------


class _ModelCache:
    whisper_models: Dict[str, Any] = {}
    sbert_model: Optional[Any] = None


def _get_whisper_model(model_size: str, device: str) -> Any:
    key = f"{model_size}_{device}"
    if key not in _ModelCache.whisper_models:
        _require_dependency(whisper, "openai-whisper", _WHISPER_IMPORT_ERROR)
        _ModelCache.whisper_models[key] = whisper.load_model(model_size, device=device)
    return _ModelCache.whisper_models[key]


def _get_sbert() -> SentenceTransformer | FallbackSentenceEmbedder:
    if SentenceTransformer is None:
        logger.warning("sentence-transformers not available - using fallback embedder.")
        return FallbackSentenceEmbedder(dim=384)
    if _ModelCache.sbert_model is None:
        _ModelCache.sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
        if torch is not None and torch.cuda.is_available():
            _ModelCache.sbert_model = _ModelCache.sbert_model.to("cuda")
    return _ModelCache.sbert_model


# --- Core class: Vectorize -------------------------------------------------


class Vectorize:
    """
    High-level facade for the veco-ai pipeline.

    Responsibilities:
    - Load/initialise embedding + optional audio models
    - Extract text from supported file types
    - Chunk & embed content
    - Store records in JSON or optional external storage
    - Build and query FAISS index
    - Optional: Summaries via Ollama, diarization, vision extras
    """

    def __init__(
        self,
        default_model: str = "gemma3:12b",
        preload_json_path: Optional[str] = "vector_db.json",
        storage: Optional[object] = None,
        storage_kind: Optional[str] = None,
        storage_kwargs: Optional[Dict[str, Any]] = None,
        write_through: bool = True,
        enable_audio: bool = True,
        audio_model_size: str = "base",
        whisper_download_root: Optional[str] = None,  # reserved for API compatibility
        fallback_embedding_dim: int = 384,
        force_fallback_embedder: bool = False,
    ):
        # Hard requirements for the *default* pipeline (audio & embeddings & FAISS)
        _require_dependency(IndexFlatL2, "faiss-cpu", _FAISS_IMPORT_ERROR)
        _require_dependency(IndexIDMap, "faiss-cpu", _FAISS_IMPORT_ERROR)

        # Base config
        self.default_model = default_model
        self.preload_json_path = _relpath(preload_json_path or "vector_db.json")
        self.write_through = write_through

        # Internal record storage (shared regardless of backend)
        self.outputdb: List[Dict[str, Any]] = []
        self.id_lookup: Dict[int, Dict[str, Any]] = {}
        self._next_vector_id = 0
        self._next_doc_id = 0
        self._active_db: Optional[str] = None

        # Backend storage (JSON vs SQLite/Mongo)
        self._ext_storage = None
        if storage is not None:
            self._ext_storage = storage
        elif storage_kind is not None:
            stor = _try_import_storages()
            if stor is None:
                logger.warning("storages.py not found - falling back to pure JSON.")
            else:
                sk = storage_kind.lower()
                if sk == "sqlite":
                    self._ext_storage = stor.SqliteStorage(**(storage_kwargs or {}))
                elif sk == "mongo":
                    self._ext_storage = stor.MongoStorage(**(storage_kwargs or {}))
                else:
                    raise ValueError(f"Unknown storage_kind: {storage_kind}")

        # Audio config
        self._audio_requested = enable_audio
        self._audio_available = False
        self.audio_model_size = audio_model_size
        self.whisper_model: Optional[Any] = None

        # Embedding model
        self._fallback_embedder_dim = fallback_embedding_dim
        self._force_fallback = force_fallback_embedder
        self.embedder = None  # type: ignore
        self._embedding_dim: Optional[int] = None

        # FAISS index
        self.faiss_index = None  # type: ignore

        # Vision helper (lazy)
        self._vision = VisionHelper()

        spinner = Spinner("Initialising veco-ai models")
        spinner.start()
        try:
            self._init_models()
            self._init_index()
            # Bootstrap data
            if self._ext_storage is not None:
                self._bootstrap_from_storage()
            else:
                self.load_database()
            # Optional Ollama check (non-fatal)
            if ollama is not None:
                self._check_ollama()
        finally:
            spinner.stop()

    # --- Init helpers --------------------------------------------------

    @property
    def audio_available(self) -> bool:
        return bool(self._audio_available and self.whisper_model is not None)

    def _init_models(self):
        # Audio (Whisper)
        if self._audio_requested:
            if whisper is None:
                logger.warning("Whisper not available - audio features disabled.")
                self.whisper_model = None
                self._audio_available = False
            else:
                device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
                try:
                    self.whisper_model = _get_whisper_model(self.audio_model_size, device=device)
                    self._audio_available = True
                except Exception as exc:
                    logger.warning("Whisper initialisation failed (%s). Audio disabled.", exc)
                    self.whisper_model = None
                    self._audio_available = False
        else:
            self.whisper_model = None
            self._audio_available = False

        # Embeddings
        if self._force_fallback:
            self.embedder = FallbackSentenceEmbedder(dim=self._fallback_embedder_dim)
        else:
            try:
                self.embedder = _get_sbert()
            except Exception as exc:
                logger.warning("SentenceTransformer init failed (%s). Falling back.", exc)
                self.embedder = FallbackSentenceEmbedder(dim=self._fallback_embedder_dim)

        self._embedding_dim = int(self.embedder.get_sentence_embedding_dimension())

    def _init_index(self):
        _require_dependency(IndexFlatL2, "faiss-cpu", _FAISS_IMPORT_ERROR)
        _require_dependency(IndexIDMap, "faiss-cpu", _FAISS_IMPORT_ERROR)
        if self._embedding_dim is None:
            raise RuntimeError("Embedding dimension not initialised.")
        self.faiss_index = IndexIDMap(IndexFlatL2(self._embedding_dim))

    def _check_ollama(self):
        try:
            _ = ollama.list()
        except Exception:
            logger.info("Ollama not reachable - LLM-based summarisation disabled.")

    # --- File type detection / extraction -------------------------------

    def detect_input_type(self, path: str) -> str:
        p = str(path).lower()
        if p.endswith(".txt"):
            return "text"
        if p.endswith(".pdf"):
            return "pdf"
        if p.endswith(".docx"):
            return "word"
        if p.endswith(".pptx"):
            return "pptx"
        if p.endswith((".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")):
            return "image"
        if p.endswith((".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus")):
            return "audio"
        if p.endswith((".mp4", ".mov", ".mkv", ".avi")):
            return "video"
        return "text"

    def extract_text(self, inputfile: str, input_type: str) -> str:
        """Extract text from text/pdf/docx/pptx files."""
        if input_type == "text":
            return Path(inputfile).read_text(encoding="utf-8", errors="ignore")

        if input_type == "pdf":
            texts = []
            with pdfplumber.open(inputfile) as pdf:
                for page in pdf.pages:
                    t = page.extract_text() or ""
                    texts.append(t)
            return "\n".join(texts)

        if input_type == "word":
            doc = Document(inputfile)
            return "\n".join(p.text for p in doc.paragraphs)

        if input_type == "pptx":
            prs = Presentation(inputfile)
            slides = []
            for slide in prs.slides:
                parts = []
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        parts.append(shape.text)
                slides.append("\n".join(parts))
            return "\n\n".join(slides)

        return ""

    def extract_text_from_image(self, inputfile: str) -> str:
        """OCR with Tesseract (deu+eng)."""
        img = Image.open(inputfile)
        # Optional downscale for speed / stability
        max_dim = 2000
        if max(img.size) > max_dim:
            scale = max_dim / float(max(img.size))
            new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
            img = img.resize(new_size)
        txt = pytesseract.image_to_string(img, lang="deu+eng")
        return txt

    def _audio_placeholder(self, inputfile: str) -> str:
        name = Path(inputfile).name
        return f"[AUDIO transcription unavailable: {name}]"

    def extract_text_from_audio(self, inputfile: str) -> str:
        if not self.audio_available or self.whisper_model is None:
            logger.info(
                "Audio transcription not available - using placeholder for %s.",
                _relpath(str(inputfile)),
            )
            return self._audio_placeholder(inputfile)

        result = self.whisper_model.transcribe(inputfile, language="de")
        text = (result.get("text", "") or "").strip()
        return text if text else self._audio_placeholder(inputfile)

    def extract_text_from_video(self, inputfile: str) -> str:
        _require_dependency(VideoFileClip, "moviepy", _MOVIEPY_IMPORT_ERROR)
        text = ""
        with tempfile.TemporaryDirectory(prefix="veco_vid_") as tmpdir:
            base = Path(inputfile).stem
            tmp_wav = os.path.join(tmpdir, f"{base}.wav")
            clip = VideoFileClip(inputfile)
            try:
                clip.audio.write_audiofile(tmp_wav, verbose=False, logger=None)
                text = self.extract_text_from_audio(tmp_wav)
            finally:
                try:
                    clip.close()
                except Exception:
                    pass
                try:
                    if clip.audio is not None:
                        clip.audio.close()
                except Exception:
                    pass
        return text

    # --- Optional diarization -----------------------------------------

    def _run_diarization(self, inputfile: str, diarization_kwargs: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Run external diarization pipeline if available.

        Expects veco_diarization.py exposing: run_file(in_path, **kwargs) -> (ok, txt_path)
        """
        dia = _try_import_diarization()
        if dia is None:
            logger.info("Diarization module (veco_diarization.py) not found - skipping.")
            return None

        with tempfile.TemporaryDirectory(prefix="veco_dia_") as tmpdir:
            try:
                kwargs = dict(diarization_kwargs or {})
                kwargs.setdefault("audio_dir", tmpdir)
                ok, out_txt = dia.run_file(inputfile, **kwargs)
                if ok and out_txt and os.path.exists(out_txt):
                    return Path(out_txt).read_text(encoding="utf-8", errors="ignore")
            except Exception as exc:
                logger.warning("Diarization failed: %s", exc)
        return None

    # --- Embedding & FAISS --------------------------------------------

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            dim = self._embedding_dim or 0
            return np.zeros((0, dim), dtype=np.float32)
        vecs = self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=False)
        return np.asarray(vecs, dtype=np.float32)

    def _reserve_vector_ids(self, count: int) -> np.ndarray:
        if count <= 0:
            return np.zeros((0,), dtype=np.int64)
        start = self._next_vector_id
        self._next_vector_id += count
        return np.arange(start, start + count, dtype=np.int64)

    def _allocate_doc_id(self) -> int:
        doc_id = self._next_doc_id
        self._next_doc_id += 1
        return doc_id

    def _reset_in_memory_state(self):
        self.outputdb.clear()
        self.id_lookup.clear()
        self._next_vector_id = 0
        self._next_doc_id = 0
        if self._embedding_dim is not None:
            self.faiss_index = IndexIDMap(IndexFlatL2(self._embedding_dim))

    def _track_existing_record(self, rec: Dict[str, Any]):
        rid = rec.get("id")
        if rid is not None and isinstance(rid, int):
            vec = rec.get("vector")
            if isinstance(vec, (list, tuple)):
                try:
                    arr = np.asarray(vec, dtype=np.float32)
                except Exception as exc:
                    logger.warning("Skipped vector for record %s: %s", rid, exc)
                else:
                    if arr.size > 0:
                        arr = arr.reshape(1, -1)
                        if self._embedding_dim is not None and arr.shape[1] != self._embedding_dim:
                            logger.warning(
                                "Vector dim mismatch for record %s: expected %s got %s",
                                rid,
                                self._embedding_dim,
                                arr.shape[1],
                            )
                        else:
                            ids = np.array([rid], dtype=np.int64)
                            self.faiss_index.add_with_ids(arr, ids)
                            self.id_lookup[rid] = rec
            if rid >= self._next_vector_id:
                self._next_vector_id = rid + 1

        doc_id = rec.get("doc_id")
        if isinstance(doc_id, int) and doc_id >= self._next_doc_id:
            self._next_doc_id = doc_id + 1

    def _add_records(self, vectors: np.ndarray, chunks: Sequence[str], source: str, doc_id: int):
        assert vectors.shape[0] == len(chunks)
        ids = self._reserve_vector_ids(len(chunks))
        if ids.size == 0:
            return

        self.faiss_index.add_with_ids(vectors, ids)

        src = _relpath(source)
        for local_idx, (rid, chunk, vec) in enumerate(zip(ids.tolist(), chunks, vectors)):
            rec: Dict[str, Any] = {
                "id": int(rid),
                "doc_id": int(doc_id),
                "chunk_idx": local_idx,
                "text": chunk,
                "source": src,
                "vector": vec.tolist(),
            }
            self.outputdb.append(rec)
            self.id_lookup[int(rid)] = rec
            if self._ext_storage is not None and self.write_through:
                self._ext_storage.upsert(rec)

    # --- Persistence ---------------------------------------------------

    def save_database(self, json_path: Optional[str] = None):
        path = json_path or self.preload_json_path
        payload = {"outputdb": self.outputdb}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        if self._ext_storage is not None and not self.write_through:
            for rec in self.outputdb:
                self._ext_storage.upsert(rec)

        logger.info("JSON saved: %s", _relpath(str(path)))

    def load_database(self, json_path: Optional[str] = None):
        self._reset_in_memory_state()
        path = json_path or self.preload_json_path
        if not Path(path).exists():
            logger.info("No JSON found (%s) - starting empty.", _relpath(str(path)))
            return

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        total_cnt = 0
        vector_cnt = 0
        for rec in data.get("outputdb", []):
            self.outputdb.append(rec)
            total_cnt += 1
            before = self.faiss_index.ntotal
            self._track_existing_record(rec)
            if self.faiss_index.ntotal > before:
                vector_cnt += 1

        logger.info("JSON loaded: %s vectors in FAISS (%s records).", vector_cnt, total_cnt)

    def _bootstrap_from_storage(self):
        self._reset_in_memory_state()
        if self._ext_storage is None:
            return
        total_cnt = 0
        vector_cnt = 0
        for rec in self._ext_storage.load_all():
            self.outputdb.append(rec)
            total_cnt += 1
            before = self.faiss_index.ntotal
            self._track_existing_record(rec)
            if self.faiss_index.ntotal > before:
                vector_cnt += 1
        logger.info("Storage loaded: %s records, %s with embeddings.", total_cnt, vector_cnt)

    def _switch_database(self, database: str):
        db = (database or "").strip()
        if getattr(self, "_active_db", None) == db:
            return

        self._reset_in_memory_state()
        if self._ext_storage is not None:
            try:
                self._ext_storage.close()
            except Exception:
                pass
        self._ext_storage = None

        lower = db.lower()
        stor_mod = _try_import_storages()

        if lower.endswith(".json") or lower == "":
            if db:
                self.preload_json_path = db
            self.load_database(self.preload_json_path)
            self._active_db = db
            logger.info("Switched to JSON database: %s", _relpath(str(self.preload_json_path)))
            return

        if lower.endswith(".sqlite") or lower.endswith(".db"):
            if stor_mod is None:
                raise RuntimeError("SQLite requires storages.py with SqliteStorage.")
            self._ext_storage = stor_mod.SqliteStorage(db_path=db)
            self._bootstrap_from_storage()
            self._active_db = db
            logger.info("Switched to SQLite database: %s", _relpath(db))
            return

        if lower.startswith("mongodb://") or lower.startswith("mongodb+srv://"):
            if stor_mod is None:
                raise RuntimeError("MongoDB requires storages.py with MongoStorage.")
            self._ext_storage = stor_mod.MongoStorage(uri=db, db_name="veco_db", collection="entries")
            self._bootstrap_from_storage()
            self._active_db = db
            logger.info("Switched to Mongo database (uri): %s", db)
            return

        raise ValueError(f"Unknown database format: {database}")

    def close(self):
        if self._ext_storage is not None:
            try:
                self._ext_storage.close()
            except Exception as exc:
                logger.warning("Storage close error: %s", exc)

    # --- LLM / summarisation ------------------------------------------

    def build_compression_prompt(self, text: str) -> str:
        return (
            "Fasse den folgenden Text als Executive Summary in 5-8 Stichpunkten zusammen.\n\n"
            f"TEXT:\n{text}\n"
        )

    def ask_llm(self, prompt: str, model: Optional[str] = None) -> str:
        if ollama is None:
            raise RuntimeError("Ollama not available.")
        m = model or self.default_model
        resp = ollama.generate(model=m, prompt=prompt)
        return (resp.get("response") or "").strip()

    # --- Vectorisation pipeline ---------------------------------------

    def vectorize(
        self,
        inputfile: str,
        use_compression: bool = False,
        model: Optional[str] = None,
        use_diarization: Optional[bool] = None,
        diarization_kwargs: Optional[Dict[str, Any]] = None,
        vision_mode: Optional[str] = None,
        topk: int = 5,
        pic_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """
        Full ingest pipeline for a single file.
        """
        spinner = Spinner("Vectorising input")
        spinner.start()
        try:
            input_type = self.detect_input_type(inputfile)
            logger.info("Detected input type: %s", input_type)

            raw_text = ""

            # --- 1) main text (with optional diarisation for audio/video) ---
            if use_diarization is None:
                use_diarization = (input_type in {"audio", "video"}) and (_try_import_diarization() is not None)

            if use_diarization and input_type in {"audio", "video"}:
                dia_text = self._run_diarization(inputfile, diarization_kwargs=diarization_kwargs)
                if dia_text:
                    raw_text = dia_text
                else:
                    raw_text = (
                        self.extract_text_from_audio(inputfile)
                        if input_type == "audio"
                        else self.extract_text_from_video(inputfile)
                    )
            else:
                if input_type in {"text", "pdf", "word", "pptx"}:
                    raw_text = self.extract_text(inputfile, input_type)
                elif input_type == "image":
                    raw_text = self.extract_text_from_image(inputfile)
                elif input_type == "audio":
                    raw_text = self.extract_text_from_audio(inputfile)
                elif input_type == "video":
                    raw_text = self.extract_text_from_video(inputfile)

            raw_text = (raw_text or "").strip()

            # --- 2) vision extras for images (classification + captions) ---
            vision_extra_parts: List[str] = []
            if input_type == "image":
                if vision_mode is None:
                    can_cls = _VISION_OK
                    can_cap = _try_import_pic_describe() is not None
                    if can_cls and can_cap:
                        vision_mode = "both"
                    elif can_cls:
                        vision_mode = "classify"
                    elif can_cap:
                        vision_mode = "caption"
                    else:
                        vision_mode = ""

                if vision_mode in ("classify", "both"):
                    cls = self._vision.classify(inputfile, topk=topk)
                    if cls:
                        vision_extra_parts.append(cls)
                if vision_mode in ("caption", "both"):
                    cap = self._vision.caption_external(inputfile, **(pic_kwargs or {}))
                    if cap:
                        vision_extra_parts.append(cap)

                if vision_extra_parts:
                    vision_block = "[VISION]\n" + "\n".join(vision_extra_parts)
                    raw_text = (raw_text + "\n\n" if raw_text else "") + vision_block

            if not raw_text:
                logger.warning("No text extracted from %s", _relpath(str(inputfile)))
                return

            # --- 3) chunking ---
            chunks = chunk_text(raw_text, chunk_chars=1800, overlap_chars=200)
            if not chunks:
                chunks = [raw_text]

            # --- 4) embeddings ---
            vectors = self.embed_texts(chunks)

            # --- 5) doc id + index ---
            doc_id = self._allocate_doc_id()
            self._add_records(vectors, chunks, source=str(inputfile), doc_id=doc_id)

            # --- 6) optional summary ---
            if use_compression:
                summary = None
                if ollama is None:
                    logger.info("Ollama not available - skipping summarisation.")
                else:
                    try:
                        summary = self.ask_llm(self.build_compression_prompt(raw_text), model or self.default_model)
                    except Exception as exc:
                        logger.warning("Summarisation failed: %s", exc)
                        summary = None

                if summary:
                    meta = {
                        "id": f"summary_{doc_id}",
                        "doc_id": int(doc_id),
                        "chunk_idx": -1,
                        "kind": "doc_summary",
                        "text": "",
                        "summary": summary,
                        "source": _relpath(str(inputfile)),
                    }
                    self.outputdb.append(meta)
                    if self._ext_storage is not None and self.write_through:
                        self._ext_storage.upsert(meta)
        finally:
            spinner.stop()

    # --- Retrieval / RAG ------------------------------------------------

    def retrieve_context(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        qv = self.embed_texts([query])
        if self.faiss_index.ntotal == 0:
            return []
        D, I = self.faiss_index.search(qv, top_k)
        hits: List[Dict[str, Any]] = []
        for idx, rid in enumerate(I[0].tolist()):
            if rid == -1:
                continue
            rec = self.id_lookup.get(int(rid))
            if rec:
                rec = dict(rec)  # shallow copy
                rec["_distance"] = float(D[0][idx])
                hits.append(rec)
        return hits

    def query_with_context(self, question: str, top_k: int = 5, include_summary: bool = True) -> Dict[str, Any]:
        ctx = self.retrieve_context(question, top_k=top_k)
        response: Dict[str, Any] = {"question": question, "contexts": ctx}
        if include_summary and ctx:
            doc_ids = {c.get("doc_id") for c in ctx if c.get("doc_id") is not None}
            summaries = [
                rec
                for rec in self.outputdb
                if rec.get("kind") == "doc_summary" and rec.get("doc_id") in doc_ids
            ]
            if summaries:
                response["summaries"] = summaries
        return response

    def _build_rag_prompt(
        self,
        question: str,
        contexts: Sequence[Dict[str, Any]],
        summaries: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> str:
        ctx_text = "\n\n".join(c.get("text", "") for c in contexts if c.get("text"))
        sum_text = ""
        if summaries:
            only = [s.get("summary", "") for s in summaries if s.get("summary")]
            if only:
                sum_text = "\n\nZUSAMMENFASSUNGEN (Dokument-Ebene):\n" + "\n".join(only)

        prompt = f"""Beantworte die folgende Frage ausschließlich auf Basis des bereitgestellten Kontexts.
Wenn die Antwort im Kontext nicht eindeutig vorhanden ist, antworte mit:
"Not available in the provided context."

KONTEXT:
{ctx_text}
{sum_text}

FRAGE:
{question}

ANTWORT (prägnant, auf Deutsch):
"""
        return prompt

    def query(
        self,
        database: str,
        question: str,
        llm_model: str,
        top_k: int = 5,
        include_summary: bool = True,
    ) -> Dict[str, Any]:
        if ollama is None:
            raise RuntimeError("Ollama not available - please install/configure it.")

        self._switch_database(database)

        contexts = self.retrieve_context(question, top_k=top_k)

        summaries: List[Dict[str, Any]] = []
        if include_summary and contexts:
            doc_ids = {c.get("doc_id") for c in contexts if c.get("doc_id") is not None}
            summaries = [
                rec
                for rec in self.outputdb
                if rec.get("kind") == "doc_summary" and rec.get("doc_id") in doc_ids
            ]

        prompt = self._build_rag_prompt(question, contexts, summaries)
        try:
            resp = ollama.generate(model=llm_model, prompt=prompt)
            answer = (resp.get("response") or "").strip()
        except Exception as exc:
            raise RuntimeError(f"Ollama error: {exc}") from exc

        result: Dict[str, Any] = {
            "question": question,
            "model": llm_model,
            "answer": answer,
            "contexts": contexts,
            "sources": sorted({c.get("source") for c in contexts if c.get("source")}),
        }
        if include_summary and summaries:
            result["summaries"] = summaries
        return result


# --- CLI demo --------------------------------------------------------------


def _cli_main():
    import argparse

    ap = argparse.ArgumentParser(description="veco-ai - Vectorise & RAG Retrieval (refactored)")
    ap.add_argument("input", nargs="?", help="File (txt/pdf/docx/pptx/image/audio/video)")
    ap.add_argument("--compress", action="store_true", help="Store generated summary alongside the document")
    ap.add_argument("--json", default="vector_db.json", help="JSON fallback file")
    ap.add_argument("--use-sqlite", default=None, help="Path to SQLite DB (optional)")
    ap.add_argument("--use-mongo", default=None, help="Mongo URI (optional, e.g. mongodb://localhost:27017)")
    ap.add_argument("--mongo-db", default="veco_db", help="Mongo DB name (CLI demo only)")
    ap.add_argument("--mongo-col", default="entries", help="Mongo Collection (CLI demo only)")
    ap.add_argument("--vision", default=None, help="Image mode: classify|caption|both|'' (None=AUTO)")
    ap.add_argument("--topk", type=int, default=5, help="Top-K classes for image classification")
    ap.add_argument("--diarize", default=None, choices=["true", "false"], help="Force diarization true/false (None=AUTO)")

    args = ap.parse_args()

    storage_kind = None
    storage_kwargs = None
    if args.use_sqlite:
        storage_kind = "sqlite"
        storage_kwargs = {"db_path": args.use_sqlite}
    elif args.use_mongo:
        storage_kind = "mongo"
        storage_kwargs = {"uri": args.use_mongo, "db_name": args.mongo_db, "collection": args.mongo_col}

    veco = Vectorize(
        preload_json_path=args.json,
        storage_kind=storage_kind,
        storage_kwargs=storage_kwargs,
        write_through=True,
    )

    if args.diarize is None:
        diarize_flag: Optional[bool] = None
    else:
        diarize_flag = args.diarize.lower() == "true"

    if args.input:
        veco.vectorize(
            args.input,
            use_compression=args.compress,
            use_diarization=diarize_flag,
            diarization_kwargs=None,
            vision_mode=args.vision,
            topk=args.topk,
        )
        veco.save_database(args.json)
        res = veco.query_with_context("Worum geht es in dem Dokument?", top_k=5, include_summary=True)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print("No input provided. Examples:")
        print("  python veco_ai.py docs/report.pdf --compress --json vector_db.json --use-sqlite data/veco.sqlite")
        print("  python veco_ai.py sample.wav --diarize true --json vector_db.json")
        print("  python veco_ai.py image.jpg --vision both --json vector_db.json")

    veco.close()


if __name__ == "__main__":
    _cli_main()
