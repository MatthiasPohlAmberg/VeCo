"""
veco_ai.py
-----------
Hauptlogik des veco-ai Toolkits (modulare Version).

Verantwortlichkeiten:
- Datei-Typ erkennen
- Text-/OCR-/Audio-/Video-Extraktion
- Chunking & Embedding
- FAISS Index aufbauen
- Persistenz (JSON + optionale externe Storage-Backends)
- RAG / Kontext-Abfragen
"""

from __future__ import annotations

import json
import logging
import os
import array
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Set

import numpy as np
import gc
import pdfplumber
import pytesseract
from PIL import Image
from docx import Document
from pptx import Presentation

from .deps import (
    HAS_FAISS,
    HAS_OLLAMA,
    HAS_TORCH,
    HAS_WHISPER,
    IndexFlatL2,
    IndexIDMap,
    ollama,
    torch,
)
from .embedding import FallbackSentenceEmbedder, get_default_embedder
from .vision import VisionHelper
from .audio import load_whisper_model, transcribe_audio_file, extract_text_from_video

#Logger Setup
logger = logging.getLogger("veco")
if not logger.handlers:
    level_name = os.environ.get("VECO_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        stream=sys.stdout,
    )
    logger.setLevel(level)
    # Reduce noisy third-party logging (pdfminer/pdfplumber can be very verbose)
    try:
        logging.getLogger("pdfminer").setLevel(logging.WARNING)
        logging.getLogger("pdfminer.six").setLevel(logging.WARNING)
        logging.getLogger("pdfplumber").setLevel(logging.WARNING)
    except Exception:
        pass


class StorageProtocol(Protocol):
    def upsert(self, rec: Mapping[str, Any]) -> None: ...
    def load_all(self) -> Iterable[Mapping[str, Any]]: ...
    def close(self) -> None: ...

# Spinner für CLI
class Spinner:
    """
    Small CLI spinner for longer operations (cosmetic only).
    Auto-disables in non-TTY/pytest environments to avoid stdout flush issues.
    """

    spinner_cycle = ["|", "/", "-", "\\"]

    def __init__(self, message: str = "Processing", enable: Optional[bool] = None):
        allow = sys.stdout is not None and getattr(sys.stdout, "isatty", lambda: False)()
        disabled_env = os.environ.get("VECO_DISABLE_SPINNER", "").lower() in {"1", "true", "yes"}
        in_pytest = "PYTEST_CURRENT_TEST" in os.environ
        self.enabled = enable if enable is not None else (allow and not disabled_env and not in_pytest)
        if logging.getLogger("veco").isEnabledFor(logging.DEBUG):
            # Bei Debug-Logs Spinner deaktivieren, damit Ausgaben klar sichtbar bleiben.
            self.enabled = False

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.message = message

    def _run(self) -> None:
        i = 0
        while not self._stop.is_set():
            try:
                sys.stdout.write(f"\r{self.message} {self.spinner_cycle[i % len(self.spinner_cycle)]}")
                sys.stdout.flush()
            except OSError:
                break
            time.sleep(0.08)
            i += 1
        try:
            sys.stdout.write("\r" + " " * (len(self.message) + 2) + "\r")
            sys.stdout.flush()
        except OSError:
            pass

    def start(self) -> None:
        if not self.enabled or self._thread.is_alive():
            return
        try:
            self._thread.start()
        except RuntimeError:
            pass

    def stop(self) -> None:
        if not self.enabled:
            return
        self._stop.set()
        if self._thread.is_alive():
            try:
                self._thread.join(timeout=0.2)
            except RuntimeError:
                pass

def _relpath(p: str) -> str:
    try:
        if os.path.isabs(p):
            return os.path.relpath(p, start=os.getcwd())
        return p
    except Exception:
        return p

"""
#Alter code. evtl nachträglich noch programmieren.
def _try_import_storages() -> Any | None:
    try:
        return importlib.import_module("storages")
    except Exception:
        return None

def _try_import_diarization() -> Any | None:
    try:
        return importlib.import_module("veco_diarization")
    except Exception:
        return None
"""
def chunk_text_slices(text: str, chunk_chars: int = 1800, overlap_chars: int = 200) -> List[tuple]:
    """
    Compute (start, end) slices for character-based chunking with overlap.
    Returns list of index tuples so callers can extract substrings lazily to save memory.
    """
    logger = logging.getLogger("veco")
    text = (text or "").strip()
    if not text:
        return []
    slices: List[tuple] = []
    n = len(text)
    i = 0
    sentence_breaks = ".!?\n"

    while i < n:
        end = min(i + chunk_chars, n)
        search_start = i + int(0.6 * (end - i))
        search_start = min(search_start, end)
        cut = -1
        for pos in range(end - 1, search_start - 1, -1):
            if text[pos] in sentence_breaks:
                cut = pos + 1
                break
        if cut == -1 or cut <= i:
            cut = end
        if cut > i:
            slices.append((i, cut))
        if cut >= n:
            break
        i = max(0, cut - overlap_chars)
    logger.debug("chunk_text_slices produced %d slices (first_len=%s, last_len=%s)",
                 len(slices),
                 (slices[0][1] - slices[0][0]) if slices else 0,
                 (slices[-1][1] - slices[-1][0]) if slices else 0)
    return slices


def chunk_text(text: str, chunk_chars: int = 1800, overlap_chars: int = 200) -> List[str]:
    """
    Simple character-based chunking with overlap.

    - Bevorzugt Trennung an Satzgrenzen ('.', '!', '?', '\n') wenn möglich.
    """
    # Preserve original behavior but implement via slices to avoid code duplication
    text = (text or "").strip()
    logger = logging.getLogger("veco")
    logger.debug("chunk_text called: len(text)=%d, chunk_chars=%d, overlap=%d", len(text), chunk_chars, overlap_chars)
    slices = chunk_text_slices(text, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
    if not slices:
        logger.debug("chunk_text: empty input or no slices")
        return []
    chunks = [text[a:b].strip() for (a, b) in slices if b > a]
    logger.debug("chunk_text produced %d chunks (first_len=%s, last_len=%s)",
                 len(chunks),
                 len(chunks[0]) if chunks else 0,
                 len(chunks[-1]) if chunks else 0)
    return chunks

# Hauptklasse mit Logik
class Vectorize:
    """
    High-level Fassade für die veco-ai Pipeline.
    """
    def __init__(
        self,
        default_model: str = "gemma3:12b",
        preload_json_path: Optional[str] = "vector_db.json",
        storage: Optional[StorageProtocol] = None,
        storage_kind: Optional[str] = None,
        storage_kwargs: Optional[Dict[str, Any]] = None,
        write_through: bool = True,
        enable_audio: bool = True,
        audio_model_size: str = "base",
        fallback_embedding_dim: int = 384,
        force_fallback_embedder: bool = False,
    ):
        if not HAS_FAISS or IndexFlatL2 is None or IndexIDMap is None:
            raise RuntimeError("FAISS (faiss-gpu) wird benötigt, ist aber nicht installiert.")

        self.default_model = default_model
        self.preload_json_path = _relpath(preload_json_path or "vector_db.json")
        self.write_through = write_through

        self.outputdb: List[Dict[str, Any]] = []
        self.id_lookup: Dict[int, Dict[str, Any]] = {}
        self._next_vector_id = 0
        self._next_doc_id = 0
        self._active_db: Optional[str] = None

        # Externes Storage handling 
        self._ext_storage: StorageProtocol | None = None
        if storage is not None:
            self._ext_storage = storage
        """
        # Externes Storage handling (alter Code, evtl später reaktivieren)    
        elif storage_kind is not None:
            stor = _try_import_storages()
            if stor is None:
                logger.warning("storages.py nicht gefunden - fallback auf reine JSON-Datei.")
            else:
                sk = storage_kind.lower()
                if sk == "sqlite":
                    self._ext_storage = stor.SqliteStorage(**(storage_kwargs or {}))
                elif sk == "mongo":
                    self._ext_storage = stor.MongoStorage(**(storage_kwargs or {}))
                else:
                    raise ValueError(f"Unbekannter storage_kind: {storage_kind}")
        """
        # Audio / Whisper
        self._audio_requested = enable_audio
        self.audio_model_size = audio_model_size
        self.whisper_model: Any | None = None
        self._audio_available = False

        self.embedder: Any = None
        self._embedding_dim: Optional[int] = None

        self.faiss_index: Any = None

        self._vision = VisionHelper()
        # Spinner init
        spinner = Spinner("Initialisiere veco-ai Modelle")
        spinner.start()
        try:
            self._init_models(fallback_embedding_dim, force_fallback_embedder)
            self._init_index()
            if self._ext_storage is not None:
                self._bootstrap_from_storage()
            else:
                self.load_database()
            if HAS_OLLAMA and ollama is not None:
                self._check_ollama()
        finally:
            spinner.stop()

    # ---- Initialisierung -------------------------------------------------

    @property
    def audio_available(self) -> bool:
        return bool(self._audio_available and self.whisper_model is not None)

    def _init_models(self, fallback_embedding_dim: int, force_fallback: bool) -> None:
        # Audio
        if self._audio_requested and HAS_WHISPER:
            device = "cuda" if HAS_TORCH and torch is not None and torch.cuda.is_available() else "cpu" # sollte funktionieren
            logger.info("Initialisiere Whisper (%s)", device)
            self.whisper_model = load_whisper_model(self.audio_model_size, device=device)
            self._audio_available = self.whisper_model is not None
            if not self._audio_available:
                logger.warning("Whisper konnte nicht initialisiert werden - Audio deaktiviert.")
        else:
            self.whisper_model = None
            self._audio_available = False

        # Embeddings
        self.embedder, self._embedding_dim = get_default_embedder(
            fallback_dim=fallback_embedding_dim,
            force_fallback=force_fallback,
        )
        logger.info("Embedder bereit: dim=%s", self._embedding_dim)

    def _init_index(self) -> None:
        if self._embedding_dim is None:
            raise RuntimeError("Embedding-Dimension noch nicht initialisiert.")
        self.faiss_index = IndexIDMap(IndexFlatL2(self._embedding_dim))
        logger.debug("FAISS Index initialisiert (dim=%s)", self._embedding_dim)

    def _check_ollama(self) -> None:
        if not HAS_OLLAMA or ollama is None:
            return
        try:
            _ = ollama.list()  # type: ignore[call-arg]
        except Exception:
            logger.info("Ollama nicht erreichbar - LLM-basierte Zusammenfassungen deaktiviert.")

    # ---- Dateityp & Extraktion ------------------------------------------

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
        if input_type == "text":
            return Path(inputfile).read_text(encoding="utf-8", errors="ignore")

        if input_type == "pdf":
            texts: List[str] = []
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
            slides: List[str] = []
            for slide in prs.slides:
                parts: List[str] = []
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        parts.append(shape.text)
                slides.append("\n".join(parts))
            return "\n\n".join(slides)

        return ""

    def extract_text_from_image(self, inputfile: str) -> str:
        img = Image.open(inputfile)
        max_dim = 2000
        if max(img.size) > max_dim:
            scale = max_dim / float(max(img.size))
            new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
            img = img.resize(new_size)
        txt = pytesseract.image_to_string(img, lang="deu+eng")
        return txt

    def extract_text_from_audio(self, inputfile: str) -> str:
        return transcribe_audio_file(self.whisper_model, inputfile)

    def extract_text_from_video(self, inputfile: str) -> str:
        return extract_text_from_video(self.whisper_model, inputfile)

    def _run_diarization(self, inputfile: str, diarization_kwargs: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        # Alter Code, evtl nachträglich noch programmieren.
        dia = _try_import_diarization()
        if dia is None:
            return None"""
        with tempfile.TemporaryDirectory(prefix="veco_dia_") as tmpdir:
            try:
                kwargs = dict(diarization_kwargs or {})
                kwargs.setdefault("audio_dir", tmpdir)
                ok, out_txt = dia.run_file(inputfile, **kwargs)  # type: ignore[arg-type]
                if ok and out_txt and os.path.exists(out_txt):
                    return Path(out_txt).read_text(encoding="utf-8", errors="ignore")
            except Exception as exc:
                logger.warning("Diarization fehlgeschlagen: %s", exc)
        return None

    # ---- Embeddings & FAISS ---------------------------------------------

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            dim = self._embedding_dim or 0
            return np.zeros((0, dim), dtype=np.float32)
        logger.debug("Embedding %s Texte", len(texts))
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

    def _reset_in_memory_state(self) -> None:
        self.outputdb.clear()
        self.id_lookup.clear()
        self._next_vector_id = 0
        self._next_doc_id = 0
        if self._embedding_dim is not None:
            self.faiss_index = IndexIDMap(IndexFlatL2(self._embedding_dim))

    def _track_existing_record(self, rec: Mapping[str, Any]) -> None:
        rid = rec.get("id")
        if isinstance(rid, int):
            vec = rec.get("vector")
            if isinstance(vec, (list, tuple, array.array, np.ndarray)):
                try:
                    arr = np.asarray(vec, dtype=np.float32)
                except Exception:
                    arr = None
                if arr is not None and arr.size > 0:
                    arr = arr.reshape(1, -1)
                    if self._embedding_dim is not None and arr.shape[1] != self._embedding_dim:
                        logger.warning(
                            "Vector-Dimension passt nicht für Record %s: erwartet %s, erhalten %s",
                            rid,
                            self._embedding_dim,
                            arr.shape[1],
                        )
                    else:
                        ids = np.array([rid], dtype=np.int64)
                        self.faiss_index.add_with_ids(arr, ids)  # type: ignore[union-attr]
                        trimmed = dict(rec)
                        trimmed.pop("vector", None)
                        self.id_lookup[rid] = trimmed
            if rid >= self._next_vector_id:
                self._next_vector_id = rid + 1

        doc_id = rec.get("doc_id")
        if isinstance(doc_id, int) and doc_id >= self._next_doc_id:
            self._next_doc_id = doc_id + 1

    def _add_records(self, vectors: np.ndarray, chunks: Sequence[str], source: str, doc_id: int) -> None:
        assert vectors.shape[0] == len(chunks)
        ids = self._reserve_vector_ids(len(chunks))
        if ids.size == 0:
            return
        logger.debug("Füge %s Vektoren zu Index (doc_id=%s, source=%s)", len(chunks), doc_id, _relpath(source))
        self.faiss_index.add_with_ids(vectors, ids)  # type: ignore[union-attr]
        src = _relpath(source)
        for local_idx, (rid, chunk, vec) in enumerate(zip(ids.tolist(), chunks, vectors)):
            rec: Dict[str, Any] = {
                "id": int(rid),
                "doc_id": int(doc_id),
                "chunk_idx": local_idx,
                "text": chunk,
                "source": src,
                # Store vectors compactly in-memory to avoid Python float overhead.
                "vector": array.array("f", np.asarray(vec, dtype=np.float32).ravel()),
            }
            self.outputdb.append(rec)
            trimmed = dict(rec)
            trimmed.pop("vector", None)
            self.id_lookup[int(rid)] = trimmed
            if self._ext_storage is not None and self.write_through:
                self._ext_storage.upsert(rec)

    # ---- Persistenz ------------------------------------------------------

    def save_database(self, json_path: Optional[str] = None) -> None:
        path = json_path or self.preload_json_path
        payload_records: List[Dict[str, Any]] = []
        for rec in self.outputdb:
            clone = dict(rec)
            vec = clone.get("vector")
            if isinstance(vec, array.array):
                clone["vector"] = vec.tolist()
            elif isinstance(vec, np.ndarray):
                clone["vector"] = vec.astype(np.float32).tolist()
            payload_records.append(clone)
        payload = {"outputdb": payload_records}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if self._ext_storage is not None and not self.write_through:
            for rec in self.outputdb:
                self._ext_storage.upsert(rec)
        logger.info("JSON gespeichert: %s", _relpath(str(path)))

    def load_database(self, json_path: Optional[str] = None) -> None:
        self._reset_in_memory_state()
        path = json_path or self.preload_json_path
        if not Path(path).exists():
            logger.info("Keine JSON-Datei gefunden (%s) - starte mit leerer DB.", _relpath(str(path)))
            return
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        total_cnt = 0
        vector_cnt = 0
        for rec in data.get("outputdb", []):
            vec = rec.get("vector")
            if isinstance(vec, list):
                try:
                    rec["vector"] = array.array("f", vec)
                except Exception:
                    rec["vector"] = vec
            self.outputdb.append(rec)
            total_cnt += 1
            before = self.faiss_index.ntotal  # type: ignore[union-attr]
            self._track_existing_record(rec)
            after = self.faiss_index.ntotal  # type: ignore[union-attr]
            if after > before:
                vector_cnt += 1
        logger.info("JSON geladen: %s Vektoren in FAISS (%s Records).", vector_cnt, total_cnt)

    def _bootstrap_from_storage(self) -> None:
        self._reset_in_memory_state()
        if self._ext_storage is None:
            return
        total_cnt = 0
        vector_cnt = 0
        for rec in self._ext_storage.load_all():
            rec_dict = dict(rec)
            vec = rec_dict.get("vector")
            if isinstance(vec, list):
                try:
                    rec_dict["vector"] = array.array("f", vec)
                except Exception:
                    pass
            self.outputdb.append(rec_dict)
            total_cnt += 1
            before = self.faiss_index.ntotal  # type: ignore[union-attr]
            self._track_existing_record(rec_dict)
            after = self.faiss_index.ntotal  # type: ignore[union-attr]
            if after > before:
                vector_cnt += 1
        logger.info("Storage geladen: %s Records, %s mit Embeddings.", total_cnt, vector_cnt)

    def _switch_database(self, database: str) -> None:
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
        #stor_mod = _try_import_storages()
        stor_mod = None # Fallback auf none. später mit storages.py reaktivieren
        if lower.endswith(".json") or lower == "":
            if db:
                self.preload_json_path = db
            self.load_database(self.preload_json_path)
            self._active_db = db
            logger.info("Auf JSON-Datenbank gewechselt: %s", _relpath(str(self.preload_json_path)))
            return
        if lower.endswith(".sqlite") or lower.endswith(".db"):
            if stor_mod is None:
                raise RuntimeError("SQLite benötigt storages.py mit SqliteStorage.")
            self._ext_storage = stor_mod.SqliteStorage(db_path=db)
            self._bootstrap_from_storage()
            self._active_db = db
            logger.info("Auf SQLite-Datenbank gewechselt: %s", _relpath(db))
            return
        if lower.startswith("mongodb://") or lower.startswith("mongodb+srv://"):
            if stor_mod is None:
                raise RuntimeError("MongoDB benötigt storages.py mit MongoStorage.")
            self._ext_storage = stor_mod.MongoStorage(uri=db, db_name="veco_db", collection="entries")
            self._bootstrap_from_storage()
            self._active_db = db
            logger.info("Auf MongoDB gewechselt: %s", db)
            return
        raise ValueError(f"Unbekanntes Datenbank-Format: {database}")

    def close(self) -> None:
        if self._ext_storage is not None:
            try:
                self._ext_storage.close()
            except Exception as exc:
                logger.warning("Fehler beim Schließen des Storages: %s", exc)

    # ---- LLM / Zusammenfassung ------------------------------------------

    def build_compression_prompt(self, text: str) -> str:
        return (
            "Fasse den folgenden Text als Executive Summary in 5-8 Stichpunkten zusammen.\n\n"
            f"TEXT:\n{text}\n"
        )

    def ask_llm(self, prompt: str, model: Optional[str] = None) -> str:
        if not HAS_OLLAMA or ollama is None:
            raise RuntimeError("Ollama nicht verfügbar.")
        m = model or self.default_model
        
        if ollama is None:
            raise RuntimeError("Ollama ist nicht verfügbar.")

        resp = ollama.generate(model=m, prompt=prompt)
        response_text = str(resp.get("response", "")).strip()
        return response_text

    # ---- Vectorisierungspipeline ----------------------------------------
    # Hauptmethode zum Vectorisieren einer Eingabedatei.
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
    ) -> None:
        logger.info("Vectorisiere Eingabe: %s", _relpath(str(inputfile)))
        spinner = Spinner("Vectorisiere Eingabe")
        spinner.start()
        try:
            input_type = self.detect_input_type(inputfile)
            logger.info("Erkannter Eingabetyp: %s", input_type)

            raw_text = ""

            if use_diarization is None:
                use_diarization = (input_type in {"audio", "video"}) # and (_try_import_diarization() is not None)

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

            vision_extra_parts: List[str] = []
            if input_type == "image":
                if vision_mode is None:
                    can_cls = self._vision.can_classify
                    can_cap = self._vision.can_caption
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
                    cap_txt = self._vision.caption_external(inputfile, **(pic_kwargs or {}))
                    if cap_txt:
                        vision_extra_parts.append(cap_txt)
                if vision_extra_parts:
                    vision_block = "[VISION]\n" + "\n".join(vision_extra_parts)
                    raw_text = (raw_text + "\n\n" if raw_text else "") + vision_block

            if not raw_text:
                logger.warning("Kein Text extrahiert aus %s", _relpath(str(inputfile)))
                return

            logger.debug("Extrahierter Text: %s Zeichen", len(raw_text))
            # Use slice-based chunking and stream embedding in batches to reduce peak memory
            slices = chunk_text_slices(raw_text, chunk_chars=1800, overlap_chars=200)
            if not slices:
                slices = [(0, len(raw_text))]
            logger.debug("Chunking ergibt %s slices", len(slices))

            # Batch size can be tuned; using 32 avoids large memory spikes for long docs
            batch_size = int(os.environ.get("VECO_EMBED_BATCH_SIZE", "32"))
            doc_id = self._allocate_doc_id()
            for start_idx in range(0, len(slices), batch_size):
                batch_slices = slices[start_idx : start_idx + batch_size]
                # Extract substrings only for the current batch
                batch_texts = [raw_text[a:b].strip() for (a, b) in batch_slices]
                logger.debug("Embedding batch %s..%s (n=%d)", start_idx, start_idx + len(batch_slices) - 1, len(batch_texts))
                vectors = self.embed_texts(batch_texts)
                logger.debug("Embeddings (batch) Shape: %s", getattr(vectors, "shape", None))
                # Add these records to index and DB incrementally
                self._add_records(vectors, batch_texts, source=str(inputfile), doc_id=doc_id)
                # Free memory from large intermediate objects
                try:
                    del vectors
                    del batch_texts
                except Exception:
                    pass
                gc.collect()

            if use_compression:
                summary = None
                if not HAS_OLLAMA or ollama is None:
                    logger.info("Ollama nicht verfügbar - überspringe Zusammenfassung.")
                else:
                    try:
                        summary = self.ask_llm(self.build_compression_prompt(raw_text), model or self.default_model)
                    except Exception as exc:
                        logger.warning("Zusammenfassung fehlgeschlagen: %s", exc)
                        summary = None
                if summary:
                    meta: Dict[str, Any] = {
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

    # ---- Retrieval / RAG -------------------------------------------------

    def retrieve_context(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        qv = self.embed_texts([query])
        if self.faiss_index.ntotal == 0:  # type: ignore[union-attr]
            return []
        D, I = self.faiss_index.search(qv, top_k)  # type: ignore[union-attr]
        hits: List[Dict[str, Any]] = []
        for idx, rid in enumerate(I[0].tolist()):
            if rid == -1:
                continue
            rec = self.id_lookup.get(int(rid))
            if rec:
                clone = dict(rec)
                clone["_distance"] = float(D[0][idx])
                hits.append(clone)
        return hits

    def query_with_context(self, question: str, top_k: int = 5, include_summary: bool = True) -> Dict[str, Any]:
        ctx = self.retrieve_context(question, top_k=top_k)
        response: Dict[str, Any] = {"question": question, "contexts": ctx}
        if include_summary and ctx:
            doc_ids: Set[int] = {c.get("doc_id") for c in ctx if isinstance(c.get("doc_id"), int)}  # type: ignore[assignment]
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
        if not HAS_OLLAMA or ollama is None:
            raise RuntimeError("Ollama nicht verfügbar - bitte installieren/konfigurieren.")
        self._switch_database(database)
        contexts = self.retrieve_context(question, top_k=top_k)
        summaries: List[Dict[str, Any]] = []
        if include_summary and contexts:
            doc_ids: Set[int] = {c.get("doc_id") for c in contexts if isinstance(c.get("doc_id"), int)}  # type: ignore[assignment]
            summaries = [
                rec
                for rec in self.outputdb
                if rec.get("kind") == "doc_summary" and rec.get("doc_id") in doc_ids
            ]
        prompt = self._build_rag_prompt(question, contexts, summaries)
        try:
            resp = ollama.generate(model=llm_model, prompt=prompt)  # type: ignore[call-arg]
            answer = (resp.get("response") or "").strip()
        except Exception as exc:
            raise RuntimeError(f"Ollama-Fehler: {exc}") from exc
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


def _cli_main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="veco-ai - Vectorise & RAG Retrieval (modulare Version)")
    ap.add_argument("input", nargs="?", help="Datei (txt/pdf/docx/pptx/image/audio/video)")
    ap.add_argument("--compress", action="store_true", help="Dokument-Zusammenfassung speichern")
    ap.add_argument("--json", default="vector_db.json", help="JSON-Fallback-Datei")
    ap.add_argument("--use-sqlite", default=None, help="Pfad zu SQLite-DB (optional)")
    ap.add_argument("--use-mongo", default=None, help="Mongo URI (optional, z.B. mongodb://localhost:27017)")
    ap.add_argument("--mongo-db", default="veco_db", help="Mongo DB Name (nur CLI)")
    ap.add_argument("--mongo-col", default="entries", help="Mongo Collection (nur CLI)")
    ap.add_argument("--vision", default=None, help="Bildmodus: classify|caption|both|'' (None=AUTO)")
    ap.add_argument("--topk", type=int, default=5, help="Top-K für Bildklassifikation")
    ap.add_argument("--diarize", default=None, choices=["true", "false"], help="Diarization erzwingen true/false (None=AUTO)")

    args = ap.parse_args()

    storage_kind: Optional[str] = None
    storage_kwargs: Optional[Dict[str, Any]] = None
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
        print("Keine Eingabedatei angegeben. Beispiele:")
        print("  python -m veco_ai.veco_ai docs/report.pdf --compress --json vector_db.json --use-sqlite data/veco.sqlite")
        print("  python -m veco_ai.veco_ai sample.wav --diarize true --json vector_db.json")
        print("  python -m veco_ai.veco_ai image.jpg --vision both --json vector_db.json")

    veco.close()


if __name__ == "__main__":
    _cli_main()
