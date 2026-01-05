**Project Summary**: veco-ai is a small Python toolkit for multimodal vectorization + RAG. The central class is `Vectorize` in `veco_ai/veco_ai.py` which handles input detection, extraction, chunking, embedding (SentenceTransformers / fallback), FAISS indexing and an optional Ollama-backed RAG query flow.

**Quick start (dev, Windows / PowerShell)**:
- `.`: repo root contains `requirements.txt`, `pyproject.toml`, `setup_venv.ps1` and `test/veco_test.py`.
- Create venv & install: run `.\\setup_venv.ps1` (this creates and activates `.venv` and installs `requirements.txt`).
- Run example ingestion: `python test\veco_test.py` (uses `Vectorize(preload_json_path=...)`).
- Run tests / dev extras: `pip install .[dev]` then `pytest`.

**Big picture / architecture (what to know first)**:
- Core: `veco_ai/veco_ai.py` — Vectorize class orchestrates the full pipeline (detect -> extract -> chunk -> embed -> index -> persist -> optional summarize).
- Optional add-ons:
  - `veco_ai/veco_diarization.py` — full diarization pipeline; expected API: `run_file(in_path, **kwargs) -> (ok, out_txt)` and `build_config(...)` (used when `use_diarization` is enabled).
  - `veco_ai/veco_pic_describe.py` — placeholder for external image captioning. If present, veco checks for `describe()` or `run()` functions.
- Storage & retrieval:
  - Default fallback: JSON file (e.g. `vector_db.json`). The code loads/saves `self.outputdb` and populates a FAISS `IndexIDMap(IndexFlatL2(...))`.
  - Optional external backends: a `storages.py` module (not included) may provide `SqliteStorage` and `MongoStorage` classes; `Vectorize(..., storage_kind="sqlite")` triggers lazy import of `storages`.
- Embeddings: `sentence-transformers` (`all-MiniLM-L6-v2`) by default; a deterministic `FallbackSentenceEmbedder` (sha256-hash-based) exists when ST isn't installed.
- ASR: `openai-whisper` is used; audio transcription is guarded and `Vectorize.audio_available` indicates availability.
- LLM: `ollama` is optional — many flows (summaries, queries) check for `ollama` presence and degrade gracefully if missing.

**Important code & patterns to reference**:
- Chunking: `chunk_text()` in `veco_ai/veco_ai.py` — character-based, sentence-aware chunking (~1800 chars, 200 overlap). Use this to reason about RAG context sizes.
- FAISS ID management: `_reserve_vector_ids()` and `_add_records()` guarantee stable, sequential integer IDs for FAISS; summaries use synthetic large IDs (10_000_000_000 + doc_id) and `kind: doc_summary`.
- DB switching: `_switch_database(database)` accepts `*.json` (fallback), `*.sqlite`/`.db` (requires `storages.py`) or `mongodb://...` URIs.
- Vision: `_image_classify()` uses torchvision ResNet50 weights & transforms; external captions use `veco_pic_describe.describe()` or `.run()` if implemented.

**Developer workflows and commands (explicit)**:
- Create venv and install deps (PowerShell):
```
.
\setup_venv.ps1
```
The script creates `.venv`, activates it, and installs `requirements.txt` into that venv.
- Quick local run (example ingestion):
```
python test\veco_test.py
```
- CLI demo from module (example):
```
python -m veco_ai.veco_ai path\to\file.pdf --compress --json vector_db.json
```
- Run tests / linting (after installing dev extras):
```
pip install .[dev]
pytest -q
ruff .
black --check .
```

**Project-specific conventions & gotchas**:
- Relative paths: code prefers relative paths via `_relpath()` to avoid user-specific absolute paths. Tests and saved JSON files live relative to the repo root by default.
- Optional modules are intentionally optional and lazily imported: `veco_diarization`, `veco_pic_describe`, `storages`, and `ollama`. Implementations should match the minimal expected API rather than change callers.
- Whisper/torch/cuda: `Vectorize.__init__` raises clear errors if core dependencies are missing; optional features check and log instead of crashing when reasonable.
- Image captioning: `veco_pic_describe.py` is empty in this repo — add a `describe(image_path, **kwargs)` function to enable captioning without changing `veco_ai`.

**Integration points to be careful with**:
- `storages.py` (external): If you add SQLite/Mongo support, provide `SqliteStorage`/`MongoStorage` with `load_all()`, `upsert(rec)` and `close()` to interoperate with `_switch_database()` and write-through logic.
- Diarization module: `veco_diarization.run_file()` must return a tuple `(ok: bool, out_txt_path: Optional[str])` and produce a text file with speaker tags when successful.
- Ollama: the code calls `ollama.generate(model=..., prompt=...)` and expects `resp.get("response")`. Test with a local Ollama installation or mock the API in unit tests.

**What to update here / common tasks for AI agents**:
- If implementing a new storage backend, add `storages.py` rather than changing `veco_ai` APIs.
- If adding an image captioner, implement `veco_pic_describe.describe()` to keep compatibility.
- Keep chunking parameters in `chunk_text()` if tuning RAG behavior — many heuristics depend on 1800/200 defaults.

**Pointers to read first (files)**:
- `veco_ai/veco_ai.py` — main logic and many examples of internal conventions
- `veco_ai/veco_diarization.py` — diarization pipeline and expected APIs
- `test/veco_test.py` — example ingestion workflow
- `setup_venv.ps1`, `requirements.txt`, `pyproject.toml` — environment and dependency pins

Please review the instructions for any missing project-specific details you want included (CI, preferred commit message style, or required environment variables). I can iterate on examples or merge additional content from an existing `.github/copilot-instructions.md` you prefer to keep.
