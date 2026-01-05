# veco-ai

veco-ai is a Python toolkit (Python 3.10-3.11) that converts a broad range of document types - text, PDF, Word, PowerPoint, images, audio, and video - into vector representations that can be queried through Retrieval Augmented Generation (RAG).  
Embeddings are stored inside a FAISS index and can optionally be persisted to JSON (fallback), SQLite, or MongoDB. The integrated RAG interface lets you query knowledge bases via local **Ollama** models. The current codebase is modularised into small units (`audio.py`, `embedding.py`, `vision.py`, `deps.py`) with `veco_ai.py` orchestrating everything.

## Features

- Automatic **input detection** for text, PDF, Word, PowerPoint, images, audio, and video
- **Text extraction** via `pdfplumber`, `python-docx`, `python-pptx`, `pytesseract`, `moviepy`, and `whisper`
- **Speaker diarization** (optional external module `veco_diarization.py` if available)
- **Vision extensions**:
  - OCR via `pytesseract`
  - CNN classification (torchvision ResNet)
  - External image captioning (optional via `veco_pic_describe`)
- **Chunking with overlap** for RAG-ready embeddings
- **Optional summaries** generated with Ollama models (stored separately, never used as embedding input)
- **FAISS index** for efficient retrieval
- **Persistence** backends: JSON (fallback, stand-alone), SQLite, or MongoDB
- **RAG queries**: End-to-end helper (`query()`) that retrieves context and triggers an Ollama response

## Project Structure (current)

```
.
|-- veco_ai/
|   |-- __init__.py           # Public API (Vectorize)
|   |-- veco_ai.py            # Orchestrator: detection, extraction, chunking, RAG
|   |-- embedding.py          # SBERT loading + deterministic fallback embedder
|   |-- audio.py              # Whisper loading + audio/video transcription
|   |-- vision.py             # torchvision classification + external captions
|   `-- deps.py               # Safe optional imports (torch, faiss, whisper, ollama, ...)
|-- test/                     # Unit + integration tests
|-- uml/                      # PlantUML source diagrams (text-based)
|-- UML/                      # Legacy rendered diagrams (PDF/SVG)
|-- requirements*.txt
|-- pyproject.toml / setup.py
`-- run_tests.py              # Helper to run pytest locally
```

## Dependencies

- Python 3.10 or 3.11
- `torch`, `torchaudio`, `torchvision` (CPU wheels via PyPI; follow the official PyTorch guide for CUDA)
- `sentence-transformers`
- `faiss-cpu`
- `openai-whisper`
- `pdfplumber`
- `pytesseract`
- `pillow`
- `moviepy`
- `python-docx`
- `python-pptx`
- `numpy` and `scipy`
- `ollama`
- `webrtcvad-wheels`, `librosa`, `soundfile`, `speechbrain`
- (See `requirements.txt` / `pyproject.toml` for exact versions)

## Installation

### 1. Create a virtual environment and install dependencies (Windows PowerShell)

The setup script **automatically detects NVIDIA GPUs** and installs the appropriate PyTorch wheels:

**Auto-detect GPU (recommended):**
```powershell
# Run in PowerShell (if execution policy blocks it, prepend: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)
& .\setup_venv.ps1
```

**Force GPU installation** (even if `nvidia-smi` is not detected):
```powershell
& .\setup_venv.ps1 -UseGPU
```

**Alternative: Manual venv + pip:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CPU variant (default)
pip install -r requirements.txt

# GPU variant (CUDA 12.8)
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio --extra-index-url https://pypi.org/simple
pip install -r requirements.txt  # (will skip torch packages already installed)
```

**Linux / macOS:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Install development dependencies

**Development installation (with tests, linting, type checking):**
```bash
pip install -r requirements-dev.txt
```

**Or install from source:**
```bash
pip install -e .                    # Standard
pip install -e .[dev]               # With dev extras
```

### 3. PyTorch GPU Configuration (Optional)

The `setup_venv.ps1` script **automatically detects and configures GPU support** on Windows:
- If `nvidia-smi` is found, GPU wheels (CUDA 12.8) are installed.
- If not found or on CPU-only systems, CPU wheels are installed.

To manually switch versions:
- **CUDA 12.8:** Use `https://download.pytorch.org/whl/cu128`
- **CUDA 12.1:** Use `https://download.pytorch.org/whl/cu121`
- **CUDA 11.8:** Use `https://download.pytorch.org/whl/cu118`
- See the [PyTorch installation guide](https://pytorch.org/get-started/locally/) for other versions.

### 4. Run tests (optional, dev installation only)

```bash
# Run all tests
pytest test/ -v

# Run with coverage
pytest test/ --cov=veco_ai --cov-report=html

# Run specific test module
pytest test/test_veco_ai.py -v
```

See [TESTING.md](TESTING.md) for complete testing documentation.

## Usage

### Example script (`test/veco_test.py`)

```bash
python test/veco_test.py
```

The script loads or creates `vector_db.json`, vectorizes all files in the `test_data/` folder, and saves the updated database.

### Direct usage in Python

```python
from veco_ai import Vectorize

# JSON fallback backend
veco = Vectorize(preload_json_path="vector_db.json")

# Vectorize a file
veco.vectorize("path/to/file.pdf", use_compression=True)

# Persist the database
veco.save_database("vector_db.json")

# Run a RAG query (Ollama required)
res = veco.query(
    database="vector_db.json",
    question="What is this document about?",
    llm_model="gemma3:12b",
)
print(res["answer"])
```

## Architecture

The central class is `Vectorize`:

- **Input detection**: identifies the file type and dispatches to specialised extractors
- **Extraction**: text (txt/pdf/docx/pptx), OCR (pytesseract), audio/video (Whisper), optional vision extras
- **Chunking**: splits text into overlapping segments via `chunk_text`
- **Embedding**: uses `sentence-transformers` when available, otherwise a deterministic fallback
- **Indexing**: FAISS `IndexIDMap` stores embeddings with stable IDs
- **Storage**: JSON fallback or optional external backends (SQLite/MongoDB via `storages.py`)
- **RAG**: retrieves relevant context and can call Ollama for summaries/answers when installed

### UML diagrams (PlantUML)

Text-based PlantUML sources live in `uml/`:

- `uml/architecture_component.puml` — Component overview of the modular layout
- `uml/vectorize_sequence.puml` — Sequence flow of the `vectorize()` pipeline

Render locally (requires PlantUML + Java or Docker):

```bash
plantuml uml/architecture_component.puml uml/vectorize_sequence.puml
```

## Development

### Install development dependencies

```bash
pip install -r requirements-dev.txt
# or
pip install -e .[dev]
```

### Run linting and tests

```bash
# Run all tests with coverage
pytest test/ -v --cov=veco_ai

# Format code
black veco_ai/ test/

# Lint code
ruff check veco_ai/ test/

# Type checking
mypy veco_ai/
```

### Documentation

For comprehensive testing guide, architecture review, and optimization recommendations, see:
- [TESTING.md](TESTING.md) — Testing guide and troubleshooting
- [CODE_OPTIMIZATION.md](CODE_OPTIMIZATION.md) — Architecture analysis and optimization roadmap
- [.github/copilot-instructions.md](.github/copilot-instructions.md) — AI agent guidance

## License

The project is released under the terms of [CC0 1.0 Universal](LICENSE).
