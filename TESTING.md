# Testing veco-ai

This project uses **pytest** for unit and integration tests. All tests are self contained and rely only on the Python code in `veco_ai/` plus the bundled fixtures in `test/`.

## Prerequisites

- Activate your virtual environment and install dev dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # or .\.venv\Scripts\activate on Windows
pip install -r requirements-dev.txt
```

## Running tests

Run everything (default verbosity):

```bash
pytest test/
```

Run with verbose output:

```bash
pytest test/ -v
```

Run a single test or class:

```bash
pytest test/test_veco_ai.py::TestVectorizeRetrieval::test_retrieve_context_with_data -vv
```

Use the helper script (adds coverage when requested):

```bash
python run_tests.py                # verbose pytest
python run_tests.py --coverage     # adds --cov reports
python run_tests.py --filter "test/test_integration.py::TestRetrieval"  # narrow selection
```

## Coverage

Generate HTML + terminal coverage:

```bash
pytest test/ --cov=veco_ai --cov-report=html --cov-report=term
```

## Notes

- The diarization module (`veco_ai.veco_diarization`) is **not bundled** in the current code layout. Related tests are skipped automatically unless you provide that module yourself.
- Vision and audio tests run in CPU mode by default; GPU is used only when available.
- Tests are designed to avoid network access. Ollama-backed steps are mocked or skipped unless explicitly enabled.
