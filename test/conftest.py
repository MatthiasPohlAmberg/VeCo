"""
Pytest configuration and shared fixtures for veco-ai test suite.
"""

import os
import tempfile
import pytest
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Provide a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_text_file(temp_dir):
    """Create a sample text file."""
    text_file = os.path.join(temp_dir, "sample.txt")
    Path(text_file).write_text(
        "First sentence. Second sentence. Third sentence. " * 50,
        encoding="utf-8"
    )
    return text_file


@pytest.fixture
def sample_json_db(temp_dir):
    """Provide a path for a JSON database."""
    return os.path.join(temp_dir, "test_db.json")


@pytest.fixture
def multiple_text_files(temp_dir):
    """Create multiple sample text files."""
    files = []
    for i in range(3):
        text_file = os.path.join(temp_dir, f"document_{i}.txt")
        Path(text_file).write_text(
            f"Document {i}. " * 40,
            encoding="utf-8"
        )
        files.append(text_file)
    return files


@pytest.fixture
def large_text_file(temp_dir):
    """Create a large text file for chunking tests."""
    text_file = os.path.join(temp_dir, "large_doc.txt")
    # ~5000 chars to test multi-chunk behavior
    text = "This is a sample sentence. " * 200
    Path(text_file).write_text(text, encoding="utf-8")
    return text_file


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "unit: unit tests that require no external resources"
    )
    config.addinivalue_line(
        "markers", "integration: integration tests with file I/O"
    )
    config.addinivalue_line(
        "markers", "slow: tests that take a long time to run"
    )
    config.addinivalue_line(
        "markers", "gpu: tests requiring GPU/CUDA"
    )
    config.addinivalue_line(
        "markers", "audio: tests requiring audio processing"
    )
    config.addinivalue_line(
        "markers", "llm: tests requiring LLM (Ollama)"
    )
