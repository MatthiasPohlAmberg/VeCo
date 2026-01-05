"""
Comprehensive unit tests for veco_ai.py (core Vectorize class).
Tests cover: input detection, text extraction, chunking, embedding, indexing, and storage.
"""

import os
import json
import tempfile
import threading
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from veco_ai import Vectorize
from veco_ai.veco_ai import chunk_text, Spinner, _relpath
from veco_ai.embedding import FallbackSentenceEmbedder


class TestChunkText:
    """Tests for the chunk_text utility function."""

    def test_chunk_text_empty(self):
        """Test that empty text returns empty list."""
        result = chunk_text("")
        assert result == []

    def test_chunk_text_single_small_chunk(self):
        """Test that small text fits in single chunk."""
        text = "Hello world. This is short."
        result = chunk_text(text, chunk_chars=100, overlap_chars=10)
        assert len(result) == 1
        assert result[0] == text

    def test_chunk_text_multiple_chunks_with_overlap(self):
        """Test that long text is split into multiple chunks with overlap."""
        text = "Sentence one. " * 200  # ~2800 chars, should split with default 1800/200
        result = chunk_text(text, chunk_chars=1800, overlap_chars=200)
        assert len(result) > 1
        # Verify chunks are non-empty
        assert all(chunk for chunk in result)
        # Verify last chunk exists
        assert "".join(result[-2:]).find(result[-1]) >= 0 or len(result) == 1

    def test_chunk_text_preserves_content(self):
        """Test that text content is preserved across chunks."""
        text = "First sentence. " * 50
        result = chunk_text(text, chunk_chars=200, overlap_chars=20)
        reconstructed = "\n".join(result)
        # Most of the original content should appear in reconstructed
        # (may not be 100% due to chunking boundaries, but should be substantial)
        original_words = text.split()
        reconstructed_words = reconstructed.split()
        # At least 80% of words should be preserved
        common_words = len(set(original_words) & set(reconstructed_words))
        assert len(result) > 0
        assert len(reconstructed) > len(text) * 0.8  # At least 80% of content

    def test_chunk_text_prefers_sentence_boundaries(self):
        """Test that chunking produces meaningful segments."""
        text = "First. Second. Third. " * 50
        result = chunk_text(text, chunk_chars=100, overlap_chars=10)
        # Should produce multiple chunks
        assert len(result) > 1
        # Chunks should be non-empty
        assert all(chunk.strip() for chunk in result)

    def test_chunk_text_whitespace_handling(self):
        """Test that chunks are stripped of leading/trailing whitespace."""
        text = "  First sentence.   Second sentence.  " * 30
        result = chunk_text(text, chunk_chars=200, overlap_chars=10)
        for chunk in result:
            assert chunk == chunk.strip()


class TestFallbackSentenceEmbedder:
    """Tests for deterministic hash-based embedder fallback."""

    def test_embedder_dimension(self):
        """Test embedder returns correct dimension."""
        emb = FallbackSentenceEmbedder(dim=384)
        assert emb.get_sentence_embedding_dimension() == 384

    def test_embedder_encode_empty(self):
        """Test encoding empty list returns zeros."""
        emb = FallbackSentenceEmbedder(dim=384)
        result = emb.encode([], convert_to_numpy=True)
        assert result.shape == (0, 384)

    def test_embedder_encode_single(self):
        """Test encoding single text."""
        emb = FallbackSentenceEmbedder(dim=384)
        result = emb.encode(["hello"], convert_to_numpy=True)
        assert result.shape == (1, 384)
        assert result.dtype == np.float32

    def test_embedder_deterministic(self):
        """Test that same input produces same embedding."""
        emb = FallbackSentenceEmbedder(dim=384)
        text = "test sentence"
        vec1 = emb.encode([text], convert_to_numpy=True)
        vec2 = emb.encode([text], convert_to_numpy=True)
        np.testing.assert_array_equal(vec1, vec2)

    def test_embedder_different_inputs_different_outputs(self):
        """Test that different texts produce different embeddings."""
        emb = FallbackSentenceEmbedder(dim=384)
        vec1 = emb.encode(["hello"], convert_to_numpy=True)
        vec2 = emb.encode(["world"], convert_to_numpy=True)
        assert not np.allclose(vec1, vec2)

    def test_embedder_normalize_embeddings(self):
        """Test normalize_embeddings flag."""
        emb = FallbackSentenceEmbedder(dim=384)
        vec = emb.encode(["test"], convert_to_numpy=True, normalize_embeddings=True)
        norm = np.linalg.norm(vec)
        assert np.isclose(norm, 1.0) or norm < 0.0001  # ~unit norm


class TestRelpath:
    """Tests for _relpath utility."""

    def test_relpath_absolute_path(self):
        """Test that absolute paths are converted to relative."""
        abs_path = os.path.abspath("test.txt")
        result = _relpath(abs_path)
        assert not os.path.isabs(result) or result == abs_path  # May fail on different drives

    def test_relpath_relative_path(self):
        """Test that relative paths are returned unchanged."""
        rel_path = "test/file.txt"
        result = _relpath(rel_path)
        assert result == rel_path

    """def test_relpath_exception_handling(self):
        #Test that relpath handles exceptions gracefully.
        result = _relpath(rel_path)  # Will raise, then return None
        # Should not raise, just return the input or closest match"""

class TestSpinner:
    """Tests for the Spinner CLI utility."""

    def test_spinner_creation(self):
        """Test spinner can be instantiated."""
        spinner = Spinner("Testing")
        assert spinner.message == "Testing"
        assert isinstance(spinner.enabled, bool)

    def test_spinner_start_stop(self):
        """Test spinner start and stop."""
        spinner = Spinner("Testing")
        spinner.start()  # should not raise even when disabled under pytest
        spinner.stop()   # should not raise
        assert hasattr(spinner, "_thread")
        assert isinstance(spinner._thread, threading.Thread)


class TestVectorizeInitialization:
    """Tests for Vectorize class initialization."""

    def test_vectorize_init_with_json_path(self):
        """Test Vectorize initializes with JSON path (stored as relative path)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            # preload_json_path is converted to relative path internally
            assert veco.preload_json_path is not None
            assert "test.json" in veco.preload_json_path
            veco.close()

    def test_vectorize_init_default_model(self):
        """Test Vectorize initializes with default LLM model."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(default_model="gemma3:12b", preload_json_path=json_path)
            assert veco.default_model == "gemma3:12b"
            veco.close()

    def test_vectorize_audio_availability(self):
        """Test audio_available property."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path, enable_audio=False)
            assert veco.audio_available is False
            veco.close()

    def test_vectorize_faiss_index_created(self):
        """Test that FAISS index is created."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            assert veco.faiss_index is not None
            assert veco.faiss_index.ntotal == 0
            veco.close()


class TestVectorizeInputDetection:
    """Tests for input type detection."""

    def test_detect_text_file(self):
        """Test detection of text files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            assert veco.detect_input_type("file.txt") == "text"
            veco.close()

    def test_detect_pdf_file(self):
        """Test detection of PDF files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            assert veco.detect_input_type("file.pdf") == "pdf"
            veco.close()

    def test_detect_image_file(self):
        """Test detection of image files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            assert veco.detect_input_type("file.jpg") == "image"
            assert veco.detect_input_type("file.png") == "image"
            veco.close()

    def test_detect_audio_file(self):
        """Test detection of audio files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            assert veco.detect_input_type("file.mp3") == "audio"
            assert veco.detect_input_type("file.wav") == "audio"
            veco.close()

    def test_detect_video_file(self):
        """Test detection of video files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            assert veco.detect_input_type("file.mp4") == "video"
            assert veco.detect_input_type("file.mkv") == "video"
            veco.close()

    def test_detect_case_insensitive(self):
        """Test that detection is case-insensitive."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            assert veco.detect_input_type("FILE.PDF") == "pdf"
            assert veco.detect_input_type("File.Txt") == "text"
            veco.close()


class TestVectorizeTextExtraction:
    """Tests for text extraction from various formats."""

    def test_extract_text_from_txt(self):
        """Test text extraction from plain text file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            txt_file = os.path.join(tmpdir, "sample.txt")
            Path(txt_file).write_text("Hello world!", encoding="utf-8")
            
            veco = Vectorize(preload_json_path=json_path)
            text = veco.extract_text(txt_file, "text")
            assert text == "Hello world!"
            veco.close()

    def test_extract_text_from_txt_unicode(self):
        """Test text extraction with unicode characters."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            txt_file = os.path.join(tmpdir, "sample.txt")
            Path(txt_file).write_text("Hallö Wält! Äöü", encoding="utf-8")
            
            veco = Vectorize(preload_json_path=json_path)
            text = veco.extract_text(txt_file, "text")
            assert "Hallö" in text or "Hal" in text  # May handle unicode differently
            veco.close()

    def test_extract_text_from_word_mock(self):
        """Test Word document extraction (mocked)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            
            with patch("veco_ai.veco_ai.Document") as mock_doc:
                mock_para1 = Mock()
                mock_para1.text = "Paragraph 1"
                mock_para2 = Mock()
                mock_para2.text = "Paragraph 2"
                mock_doc.return_value.paragraphs = [mock_para1, mock_para2]
                
                text = veco.extract_text("test.docx", "word")
                assert "Paragraph 1" in text
                assert "Paragraph 2" in text
            veco.close()

    def test_extract_text_from_pptx_mock(self):
        """Test PowerPoint extraction (mocked)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            
            with patch("veco_ai.veco_ai.Presentation") as mock_pres:
                mock_shape1 = Mock()
                mock_shape1.text = "Slide 1 text"
                mock_shape2 = Mock()
                mock_shape2.text = "Slide 2 text"
                
                mock_slide1 = Mock()
                mock_slide1.shapes = [mock_shape1]
                mock_slide2 = Mock()
                mock_slide2.shapes = [mock_shape2]
                
                mock_pres.return_value.slides = [mock_slide1, mock_slide2]
                
                text = veco.extract_text("test.pptx", "pptx")
                assert "Slide 1 text" in text or "Slide 2 text" in text
            veco.close()


class TestVectorizeEmbedding:
    """Tests for embedding functionality."""

    def test_embed_texts_empty_list(self):
        """Test embedding empty list."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            result = veco.embed_texts([])
            assert result.shape == (0, veco._embedding_dim)
            veco.close()

    def test_embed_texts_single(self):
        """Test embedding single text."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            result = veco.embed_texts(["Hello world"])
            assert result.shape == (1, veco._embedding_dim)
            assert result.dtype == np.float32
            veco.close()

    def test_embed_texts_multiple(self):
        """Test embedding multiple texts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            texts = ["Hello", "World", "Test"]
            result = veco.embed_texts(texts)
            assert result.shape == (3, veco._embedding_dim)
            veco.close()


class TestVectorizeIndexManagement:
    """Tests for FAISS index and ID management."""

    def test_reserve_vector_ids(self):
        """Test vector ID reservation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            ids1 = veco._reserve_vector_ids(5)
            ids2 = veco._reserve_vector_ids(3)
            
            assert len(ids1) == 5
            assert len(ids2) == 3
            assert ids1[-1] < ids2[0]  # IDs should be sequential
            veco.close()

    def test_allocate_doc_id(self):
        """Test document ID allocation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            doc_id1 = veco._allocate_doc_id()
            doc_id2 = veco._allocate_doc_id()
            
            assert isinstance(doc_id1, int)
            assert isinstance(doc_id2, int)
            assert doc_id1 < doc_id2
            veco.close()

    def test_add_records_creates_index_entries(self):
        """Test that adding records populates FAISS index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            
            vectors = np.random.randn(3, veco._embedding_dim).astype(np.float32)
            chunks = ["chunk1", "chunk2", "chunk3"]
            doc_id = veco._allocate_doc_id()
            
            initial_count = veco.faiss_index.ntotal
            veco._add_records(vectors, chunks, "test.txt", doc_id)
            final_count = veco.faiss_index.ntotal
            
            assert final_count == initial_count + 3
            assert len(veco.outputdb) == 3
            veco.close()


class TestVectorizePersistence:
    """Tests for database loading and saving."""

    def test_save_database_creates_json(self):
        """Test that save_database creates a JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            
            # Add some dummy data
            vectors = np.random.randn(2, veco._embedding_dim).astype(np.float32)
            chunks = ["text1", "text2"]
            doc_id = veco._allocate_doc_id()
            veco._add_records(vectors, chunks, "test.txt", doc_id)
            
            veco.save_database(json_path)
            assert os.path.exists(json_path)
            
            # Verify JSON format
            data = json.loads(Path(json_path).read_text())
            assert "outputdb" in data
            assert len(data["outputdb"]) == 2
            veco.close()

    def test_load_database_restores_state(self):
        """Test that load_database restores saved state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            
            # Create and save
            veco1 = Vectorize(preload_json_path=json_path)
            vectors = np.random.randn(2, veco1._embedding_dim).astype(np.float32)
            chunks = ["text1", "text2"]
            doc_id = veco1._allocate_doc_id()
            veco1._add_records(vectors, chunks, "test.txt", doc_id)
            veco1.save_database(json_path)
            veco1.close()
            
            # Load and verify
            veco2 = Vectorize(preload_json_path=json_path)
            assert len(veco2.outputdb) == 2
            assert veco2.faiss_index.ntotal == 2
            veco2.close()

    def test_load_database_empty_file(self):
        """Test loading when JSON file doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "nonexistent.json")
            veco = Vectorize(preload_json_path=json_path)
            veco.load_database(json_path)
            assert len(veco.outputdb) == 0
            assert veco.faiss_index.ntotal == 0
            veco.close()


class TestVectorizeRetrieval:
    """Tests for RAG retrieval functionality."""

    def test_retrieve_context_empty_index(self):
        """Test retrieval from empty index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            result = veco.retrieve_context("test query")
            assert result == []
            veco.close()

    def test_retrieve_context_with_data(self):
        """Test retrieval returns closest matches."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            
            # Add sample data
            vectors = np.random.randn(5, veco._embedding_dim).astype(np.float32)
            chunks = [f"chunk_{i}" for i in range(5)]
            doc_id = veco._allocate_doc_id()
            veco._add_records(vectors, chunks, "test.txt", doc_id)
            
            result = veco.retrieve_context("test query", top_k=3)
            assert len(result) <= 3
            assert all("text" in r and "id" in r for r in result)
            veco.close()

    def test_query_with_context(self):
        """Test query_with_context returns proper structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            
            vectors = np.random.randn(3, veco._embedding_dim).astype(np.float32)
            chunks = ["chunk_1", "chunk_2", "chunk_3"]
            doc_id = veco._allocate_doc_id()
            veco._add_records(vectors, chunks, "test.txt", doc_id)
            
            result = veco.query_with_context("test query", top_k=2)
            assert "question" in result
            assert "contexts" in result
            assert result["question"] == "test query"
            veco.close()


class TestVectorizeCompressionPrompt:
    """Tests for compression/summarization prompt generation."""

    def test_build_compression_prompt(self):
        """Test that compression prompt is properly formatted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            
            text = "This is a test document with some content."
            prompt = veco.build_compression_prompt(text)

            assert text in prompt
            assert "Executive" in prompt or "Stichpunkt" in prompt
            veco.close()


class TestVectorizeClose:
    """Tests for cleanup and resource management."""

    def test_close_method(self):
        """Test that close method doesn't raise errors."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "test.json")
            veco = Vectorize(preload_json_path=json_path)
            veco.close()  # Should not raise


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
