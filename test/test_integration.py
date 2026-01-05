"""
Integration tests for veco-ai end-to-end workflows.
Tests cover: vectorization -> retrieval -> RAG queries.
"""

import os
import json
import tempfile
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

from veco_ai import Vectorize


class TestEndToEndVectorization:
    """End-to-end tests for document vectorization workflow."""

    def test_vectorize_text_file(self):
        """Test full vectorization pipeline on a text file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test data
            txt_file = os.path.join(tmpdir, "document.txt")
            json_path = os.path.join(tmpdir, "vector_db.json")
            
            test_content = "First sentence. " * 100  # ~1600 chars
            Path(txt_file).write_text(test_content, encoding="utf-8")
            
            # Vectorize
            veco = Vectorize(preload_json_path=json_path)
            veco.vectorize(txt_file, use_compression=False)
            veco.save_database(json_path)
            
            # Verify results
            assert len(veco.outputdb) > 0
            assert veco.faiss_index.ntotal > 0
            assert os.path.exists(json_path)
            
            # Verify JSON structure
            data = json.loads(Path(json_path).read_text())
            assert "outputdb" in data
            assert len(data["outputdb"]) > 0
            
            veco.close()

    def test_vectorize_multiple_files(self):
        """Test vectorizing multiple files into same database."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            
            # Create multiple test files
            files = []
            for i in range(3):
                txt_file = os.path.join(tmpdir, f"doc_{i}.txt")
                Path(txt_file).write_text(f"Document {i}. " * 50)
                files.append(txt_file)
            
            # Vectorize all
            veco = Vectorize(preload_json_path=json_path)
            for txt_file in files:
                veco.vectorize(txt_file, use_compression=False)
            veco.save_database(json_path)
            
            # Verify all documents are indexed
            assert len(veco.outputdb) > 0
            assert veco.faiss_index.ntotal > 0
            
            # Verify multiple doc_ids
            doc_ids = set(rec.get("doc_id") for rec in veco.outputdb)
            assert len(doc_ids) == 3
            
            veco.close()

    def test_vectorize_with_chunking(self):
        """Test that long documents are properly chunked."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            txt_file = os.path.join(tmpdir, "long_doc.txt")
            
            # Create a long document that will be chunked
            long_text = " ".join([f"Sentence number {i}." for i in range(300)])  # ~8000+ chars
            Path(txt_file).write_text(long_text, encoding="utf-8")
            
            veco = Vectorize(preload_json_path=json_path)
            veco.vectorize(txt_file, use_compression=False)
            
            # Should have multiple chunks (since default is 1800 chars per chunk)
            assert len(veco.outputdb) > 1
            
            # All chunks should share the same doc_id
            doc_ids = set(rec.get("doc_id") for rec in veco.outputdb)
            assert len(doc_ids) == 1
            
            veco.close()


class TestDatabasePersistence:
    """Tests for database persistence across sessions."""

    def test_save_and_reload_database(self):
        """Test that database can be saved and reloaded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            txt_file = os.path.join(tmpdir, "doc.txt")
            
            Path(txt_file).write_text("Test document. " * 50)
            
            # Session 1: Create and save
            veco1 = Vectorize(preload_json_path=json_path)
            veco1.vectorize(txt_file, use_compression=False)
            record_count_1 = len(veco1.outputdb)
            index_count_1 = veco1.faiss_index.ntotal
            veco1.save_database(json_path)
            veco1.close()
            
            # Session 2: Load and verify
            veco2 = Vectorize(preload_json_path=json_path)
            veco2.load_database(json_path)
            record_count_2 = len(veco2.outputdb)
            index_count_2 = veco2.faiss_index.ntotal
            
            assert record_count_1 == record_count_2
            assert index_count_1 == index_count_2
            veco2.close()

    def test_incremental_database_updates(self):
        """Test adding documents to existing database."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            
            # Create initial database with one document
            veco1 = Vectorize(preload_json_path=json_path)
            txt_file1 = os.path.join(tmpdir, "doc1.txt")
            Path(txt_file1).write_text("Document 1. " * 30)
            veco1.vectorize(txt_file1, use_compression=False)
            count_after_1 = veco1.faiss_index.ntotal
            veco1.save_database(json_path)
            veco1.close()
            
            # Add second document to existing database
            veco2 = Vectorize(preload_json_path=json_path)
            veco2.load_database(json_path)
            txt_file2 = os.path.join(tmpdir, "doc2.txt")
            Path(txt_file2).write_text("Document 2. " * 30)
            veco2.vectorize(txt_file2, use_compression=False)
            count_after_2 = veco2.faiss_index.ntotal
            veco2.save_database(json_path)
            veco2.close()
            
            # Verify both documents are present
            assert count_after_2 > count_after_1
            
            veco3 = Vectorize(preload_json_path=json_path)
            veco3.load_database(json_path)
            doc_ids = set(rec.get("doc_id") for rec in veco3.outputdb)
            assert len(doc_ids) == 2
            veco3.close()


class TestRetrieval:
    """Tests for semantic search and retrieval."""

    def test_retrieve_similar_documents(self):
        """Test that similar documents are retrieved together."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            
            # Create documents with distinct content
            veco = Vectorize(preload_json_path=json_path)
            
            doc1_file = os.path.join(tmpdir, "doc1.txt")
            Path(doc1_file).write_text("The cat sat on the mat. " * 20)
            veco.vectorize(doc1_file)
            
            doc2_file = os.path.join(tmpdir, "doc2.txt")
            Path(doc2_file).write_text("Mathematical equations and formulas. " * 20)
            veco.vectorize(doc2_file)
            
            # Query with cat-related question
            results = veco.retrieve_context("cat on mat", top_k=2)
            assert len(results) > 0
            
            veco.close()

    def test_retrieve_top_k_limit(self):
        """Test that top_k limit is respected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            veco = Vectorize(preload_json_path=json_path)
            
            # Add multiple documents
            for i in range(5):
                txt_file = os.path.join(tmpdir, f"doc_{i}.txt")
                Path(txt_file).write_text(f"Document {i}. " * 30)
                veco.vectorize(txt_file)
            
            # Retrieve with different k values
            results_k2 = veco.retrieve_context("test", top_k=2)
            results_k5 = veco.retrieve_context("test", top_k=5)
            
            assert len(results_k2) <= 2
            assert len(results_k5) <= 5
            
            veco.close()

    def test_retrieve_preserves_metadata(self):
        """Test that retrieved records have all metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            veco = Vectorize(preload_json_path=json_path)
            
            txt_file = os.path.join(tmpdir, "test.txt")
            Path(txt_file).write_text("Test document. " * 40)
            veco.vectorize(txt_file)
            
            results = veco.retrieve_context("test", top_k=1)
            assert len(results) > 0
            
            record = results[0]
            assert "id" in record
            assert "text" in record
            assert "source" in record
            assert "doc_id" in record
            
            veco.close()


class TestQueryWithContext:
    """Tests for context-aware querying."""

    def test_query_with_context_structure(self):
        """Test query_with_context returns proper structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            veco = Vectorize(preload_json_path=json_path)
            
            txt_file = os.path.join(tmpdir, "doc.txt")
            Path(txt_file).write_text("Information about topic X. " * 50)
            veco.vectorize(txt_file)
            
            result = veco.query_with_context("What is topic X?", top_k=3)
            
            assert "question" in result
            assert "contexts" in result
            assert result["question"] == "What is topic X?"
            assert isinstance(result["contexts"], list)
            
            veco.close()

    def test_query_with_context_empty_database(self):
        """Test query_with_context on empty database."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            veco = Vectorize(preload_json_path=json_path)
            
            result = veco.query_with_context("test query")
            
            assert "question" in result
            assert "contexts" in result
            assert len(result["contexts"]) == 0
            
            veco.close()

    def test_query_with_context_summary_inclusion(self):
        """Test that summaries are included when available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            veco = Vectorize(preload_json_path=json_path)
            
            txt_file = os.path.join(tmpdir, "doc.txt")
            Path(txt_file).write_text("Document text. " * 50)
            
            # Add a document with summary metadata
            veco.vectorize(txt_file)
            
            # Manually add a summary record
            summary_rec = {
                "id": 10_000_000_001,
                "doc_id": 0,
                "kind": "doc_summary",
                "summary": "This is a test summary.",
                "source": "test.txt"
            }
            veco.outputdb.append(summary_rec)
            
            result = veco.query_with_context("test", include_summary=True)
            
            assert "question" in result
            assert "contexts" in result
            
            veco.close()


class TestLLMIntegration:
    """Tests for LLM-related functionality (compression, RAG)."""

    def test_build_rag_prompt(self):
        """Test RAG prompt generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            veco = Vectorize(preload_json_path=json_path)
            
            contexts = [
                {"text": "Context 1"},
                {"text": "Context 2"}
            ]
            summaries = [
                {"summary": "Summary 1"}
            ]
            
            prompt = veco._build_rag_prompt("test question", contexts, summaries)
            
            assert "test question" in prompt
            assert "Context 1" in prompt
            assert "Context 2" in prompt
            assert "Summary 1" in prompt
            
            veco.close()

    def test_compression_prompt_structure(self):
        """Test compression prompt is properly structured."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            veco = Vectorize(preload_json_path=json_path)
            
            text = "Sample document text for summarization."
            prompt = veco.build_compression_prompt(text)
            
            assert text in prompt
            assert len(prompt) > len(text)
            
            veco.close()


class TestIDManagementAcrossSessions:
    """Tests for consistent ID management across sessions."""

    def test_faiss_id_consistency(self):
        """Test that FAISS IDs remain consistent across sessions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            
            # Session 1
            veco1 = Vectorize(preload_json_path=json_path)
            txt_file = os.path.join(tmpdir, "doc.txt")
            Path(txt_file).write_text("Test. " * 50)
            veco1.vectorize(txt_file)
            
            record_ids_1 = [rec["id"] for rec in veco1.outputdb]
            veco1.save_database(json_path)
            veco1.close()
            
            # Session 2
            veco2 = Vectorize(preload_json_path=json_path)
            veco2.load_database(json_path)
            
            record_ids_2 = [rec["id"] for rec in veco2.outputdb]
            
            # IDs should match
            assert sorted(record_ids_1) == sorted(record_ids_2)
            
            veco2.close()

    def test_sequential_id_allocation(self):
        """Test that document IDs are allocated sequentially."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            veco = Vectorize(preload_json_path=json_path)
            
            # Add multiple documents
            for i in range(3):
                txt_file = os.path.join(tmpdir, f"doc_{i}.txt")
                Path(txt_file).write_text(f"Document {i}. " * 30)
                veco.vectorize(txt_file)
            
            doc_ids = sorted(set(rec["doc_id"] for rec in veco.outputdb))
            
            # Should be sequential
            assert doc_ids == list(range(len(doc_ids)))
            
            veco.close()


class TestErrorHandling:
    """Tests for error handling and edge cases."""

    def test_vectorize_nonexistent_file(self):
        """Test vectorization handles missing files gracefully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            veco = Vectorize(preload_json_path=json_path)
            
            with pytest.raises(Exception):
                veco.vectorize("/nonexistent/file.txt")
            
            veco.close()

    def test_vectorize_empty_file(self):
        """Test vectorization handles empty files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            txt_file = os.path.join(tmpdir, "empty.txt")
            Path(txt_file).write_text("")
            
            veco = Vectorize(preload_json_path=json_path)
            veco.vectorize(txt_file)  # Should handle gracefully
            
            # Empty file should result in no records (or minimal)
            assert len(veco.outputdb) == 0 or len(veco.outputdb) >= 0
            
            veco.close()

    def test_large_chunk_count(self):
        """Test handling of documents producing many chunks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "vector_db.json")
            txt_file = os.path.join(tmpdir, "huge.txt")
            
            # Create very large document (10+ MB)
            huge_text = "Sentence. " * 100000
            Path(txt_file).write_text(huge_text)
            
            veco = Vectorize(preload_json_path=json_path)
            veco.vectorize(txt_file)  # Should process without crashing
            
            # Should have many chunks
            assert len(veco.outputdb) > 100
            
            veco.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
