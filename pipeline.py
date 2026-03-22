"""
Pipeline - Orchestrates all agents in sequence for end-to-end document processing.

Pipeline steps:
  1. OCR extraction  (OCRAgent)
  2. Text cleaning   (CleaningAgent)
  3. PII redaction   (PIIAgent)
  4. Text chunking   (CleaningAgent.chunk_text)
  5. Embedding       (EmbeddingAgent)
  6. Vector storage  (VectorStore)
"""

import logging
import time
from pathlib import Path

from agents.ocr_agent import OCRAgent
from agents.cleaning_agent import CleaningAgent
from agents.pii_agent import PIIAgent
from agents.embedding_agent import EmbeddingAgent
from database.vector_store import VectorStore

logger = logging.getLogger(__name__)


class DocumentPipeline:
    """
    Orchestrates the full DocuMind AI document processing pipeline.
    Thread-safe (each call is stateless w.r.t. the pipeline instance).
    """

    def __init__(
        self,
        tesseract_cmd: str = None,
        poppler_path: str = None,
        embedding_model: str = None,
        chroma_dir: str = "./chroma_db",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        """
        Args:
            tesseract_cmd: Path to tesseract.exe (Windows only, optional)
            poppler_path: Path to Poppler bin (Windows only, optional)
            embedding_model: sentence-transformers model name
            chroma_dir: Where ChromaDB persists data
            chunk_size: Characters per chunk
            chunk_overlap: Character overlap between consecutive chunks
        """
        logger.info("Initializing DocumentPipeline agents...")
        self.ocr = OCRAgent(tesseract_cmd=tesseract_cmd, poppler_path=poppler_path)
        self.cleaner = CleaningAgent()
        self.pii = PIIAgent()
        self.embedder = EmbeddingAgent(model_name=embedding_model)
        self.store = VectorStore(persist_dir=chroma_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.info("DocumentPipeline ready.")

    def process(self, pdf_path: str, doc_id: str = None) -> dict:
        """
        Run the full pipeline on a PDF file.

        Args:
            pdf_path: Absolute path to the uploaded PDF
            doc_id: Optional document ID. Defaults to the filename stem.

        Returns:
            Comprehensive pipeline result dict
        """
        t_start = time.perf_counter()
        pdf_path = str(pdf_path)
        doc_id = doc_id or Path(pdf_path).stem

        logger.info(f"[Pipeline] START  doc_id={doc_id}  path={pdf_path}")

        result = {
            "doc_id": doc_id,
            "pdf_path": pdf_path,
            "status": "processing",
            "steps": {}
        }

        # ── Step 1: OCR ────────────────────────────────────────────────────────
        t1 = time.perf_counter()
        ocr_result = self.ocr.extract_text(pdf_path)
        result["steps"]["ocr"] = {
            "method": ocr_result["method"],
            "pages": ocr_result["pages"],
            "chars_extracted": len(ocr_result["text"]),
            "error": ocr_result.get("error"),
            "duration_s": round(time.perf_counter() - t1, 3)
        }

        if not ocr_result["text"].strip():
            result["status"] = "error"
            result["error"] = "OCR/extraction produced no text. Check the PDF and Tesseract installation."
            return result

        # ── Step 2: Cleaning ───────────────────────────────────────────────────
        t2 = time.perf_counter()
        clean_result = self.cleaner.clean(ocr_result["text"])
        result["steps"]["cleaning"] = {
            "original_length": clean_result["original_length"],
            "cleaned_length": clean_result["cleaned_length"],
            "reduction_pct": clean_result["reduction_pct"],
            "duration_s": round(time.perf_counter() - t2, 3)
        }

        # ── Step 3: PII Redaction ──────────────────────────────────────────────
        t3 = time.perf_counter()
        pii_result = self.pii.redact(clean_result["text"])
        result["steps"]["pii_redaction"] = {
            "total_redacted": pii_result["total_redacted"],
            "summary": pii_result["summary"],
            "findings": pii_result["findings"][:20],  # cap to first 20 for response size
            "duration_s": round(time.perf_counter() - t3, 3)
        }

        redacted_text = pii_result["redacted_text"]

        # ── Step 4: Chunking ───────────────────────────────────────────────────
        t4 = time.perf_counter()
        chunks = self.cleaner.chunk_text(redacted_text, self.chunk_size, self.chunk_overlap)
        result["steps"]["chunking"] = {
            "num_chunks": len(chunks),
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "duration_s": round(time.perf_counter() - t4, 3)
        }

        if not chunks:
            result["status"] = "error"
            result["error"] = "No text chunks produced after cleaning. Document may be empty or unreadable."
            return result

        # ── Step 5: Embedding ──────────────────────────────────────────────────
        t5 = time.perf_counter()
        embeddings = self.embedder.embed(chunks)
        result["steps"]["embedding"] = {
            "num_embeddings": len(embeddings),
            "embedding_dim": len(embeddings[0]) if embeddings else 0,
            "model": self.embedder.model_name,
            "duration_s": round(time.perf_counter() - t5, 3)
        }

        # ── Step 6: Vector Storage ─────────────────────────────────────────────
        t6 = time.perf_counter()
        store_result = self.store.add_document(
            doc_id=doc_id,
            chunks=chunks,
            embeddings=embeddings,
            metadata={
                "filename": Path(pdf_path).name,
                "pages": ocr_result["pages"],
                "ocr_method": ocr_result["method"],
                "pii_redacted": pii_result["total_redacted"]
            }
        )
        result["steps"]["vector_storage"] = {
            "chunks_stored": store_result["chunks_stored"],
            "collection_total": store_result["collection_total"],
            "duration_s": round(time.perf_counter() - t6, 3)
        }

        # ── Summary ────────────────────────────────────────────────────────────
        total_time = round(time.perf_counter() - t_start, 3)
        result["status"] = "success"
        result["total_duration_s"] = total_time
        result["redacted_text_preview"] = redacted_text[:1000]  # first 1000 chars
        result["chunks_preview"] = chunks[:3]  # first 3 chunks

        logger.info(f"[Pipeline] DONE   doc_id={doc_id}  total={total_time}s")
        return result

    def search(self, query: str, top_k: int = 5, doc_id: str = None) -> dict:
        """
        Run semantic search against the vector store.

        Args:
            query: Natural language search query
            top_k: Number of results to return
            doc_id: Optionally restrict search to a specific document

        Returns:
            dict with query, results list, and metadata
        """
        logger.info(f"[Pipeline] SEARCH query='{query[:50]}...' top_k={top_k}")
        query_emb = self.embedder.embed_single(query)
        results = self.store.search(query_embedding=query_emb, top_k=top_k, doc_id=doc_id)
        return {
            "query": query,
            "top_k": top_k,
            "doc_id_filter": doc_id,
            "results": results,
            "total_results": len(results)
        }
