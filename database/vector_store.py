"""
Vector Store - ChromaDB integration for storing and querying document embeddings.
"""

import logging
import uuid
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    logger.error("chromadb not installed. Run: pip install chromadb")


class VectorStore:
    """
    Wraps ChromaDB to provide:
    - Persistent local storage of document embeddings
    - Upsert of chunks with metadata
    - Semantic similarity search
    """

    COLLECTION_NAME = "documind_docs"

    def __init__(self, persist_dir: str = "./chroma_db"):
        """
        Args:
            persist_dir: Directory where ChromaDB will store its data.
        """
        if not CHROMADB_AVAILABLE:
            raise RuntimeError("chromadb is not installed.")

        self.persist_dir = str(Path(persist_dir).resolve())
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

        logger.info(f"Initializing ChromaDB at: {self.persist_dir}")

        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # use cosine distance
        )

        logger.info(f"ChromaDB collection '{self.COLLECTION_NAME}' ready. "
                    f"Existing docs: {self._collection.count()}")

    # ──────────────────────────────────────────────────────────────────────────
    # Write operations
    # ──────────────────────────────────────────────────────────────────────────

    def add_document(
        self,
        doc_id: str,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: Optional[dict] = None
    ) -> dict:
        """
        Store a document's chunks and embeddings in ChromaDB.

        Args:
            doc_id: Unique document identifier (e.g., filename or UUID)
            chunks: List of text chunks
            embeddings: List of embedding vectors (parallel to chunks)
            metadata: Extra metadata to attach to every chunk

        Returns:
            dict with: doc_id, chunks_stored, collection_total
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"chunks({len(chunks)}) and embeddings({len(embeddings)}) must have equal length")

        base_meta = metadata or {}
        ids = []
        docs = []
        embs = []
        metas = []

        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{doc_id}__chunk_{i}"
            ids.append(chunk_id)
            docs.append(chunk)
            embs.append(emb)
            metas.append({
                **base_meta,
                "doc_id": doc_id,
                "chunk_index": i,
                "chunk_count": len(chunks)
            })

        # ChromaDB upsert (safe for re-processing same doc)
        self._collection.upsert(
            ids=ids,
            documents=docs,
            embeddings=embs,
            metadatas=metas
        )

        total = self._collection.count()
        logger.info(f"Stored {len(chunks)} chunks for doc '{doc_id}'. Collection total: {total}")

        return {
            "doc_id": doc_id,
            "chunks_stored": len(chunks),
            "collection_total": total
        }

    def delete_document(self, doc_id: str) -> dict:
        """
        Remove all chunks for a given document from the collection.
        """
        results = self._collection.get(where={"doc_id": doc_id})
        ids_to_delete = results.get("ids", [])

        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
            logger.info(f"Deleted {len(ids_to_delete)} chunks for doc '{doc_id}'")
        else:
            logger.info(f"No chunks found for doc '{doc_id}' to delete.")

        return {"doc_id": doc_id, "deleted": len(ids_to_delete)}

    # ──────────────────────────────────────────────────────────────────────────
    # Read / Search operations
    # ──────────────────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        doc_id: Optional[str] = None
    ) -> list[dict]:
        """
        Semantic similarity search against stored embeddings.

        Args:
            query_embedding: Embedding of the search query
            top_k: Number of results to return
            doc_id: If set, restrict search to a specific document

        Returns:
            List of result dicts with: text, score, metadata
        """
        where_filter = {"doc_id": doc_id} if doc_id else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, max(self._collection.count(), 1)),
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        output = []
        if results and results.get("documents"):
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                # ChromaDB cosine distance: 0 = identical, 2 = opposite
                # Convert to a similarity score [0, 1]
                similarity = round(1 - dist / 2, 4)
                output.append({
                    "text": doc,
                    "score": similarity,
                    "metadata": meta
                })

        logger.info(f"Search returned {len(output)} results (top_k={top_k})")
        return output

    def list_documents(self) -> list[str]:
        """Return a de-duplicated list of stored doc_ids."""
        results = self._collection.get(include=["metadatas"])
        doc_ids = list({m["doc_id"] for m in results.get("metadatas", []) if "doc_id" in m})
        return doc_ids

    def get_document(self, doc_id: str) -> dict:
        """
        Retrieve and reconstruct a full document from its chunks.
        Order chunks by chunk_index to recreate the original flow.
        """
        results = self._collection.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
        docs = results.get("documents", [])
        metas = results.get("metadatas", [])
        
        if not docs:
            return {"doc_id": doc_id, "text": "", "chunks": 0}
            
        # Combine docs and metas to sort by chunk_index
        items = list(zip(docs, metas))
        # Ensure we sort properly or fallback safely if index is missing
        items.sort(key=lambda x: x[1].get("chunk_index", 0))
        
        # To avoid massive overlap duplication, we just join chunks with a separator or
        # try to merge them. For simplicity, join with double newline.
        full_text = "\n\n...[CHUNK BOUNDARY]...\n\n".join(doc for doc, meta in items)
        
        return {
            "doc_id": doc_id,
            "text": full_text,
            "chunks": len(docs)
        }

    def get_analytics(self) -> dict:
        """
        Analyze all documents to compute global statistics, 
        specifically counting PII redacted markers globally.
        """
        import re
        results = self._collection.get(include=["documents"])
        docs = results.get("documents", [])
        
        # Regex to match [TYPE_REDACTED] e.g. [EMAIL_REDACTED]
        pii_pattern = re.compile(r"\[([A-Z_]+)_REDACTED\]")
        
        pii_counts = {}
        total_pii = 0
        
        for doc in docs:
            matches = pii_pattern.findall(doc)
            for m in matches:
                pii_counts[m] = pii_counts.get(m, 0) + 1
                total_pii += 1
                
        return {
            "total_documents": len(self.list_documents()),
            "total_chunks": len(docs),
            "total_pii_redacted": total_pii,
            "pii_breakdown": pii_counts
        }

    def collection_stats(self) -> dict:
        """Return basic stats about the collection."""
        return {
            "collection_name": self.COLLECTION_NAME,
            "total_chunks": self._collection.count(),
            "persist_dir": self.persist_dir
        }
