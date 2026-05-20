from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

from research_assistant.config import settings

_SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class VectorStore:
    def __init__(self) -> None:
        self._collection: chromadb.Collection | None = None

    def _get_collection(self) -> chromadb.Collection:
        if self._collection is not None:
            return self._collection

        ef = OllamaEmbeddingFunction(
            url=f"{settings.ollama_base_url}/api/embeddings",
            model_name=settings.embedding_model,
        )
        client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self._collection = client.get_or_create_collection(
            name="research_docs",
            embedding_function=ef,
        )
        return self._collection

    def search(self, query: str, n_results: int | None = None) -> list[dict[str, Any]]:
        collection = self._get_collection()
        if collection.count() == 0:
            return []

        n = min(n_results or settings.max_retrieval_docs, collection.count())
        results = collection.query(query_texts=[query], n_results=n)

        docs = []
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            distance = results["distances"][0][i] if results["distances"] else 1.0
            docs.append({
                "content": doc,
                "source": meta.get("source", "Unknown"),
                "url": meta.get("url", ""),
                "relevance_score": max(0.0, 1.0 - distance),
            })
        return docs

    def add_documents(self, chunks: list[str], metadatas: list[dict]) -> int:
        collection = self._get_collection()
        base = collection.count()
        ids = [f"doc_{base + i}" for i in range(len(chunks))]
        collection.add(documents=chunks, metadatas=metadatas, ids=ids)
        return len(chunks)

    def count(self) -> int:
        try:
            return self._get_collection().count()
        except Exception:
            return 0

    def index_file(self, path: Path) -> int:
        if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
            return 0

        text = self._read_pdf(path) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8", errors="ignore")
        chunks = self._chunk_text(text)
        if not chunks:
            return 0

        metadatas = [{"source": path.name, "url": "", "file": str(path)} for _ in chunks]
        return self.add_documents(chunks, metadatas)

    def _chunk_text(self, text: str) -> list[str]:
        words = text.split()
        chunks, i = [], 0
        size, overlap = settings.chunk_size, settings.chunk_overlap
        while i < len(words):
            chunks.append(" ".join(words[i : i + size]))
            i += size - overlap
        return chunks

    def _read_pdf(self, path: Path) -> str:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)


vector_store = VectorStore()
