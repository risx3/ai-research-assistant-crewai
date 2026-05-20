from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from research_assistant.config import settings
from research_assistant.utils.vector_store import vector_store


class _VectorSearchInput(BaseModel):
    query: str = Field(description="Search query to find relevant documents in the local knowledge base")


class VectorStoreTool(BaseTool):
    name: str = "search_vector_store"
    description: str = (
        "Search the local ChromaDB vector store for relevant documents. "
        "Use this to find information from previously indexed local files. "
        "Returns matched document excerpts with source names and relevance scores."
    )
    args_schema: type[BaseModel] = _VectorSearchInput

    def _run(self, query: str) -> str:
        results = vector_store.search(query, n_results=settings.max_retrieval_docs)
        if not results:
            return "No relevant documents found in the local vector store."

        lines = [f"Found {len(results)} relevant document(s) for query '{query}':\n"]
        for i, r in enumerate(results, 1):
            lines.append(
                f"[{i}] Source: {r['source']}\n"
                f"    URL: {r['url'] or 'N/A'}\n"
                f"    Relevance: {r['relevance_score']:.2f}\n"
                f"    Content: {r['content'][:600]}\n"
            )
        return "\n".join(lines)
