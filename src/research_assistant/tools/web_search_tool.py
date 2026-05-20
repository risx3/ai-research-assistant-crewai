from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from research_assistant.config import settings


class _WebSearchInput(BaseModel):
    query: str = Field(description="Search query for DuckDuckGo web search")


class WebSearchTool(BaseTool):
    name: str = "web_search"
    description: str = (
        "Search the web using DuckDuckGo for current, up-to-date information. "
        "Use this when local documents don't have sufficient information or when "
        "you need recent data. Returns titles, URLs, and snippets."
    )
    args_schema: type[BaseModel] = _WebSearchInput

    def _run(self, query: str) -> str:
        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=settings.web_search_max_results))

            if not results:
                return f"No web results found for '{query}'."

            lines = [f"Found {len(results)} web result(s) for '{query}':\n"]
            for i, r in enumerate(results, 1):
                lines.append(
                    f"[{i}] Title: {r.get('title', 'N/A')}\n"
                    f"    URL: {r.get('href', 'N/A')}\n"
                    f"    Snippet: {r.get('body', 'N/A')[:500]}\n"
                )
            return "\n".join(lines)
        except Exception as e:
            return f"Web search failed: {e}"
