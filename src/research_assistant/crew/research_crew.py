import json
import re
from datetime import datetime
from pathlib import Path

from crewai import Crew, LLM, Process

from research_assistant.agents.critic import create_critic
from research_assistant.agents.query_planner import create_query_planner
from research_assistant.agents.retriever import create_retriever
from research_assistant.agents.summarizer import create_summarizer
from research_assistant.config import ensure_dirs, settings
from research_assistant.models.research_output import (
    Citation,
    QueryPlan,
    ResearchCritique,
    ResearchNote,
    ResearchOutput,
)
from research_assistant.tasks.research_tasks import (
    create_critique_task,
    create_query_plan_task,
    create_retrieve_task,
    create_summarize_task,
)
from research_assistant.tools.vector_store_tool import VectorStoreTool
from research_assistant.tools.web_search_tool import WebSearchTool


def _extract_json(text: str) -> dict:
    """Extract the best JSON object from model output.

    Tries five strategies in order, returning the largest valid dict found:
    1. Direct parse (model returned pure JSON).
    2. Markdown ```json ... ``` code block.
    3. Balanced-brace scan — finds every complete {...} in the text and picks
       the largest valid one (handles preamble/postamble reasoning text).
    """
    text = text.strip()

    # 1. Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code block
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", text):
        try:
            parsed = json.loads(m.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # 3. Balanced-brace scan — more reliable than greedy r"\{[\s\S]*\}"
    candidates: list[tuple[int, dict]] = []
    for m in re.finditer(r"\{", text):
        start = m.start()
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : i + 1])
                        if isinstance(parsed, dict):
                            candidates.append((i + 1 - start, parsed))
                    except json.JSONDecodeError:
                        pass
                    break
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    return {}


def _extract_array(text: str) -> list:
    """Extract the first valid JSON array from text."""
    for m in re.finditer(r"\[", text):
        start = m.start()
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : i + 1])
                        if isinstance(parsed, list):
                            return parsed
                    except json.JSONDecodeError:
                        pass
                    break
    return []


def _parse_query_plan(raw: str) -> QueryPlan:
    data = _extract_json(raw)
    sub_queries: list[str] = data.get("sub_queries", [])
    search_keywords: list[str] = data.get("search_keywords", [])
    reasoning: str = data.get("reasoning", "")

    # Double-wrap fix: model embedded the entire JSON as the first element of
    # sub_queries, e.g. {"sub_queries": ["{\"sub_queries\": [...]}"]}
    if sub_queries and isinstance(sub_queries[0], str) and sub_queries[0].strip().startswith("{"):
        first = sub_queries[0]
        nested = _extract_json(first)
        if nested.get("sub_queries"):
            # Complete double-wrap — fully unwrap
            sub_queries = nested["sub_queries"]
            search_keywords = nested.get("search_keywords", search_keywords)
            reasoning = nested.get("reasoning", reasoning)
        else:
            # Truncated embedded JSON — pull question strings out via regex
            extracted = re.findall(r'"([^"]{15,}\?)"', first)
            if not extracted:
                extracted = re.findall(r'"([^"]{20,})"', first)
            if extracted:
                sub_queries = extracted

    return QueryPlan(
        sub_queries=sub_queries or [raw[:200]],
        search_keywords=search_keywords,
        reasoning=reasoning,
    )


def _build_note(n: dict) -> ResearchNote | None:
    if not isinstance(n, dict):
        return None
    citations = [
        Citation(
            source=c.get("source", "Unknown"),
            url=c.get("url", ""),
            excerpt=c.get("excerpt", ""),
            relevance_score=min(1.0, max(0.0, float(c.get("relevance_score", 0.5)))),
        )
        for c in n.get("citations", [])
        if isinstance(c, dict)
    ]
    return ResearchNote(
        topic=n.get("topic", ""),
        content=n.get("content", ""),
        key_points=n.get("key_points", []),
        confidence=min(1.0, max(0.0, float(n.get("confidence", 0.5)))),
        citations=citations,
    )


def _parse_summarize(raw: str) -> tuple[list[ResearchNote], str]:
    data = _extract_json(raw)
    notes_raw: list = data.get("notes", [])
    summary: str = data.get("summary", "")

    # Fallback A: model output a bare JSON array instead of {"notes": [...]}
    if not notes_raw:
        arr = _extract_array(raw)
        if arr and all(isinstance(x, dict) for x in arr):
            notes_raw = arr

    # Fallback B: model output a single note as the root dict (missing "notes" wrapper)
    if not notes_raw and data.get("topic") and data.get("content"):
        notes_raw = [data]

    notes = [n for n in (_build_note(x) for x in notes_raw) if n is not None]
    return notes, summary


def _parse_critique(raw: str) -> ResearchCritique:
    data = _extract_json(raw)
    return ResearchCritique(
        strengths=data.get("strengths", []),
        weaknesses=data.get("weaknesses", []),
        missing_aspects=data.get("missing_aspects", []),
        confidence_score=min(1.0, max(0.0, float(data.get("confidence_score", 0.5)))),
        recommendation=data.get("recommendation", ""),
    )


def _safe_filename(query: str) -> str:
    safe = re.sub(r"[^\w\s-]", "", query)[:50].strip().replace(" ", "_")
    return safe or "research"


class ResearchCrew:
    def __init__(
        self,
        model: str | None = None,
        web_search_enabled: bool | None = None,
    ) -> None:
        self.model = model or settings.ollama_model
        self.web_search_enabled = (
            web_search_enabled
            if web_search_enabled is not None
            else settings.web_search_enabled
        )
        self.llm = LLM(
            model=f"ollama/{self.model}",
            base_url=settings.ollama_base_url,
        )

    def _retriever_tools(self) -> list:
        tools = [VectorStoreTool()]
        if self.web_search_enabled:
            tools.append(WebSearchTool())
        return tools

    def run(
        self,
        query: str,
        step_callback=None,
        task_callback=None,
    ) -> ResearchOutput:
        ensure_dirs()

        planner = create_query_planner(self.llm)
        retriever = create_retriever(self.llm, self._retriever_tools())
        summarizer = create_summarizer(self.llm)
        critic = create_critic(self.llm)

        plan_task = create_query_plan_task(planner, query)
        retrieve_task = create_retrieve_task(retriever, plan_task)
        summarize_task = create_summarize_task(summarizer, plan_task, retrieve_task)
        critique_task = create_critique_task(critic, plan_task, retrieve_task, summarize_task, query)

        crew = Crew(
            agents=[planner, retriever, summarizer, critic],
            tasks=[plan_task, retrieve_task, summarize_task, critique_task],
            process=Process.sequential,
            verbose=True,
            step_callback=step_callback,
            task_callback=task_callback,
        )

        result = crew.kickoff()

        tasks_out = result.tasks_output
        query_plan = _parse_query_plan(tasks_out[0].raw)
        notes, summary = _parse_summarize(tasks_out[2].raw)
        critique = _parse_critique(tasks_out[3].raw)

        output = ResearchOutput(
            query=query,
            query_plan=query_plan,
            notes=notes,
            summary=summary,
            critique=critique,
        )

        self.save_output(output, query)
        return output

    def save_output(self, output: ResearchOutput, query: str) -> Path:
        ensure_dirs()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{_safe_filename(query)}_{timestamp}.json"
        path = Path(settings.output_dir) / filename
        path.write_text(output.model_dump_json(indent=2), encoding="utf-8")
        return path
