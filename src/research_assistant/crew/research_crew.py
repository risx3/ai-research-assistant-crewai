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
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Markdown code block
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    # Outermost JSON object
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


def _parse_query_plan(raw: str) -> QueryPlan:
    data = _extract_json(raw)
    return QueryPlan(
        sub_queries=data.get("sub_queries", [raw[:100]]),
        search_keywords=data.get("search_keywords", []),
        reasoning=data.get("reasoning", ""),
    )


def _parse_summarize(raw: str) -> tuple[list[ResearchNote], str]:
    data = _extract_json(raw)
    notes: list[ResearchNote] = []
    for n in data.get("notes", []):
        citations = [
            Citation(
                source=c.get("source", "Unknown"),
                url=c.get("url", ""),
                excerpt=c.get("excerpt", ""),
                relevance_score=float(c.get("relevance_score", 0.5)),
            )
            for c in n.get("citations", [])
        ]
        notes.append(
            ResearchNote(
                topic=n.get("topic", ""),
                content=n.get("content", ""),
                key_points=n.get("key_points", []),
                confidence=float(n.get("confidence", 0.5)),
                citations=citations,
            )
        )
    return notes, data.get("summary", "")


def _parse_critique(raw: str) -> ResearchCritique:
    data = _extract_json(raw)
    return ResearchCritique(
        strengths=data.get("strengths", []),
        weaknesses=data.get("weaknesses", []),
        missing_aspects=data.get("missing_aspects", []),
        confidence_score=float(data.get("confidence_score", 0.5)),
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
