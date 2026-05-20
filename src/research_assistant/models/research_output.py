from datetime import datetime

from pydantic import BaseModel, Field


class Citation(BaseModel):
    source: str
    url: str
    excerpt: str
    relevance_score: float = Field(ge=0.0, le=1.0, default=0.5)


class ResearchNote(BaseModel):
    topic: str
    content: str
    key_points: list[str]
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    citations: list[Citation] = Field(default_factory=list)


class QueryPlan(BaseModel):
    sub_queries: list[str]
    search_keywords: list[str]
    reasoning: str


class ResearchCritique(BaseModel):
    strengths: list[str]
    weaknesses: list[str]
    missing_aspects: list[str]
    confidence_score: float = Field(ge=0.0, le=1.0, default=0.5)
    recommendation: str


class ResearchOutput(BaseModel):
    query: str
    query_plan: QueryPlan
    notes: list[ResearchNote]
    summary: str
    critique: ResearchCritique
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
