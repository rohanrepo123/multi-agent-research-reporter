"""Validated contracts shared by agents, tools, and exporters."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(Schema):
    id: str
    url: str
    title: str
    content: str
    retrieved_at: str
    domain: str | None = None
    publisher: str | None = None
    author: str | None = None
    published_at: str | None = None


class SearchHit(Schema):
    url: str
    title: str
    snippet: str


class ResearchPlan(Schema):
    queries: list[str] = Field(min_length=1, max_length=3)


class Finding(Schema):
    claim: str
    source_ids: list[str] = Field(min_length=1)


class Findings(Schema):
    findings: list[Finding] = Field(min_length=1, max_length=12)


class Claim(Schema):
    id: str
    text: str
    source_ids: list[str] = Field(min_length=1)


class Analysis(Schema):
    summary: str
    claims: list[Claim] = Field(min_length=1, max_length=8)
    gaps: list[str]


class Check(Schema):
    claim_id: str
    verdict: Literal["supported", "contradicted", "insufficient"]
    confidence: float = Field(ge=0, le=1)
    rationale: str
    source_ids: list[str]


class FactChecks(Schema):
    checks: list[Check] = Field(min_length=1, max_length=8)


class Paragraph(Schema):
    text: str
    claim_ids: list[str] = Field(min_length=1)


class Section(Schema):
    heading: str
    paragraphs: list[Paragraph] = Field(min_length=1, max_length=8)


class Report(Schema):
    title: str
    sections: list[Section] = Field(min_length=1, max_length=8)
    limitations: list[str]


class Route(Schema):
    next_agent: Literal["researcher", "analyst", "fact_checker", "writer", "finish"]
    reason: str
