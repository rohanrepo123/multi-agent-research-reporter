"""Graph state: bounded evidence, derived artifacts, and an append-only trace."""
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from models import Analysis, Check, Finding, Source


class ResearchState(TypedDict):
    topic: str
    messages: Annotated[list[AnyMessage], add_messages]
    research_findings: list[Finding]
    sources: dict[str, Source]
    analysis: Analysis | None
    fact_check_results: list[Check]
    final_report: str
    research_rounds: int
    next_agent: str
    warnings: list[str]


def initial_state(topic: str) -> ResearchState:
    topic = topic.strip()
    if not topic or len(topic) > 2000:
        raise ValueError("Topic must contain between 1 and 2,000 characters.")
    return ResearchState(
        topic=topic, messages=[], research_findings=[], sources={}, analysis=None,
        fact_check_results=[], final_report="", research_rounds=0,
        next_agent="researcher", warnings=[],
    )
