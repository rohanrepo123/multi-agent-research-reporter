import json

from langchain_core.messages import AIMessageChunk
from pydantic import BaseModel, Field

from providers import Gateway


class Output(BaseModel):
    answer: str = Field(min_length=1)


def test_invalid_structured_response_is_retried_with_sanitized_schema_feedback():
    class FakeClient:
        def __init__(self):
            self.calls=[]
        def stream(self, messages, **kwargs):
            self.calls.append(messages)
            text='not json' if len(self.calls) == 1 else '{"answer":"recovered"}'
            yield AIMessageChunk(content=text)

    gateway=object.__new__(Gateway)
    gateway.model="test-model"
    gateway.client=FakeClient()
    gateway.measurements=[]
    gateway.last={}

    result=gateway.ask(Output,"Answer the question.",{"question":"test"})

    assert result.answer == "recovered"
    assert len(gateway.client.calls) == 2
    feedback=json.dumps(gateway.client.calls[1])
    assert "not json" not in feedback


def test_researcher_returns_collected_sources_when_findings_validation_fails(monkeypatch):
    from types import SimpleNamespace
    from agents.researcher import research
    from models import ResearchPlan, SearchHit
    from state import initial_state
    monkeypatch.setattr("agents.common.public_url", lambda url: url)

    class Model:
        def ask(self, schema, instruction, payload):
            if schema is ResearchPlan:
                return ResearchPlan(queries=["test source"])
            raise ValueError("structured_output_validation_failed:ValidationError")

    class Search:
        def search(self, query, limit):
            return [SearchHit(url="https://example.com/page", title="Example", snippet="result")]

    class Scraper:
        def scrape(self, url):
            return "evidence body"

    settings=SimpleNamespace(max_sources=4, search_results=1)
    update=research(initial_state("test research"), Model(), Search(), Scraper(), settings)

    assert len(update["sources"]) == 1
    assert update["research_rounds"] == 1
    assert "sources were preserved" in update["warnings"][-1]
