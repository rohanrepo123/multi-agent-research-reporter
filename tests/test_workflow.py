"""Network-free graph integration tests using deterministic provider doubles."""
from types import SimpleNamespace

import pytest

from agents.supervisor import allowed_routes
from graph import build_graph
from models import Analysis, FactChecks, Findings, Report, ResearchPlan, Route, SearchHit
from state import initial_state


class FakeModel:
    def __init__(self, revisit=False, invalid_route=False, unknown_source=False, missing_check=False):
        self.revisit = revisit
        self.invalid_route = invalid_route
        self.unknown_source = unknown_source
        self.missing_check = missing_check
        self.calls = []

    def ask(self, schema, instruction, payload):
        self.calls.append(schema)
        if schema is ResearchPlan:
            return ResearchPlan(queries=["test research"])
        if schema is Findings:
            sid = "invented" if self.unknown_source else payload["sources"][0]["id"]
            return Findings(findings=[{"claim": "The system uses explicit graph state.", "source_ids": [sid]}])
        if schema is Analysis:
            return Analysis(summary="Graph design", claims=[{
                "id": "C1", "text": payload["findings"][0]["claim"],
                "source_ids": payload["findings"][0]["source_ids"],
            }], gaps=[])
        if schema is FactChecks:
            return FactChecks(checks=[{
                "claim_id": "C9" if self.missing_check else "C1", "verdict": "supported", "confidence": 0.99,
                "rationale": "Retrieved documentation describes explicit graph state.",
                "source_ids": [payload["sources"][0]["id"]],
            }])
        if schema is Route:
            route = "finish" if self.invalid_route else payload["allowed_routes"][0]
            if self.revisit and payload["checks"]:
                route = "researcher"
            return Route(next_agent=route, reason="Test decision")
        if schema is Report:
            return Report(title="Graph research", sections=[{
                "heading": "Executive summary", "paragraphs": [{
                    "text": "The system uses explicit graph state.", "claim_ids": ["C1"],
                }],
            }], limitations=["Small evidence sample."])
        raise AssertionError(schema)


class FakeSearch:
    def search(self, query, limit):
        return [SearchHit(url="https://example.org/guide", title="Example documentation", snippet="Discovery only")]


class FakeScraper:
    def scrape(self, url):
        return "The system uses explicit graph state. " * 8


@pytest.fixture
def settings():
    return SimpleNamespace(max_sources=4, search_results=2, max_research_rounds=2)


@pytest.fixture(autouse=True)
def no_dns(monkeypatch):
    monkeypatch.setattr("agents.common.public_url", lambda url: url)


def run(settings, model=None, search=None, scraper=None):
    return build_graph(settings, model=model or FakeModel(), search=search or FakeSearch(),
                       scraper=scraper or FakeScraper()).invoke(initial_state("Graph systems"))


def test_complete_graph_has_verified_citations(settings):
    result = run(settings)
    sid = next(iter(result["sources"]))
    assert f"[{sid}]" in result["final_report"]
    assert f"[{sid}]: <https://example.org/guide>" in result["final_report"]
    assert result["next_agent"] == "finish"
    assert result["fact_check_results"][0].confidence == 0.75
    assert {m.name for m in result["messages"]} == {
        "supervisor", "researcher", "analyst", "fact_checker", "writer",
    }


def test_research_loop_invalidates_and_recomputes_analysis(settings):
    model = FakeModel(revisit=True)
    result = run(settings, model)
    assert result["research_rounds"] == 2
    assert model.calls.count(Analysis) == 2
    assert model.calls.count(FactChecks) == 2
    assert model.calls.count(Report) == 1


def test_illegal_supervisor_finish_cannot_skip_checks(settings):
    result = run(settings, FakeModel(invalid_route=True))
    assert result["final_report"] and result["fact_check_results"]


@pytest.mark.parametrize("kwargs, message", [
    ({"unknown_source": True}, "unknown source"),
    ({"missing_check": True}, "exactly one check"),
])
def test_reject_invalid_model_references(settings, kwargs, message):
    with pytest.raises(ValueError, match=message):
        run(settings, FakeModel(**kwargs))


def test_search_failure_is_actionable(settings):
    class BrokenSearch:
        def search(self, query, limit):
            raise TimeoutError("unavailable")

    with pytest.raises(RuntimeError, match="No usable sources"):
        run(settings, search=BrokenSearch())


def test_failed_scrapes_do_not_promote_snippets_to_evidence(settings):
    class BrokenScraper:
        def scrape(self, url):
            raise ValueError("blocked")

    with pytest.raises(RuntimeError, match="No usable sources"):
        run(settings, scraper=BrokenScraper())


def test_initial_route_and_budget(settings):
    state = initial_state("test")
    assert allowed_routes(state, settings) == ["researcher"]
    state["research_rounds"] = settings.max_research_rounds
    with pytest.raises(RuntimeError, match="budget"):
        allowed_routes(state, settings)


@pytest.mark.parametrize("topic", ["", "  ", "x" * 2001])
def test_invalid_topic(topic):
    with pytest.raises(ValueError):
        initial_state(topic)
