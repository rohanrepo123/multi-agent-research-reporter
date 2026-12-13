"""Composition root. Inject model/search/scraper doubles for offline tests."""

from functools import partial

from langgraph.graph import END, START, StateGraph

from agents.analyst import analyze
from agents.fact_checker import fact_check
from agents.researcher import research
from agents.supervisor import supervise
from agents.writer import write
from state import ResearchState
from tools.scrape import WebScraper


def build_graph(settings, *, model=None, search=None, scraper=None, checkpointer=None):
    from providers import Gateway, selected_model
    from tools.search import make_search

    model = model if model is not None else Gateway(selected_model(settings), settings)
    search = search if search is not None else make_search(settings)
    scraper = (
        scraper
        if scraper is not None
        else WebScraper(
            settings.request_timeout,
            settings.source_char_limit,
            settings.firecrawl_api_key.get_secret_value() if settings.firecrawl_api_key else None,
        )
    )
    graph = StateGraph(ResearchState)
    from activity import Observed
    model = Observed(model, "AI model")
    search = Observed(search, "Searching the web · Tavily / Firecrawl")
    scraper = Observed(scraper, "Reading source page · " + ("Firecrawl" if getattr(settings, "firecrawl_api_key", None) else "Web scraper"))
    graph.add_node("supervisor", partial(supervise, model=model, settings=settings))
    graph.add_node(
        "researcher", partial(research, model=model, search=search, scraper=scraper, settings=settings)
    )
    graph.add_node("analyst", partial(analyze, model=model))
    graph.add_node(
        "fact_checker", partial(fact_check, model=model, search=search, scraper=scraper, settings=settings)
    )
    graph.add_node("writer", partial(write, model=model))
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        lambda state: state["next_agent"],
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "fact_checker": "fact_checker",
            "writer": "writer",
            "finish": END,
        },
    )
    for agent in ("researcher", "analyst", "fact_checker", "writer"):
        graph.add_edge(agent, "supervisor")
    return graph.compile(checkpointer=checkpointer)
