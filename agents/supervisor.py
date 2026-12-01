"""Dynamic LLM routing constrained by prerequisites and finite research budgets."""
import logging

from langchain_core.messages import AIMessage

from models import Route

logger = logging.getLogger(__name__)


def allowed_routes(state, settings):
    if state["final_report"]:
        return ["finish"]
    can_research = state["research_rounds"] < settings.max_research_rounds
    if not state["research_findings"]:
        if not can_research:
            raise RuntimeError("Research budget exhausted without findings.")
        return ["researcher"]
    if state["analysis"] is None:
        return ["analyst"] + (["researcher"] if can_research else [])
    if not state["fact_check_results"]:
        return ["fact_checker"] + (["researcher"] if can_research else [])
    return ["writer"] + (["researcher"] if can_research else [])


def supervise(state, model, settings):
    allowed = allowed_routes(state, settings)
    if len(allowed) == 1:
        decision = Route(next_agent=allowed[0], reason="Prerequisite or budget guard.")
    else:
        decision = model.ask(Route,
            "Choose the most useful next agent from allowed_routes. Research again only if "
            "material gaps or disputed claims justify the cost. Otherwise advance the workflow. "
            "A report may disclose unresolved uncertainty. Never exceed the allowed routes.",
            {"topic": state["topic"], "allowed_routes": allowed,
             "research_rounds": state["research_rounds"],
             "analysis": state["analysis"].model_dump() if state["analysis"] else None,
             "checks": [c.model_dump() for c in state["fact_check_results"]]})
        if decision.next_agent not in allowed:
            decision = Route(next_agent=allowed[0], reason="Invalid route overridden by prerequisite guard.")
    logger.info("Supervisor -> %s", decision.next_agent)
    return {"next_agent": decision.next_agent,
            "messages": [AIMessage(content=decision.reason, name="supervisor")]}
