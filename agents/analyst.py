"""Turn findings into individually verifiable claims and explicit gaps."""
from langchain_core.messages import AIMessage

from agents.common import validate_source_ids
from models import Analysis


def analyze(state, model):
    result = model.ask(Analysis,
        "Analyze the findings. Produce up to 8 atomic claims with unique IDs C1, C2, etc., "
        "existing source IDs, a concise summary, and evidence gaps. Avoid unsupported inference.",
        {"topic": state["topic"], "findings": [f.model_dump() for f in state["research_findings"]]})
    validate_source_ids(result.claims, state["sources"])
    ids = [c.id for c in result.claims]
    if len(ids) != len(set(ids)):
        raise ValueError("Analyst produced duplicate claim IDs.")
    return {"analysis": result, "fact_check_results": [], "final_report": "",
            "messages": [AIMessage(content=f"Structured {len(result.claims)} claims.", name="analyst")]}
