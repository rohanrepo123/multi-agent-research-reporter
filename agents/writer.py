"""Generate structured prose; citations and audit appendix are rendered in code."""
from langchain_core.messages import AIMessage

from models import Report
from reporting import render_report


def write(state, model):
    report = model.ask(Report,
        "Write a polished research report with an Executive summary section and thematic sections. "
        "Each factual paragraph must list the claim IDs it discusses. Base prose only on "
        "the supplied claims and their checks. Explicitly qualify contradicted/insufficient claims. "
        "Do not introduce new factual assertions. Supply plain prose, no URLs, citation markers, "
        "HTML, or Markdown links inside text fields; citations will be added by the renderer. "
        "Return a JSON Report object, not plain text or Markdown. Each section has heading and paragraphs; "
        "each paragraph is an object with text and claim_ids. Include limitations as a list of strings.",
        {"topic": state["topic"], "analysis": state["analysis"].model_dump(),
         "checks": [c.model_dump() for c in state["fact_check_results"]]})
    markdown = render_report(report, state)
    return {"final_report": markdown,
            "messages": [AIMessage(content="Rendered report with validated citation references.", name="writer")]}
