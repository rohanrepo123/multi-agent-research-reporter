"""Plan bounded searches, retrieve evidence, and extract sourced findings."""

from langchain_core.messages import AIMessage

from agents.common import acquire, evidence_payload, validate_source_ids
from models import Findings, ResearchPlan


def research(state, model, search, scraper, settings):
    plan = model.ask(
        ResearchPlan,
        "Plan 1-3 focused web queries. Prefer primary sources; address gaps and disputed claims.",
        {
            "topic": state["topic"],
            "gaps": state["analysis"].gaps if state["analysis"] else [],
            "checks": [c.model_dump() for c in state["fact_check_results"]],
        },
    )
    # Reserve some capacity for independent verification on the first pass.
    limit = max(1, settings.max_sources // 2) if not state["sources"] else settings.max_sources
    sources, warnings = acquire(plan.queries, state["sources"], search, scraper, settings, limit)
    if not sources:
        raise RuntimeError(
            "No usable sources were retrieved. Try a narrower topic or another search provider."
        )
    try:
        findings = model.ask(
            Findings,
            "Extract relevant factual findings from retrieved content. Each finding must reference existing source IDs.",
            {"topic": state["topic"], "sources": evidence_payload(sources)},
        )
    except Exception as exc:
        # Commit acquired evidence to graph state even when extraction is invalid.
        return {
            "sources": sources,
            "research_rounds": state["research_rounds"] + 1,
            "research_findings": [],
            "analysis": None,
            "fact_check_results": [],
            "final_report": "",
            "warnings": state["warnings"]
            + warnings
            + [f"Findings extraction failed ({type(exc).__name__}); collected sources were preserved."],
            "messages": [
                AIMessage(content="Sources collected; findings extraction failed.", name="researcher")
            ],
        }
    validate_source_ids(findings.findings, sources)
    return {
        "sources": sources,
        "research_findings": findings.findings,
        "research_rounds": state["research_rounds"] + 1,
        "analysis": None,
        "fact_check_results": [],
        "final_report": "",
        "warnings": state["warnings"] + warnings,
        "messages": [
            AIMessage(
                content=f"Retrieved {len(sources)} sources; extracted {len(findings.findings)} findings.",
                name="researcher",
            )
        ],
    }
