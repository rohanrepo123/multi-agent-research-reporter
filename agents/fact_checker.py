"""Seek corroborating/counter-evidence and assess every claim."""
from urllib.parse import urlsplit

from langchain_core.messages import AIMessage

from agents.common import acquire, evidence_payload, validate_source_ids
from models import FactChecks
from agents.prompts import PROMPTS


def fact_check(state, model, search, scraper, settings):
    claims = state["analysis"].claims
    queries = [f"{claim.text} evidence verification" for claim in claims]
    sources, warnings = acquire(queries, state["sources"], search, scraper, settings)
    prompt = PROMPTS[getattr(settings, "fact_check_prompt", "baseline")]
    result = model.ask(FactChecks, prompt,
        {"claims": [c.model_dump() for c in claims], "sources": evidence_payload(sources)})
    validate_source_ids(result.checks, sources)
    expected = {c.id for c in claims}
    actual = [c.claim_id for c in result.checks]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Fact checker must return exactly one check per analyzed claim.")
    for check in result.checks:
        if check.verdict != "insufficient" and not check.source_ids:
            raise ValueError("A supported or contradicted verdict requires evidence.")
        domains = {urlsplit(sources[s].url).hostname for s in check.source_ids}
        # Conservative ceiling, not a statistical calibration or independence guarantee.
        ceiling = 0.49 if check.verdict == "insufficient" else (0.75 if len(domains) < 2 else 0.95)
        check.confidence = min(check.confidence, ceiling)
    return {"sources": sources, "fact_check_results": result.checks,
            "warnings": state["warnings"] + warnings,
            "messages": [AIMessage(content=f"Checked {len(result.checks)} claims.", name="fact_checker")]}
