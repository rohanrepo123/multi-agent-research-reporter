"""Observable operation lifecycle; never exposes prompts or model reasoning."""
from contextvars import ContextVar

observer = ContextVar("research_activity", default=None)


class Observed:
    def __init__(self, target, kind):
        self.target, self.kind = target, kind

    def __getattr__(self, name):
        value = getattr(self.target, name)
        if name not in {"ask", "search", "scrape"}:
            return value

        def call(*args, **kwargs):
            callback = observer.get()
            label = self.kind
            if name == "ask":
                label = {
                    "ResearchPlan": "Planning focused searches",
                    "Findings": "Extracting sourced findings",
                    "Analysis": "Organizing claims and evidence gaps",
                    "FactChecks": "Checking claims against evidence",
                    "Report": "Composing the research report",
                    "Route": "Selecting the next research step",
                }.get(args[0].__name__, "Preparing a structured response")
            if callback:
                callback(label, "running")
            try:
                result = value(*args, **kwargs)
            except Exception:
                if callback:
                    callback(label, "failed")
                raise
            if callback:
                callback(label, "complete")
            return result
        return call
