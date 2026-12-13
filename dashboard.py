"""Local dashboard API. Research runs are separate from CLI-only evaluation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from openrouter_client import configured_keys, load_environment
from providers import MODELS, Gateway, provider, credential

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "reports" / "runs"
OUTPUT = ROOT / "evaluation" / "results" / "provider_benchmark.json"
app = FastAPI(title="Research Atlas", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"] + [h for h in os.getenv("ALLOWED_HOSTS", "").split(",") if h])
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")
executor = ThreadPoolExecutor(max_workers=1)
active_lock = threading.Lock()
active_id = None


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    from reporting import _atomic_write

    _atomic_write(
        path, lambda temp: temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8"), True
    )


def research_configuration():
    load_environment()
    configured = {m: bool(credential(m)) for m in MODELS}
    search = {
        name: bool(os.getenv(name.upper() + "_API_KEY", "").strip()) for name in ("tavily", "firecrawl")
    }
    preferred = os.getenv(os.getenv("LLM_PROVIDER", "openai").upper() + "_MODEL", "gpt-4o-mini")
    default = preferred if configured.get(preferred) else next((m for m in MODELS if configured[m]), None)
    return {
        "models": list(MODELS),
        "configured_providers": configured,
        "search_providers": search,
        "default_model": default,
        "ready": bool(default and any(search.values())),
        "active_run": active_id,
    }


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if (origin and origin != str(request.base_url).rstrip("/")) or request.headers.get(
            "sec-fetch-site"
        ) == "cross-site":
            return Response("Cross-origin writes disabled", status_code=403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def config():
    return {**research_configuration(), "key_count": len(configured_keys()), "provider_status": "not_probed"}


@app.get("/api/benchmark")
def benchmark():
    if os.getenv("DISABLE_BENCHMARKS") == "1":
        raise HTTPException(404, "Not found")
    if not OUTPUT.exists():
        experiments = []
        for path in sorted((OUTPUT.parent / "experiments").glob("stage*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                experiments.append(
                    {"file": path.name, "status": data.get("status"), "summary": data.get("summary", [])}
                )
            except (OSError, ValueError):
                continue
        if experiments:
            return {
                "status": "saved_experiments",
                "experiments": experiments,
                "rows": [],
                "summary": [],
                "caveats": ["Separate historical experiments; not a newly combined benchmark."],
            }
        return {
            "status": "not_run",
            "rows": [],
            "summary": [],
            "blockers": [],
            "case_count": 0,
            "caveats": ["No saved benchmark found. Run the evaluation CLI to create one."],
        }
    return json.loads(OUTPUT.read_text(encoding="utf-8"))


def run_path(run_id):
    try:
        valid = str(uuid.UUID(run_id))
    except ValueError:
        raise HTTPException(404, "Run not found") from None
    path = RUNS / (valid + ".json")
    if not path.exists():
        raise HTTPException(404, "Run not found")
    return path


def read_run(run_id):
    run = json.loads(run_path(run_id).read_text(encoding="utf-8"))
    if run["status"] in ("queued", "running") and run_id != active_id:
        run.update(status="interrupted", error="The server restarted before this run finished.")
    return run


@app.get("/api/runs")
def runs():
    result = []
    for path in sorted(RUNS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            row = read_run(path.stem)
            result.append(
                {k: row.get(k) for k in ("id", "topic", "status", "model", "created_at", "source_count")}
            )
        except (ValueError, OSError):
            continue
    return result


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return read_run(run_id)


class RunRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=2000)
    model: str = MODELS[0]
    search_provider: str = "hybrid"
    max_sources: int = Field(default=8, ge=2, le=12)


def perform_research(run_id, request):
    global active_id
    path = RUNS / (run_id + ".json")
    row = json.loads(path.read_text(encoding="utf-8"))
    gateway = None
    search = None
    from activity import observer

    def activity(label, status):
        row.setdefault("activity", []).append({"label": label, "status": status, "at": timestamp()})
        row["activity"] = row["activity"][-100:]
        atomic_json(path, row)

    activity_token = observer.set(activity)
    try:
        from config import Settings
        from graph import build_graph
        from state import initial_state

        load_environment()
        settings = Settings(
            llm_provider=provider(request.model),
            **{provider(request.model) + "_model": request.model},
            max_sources=request.max_sources,
            search_provider=request.search_provider,
        )
        from tools.search import make_search

        search = make_search(settings)
        gateway = Gateway(request.model, settings)
        graph = build_graph(settings, model=gateway, search=search)
        row.update(status="running")
        atomic_json(path, row)
        state = initial_state(request.topic)
        for update in graph.stream(state, config={"recursion_limit": 40}, stream_mode="updates"):
            for stage, values in update.items():
                state.update(values)
                row["events"].append({"stage": stage, "at": timestamp()})
                row["source_count"] = len(state.get("sources", {}))
                row["sources"] = [s.model_dump() for s in state.get("sources", {}).values()]
                row["warnings"] = state.get("warnings", [])
                row["checks"] = [check.model_dump() for check in state.get("fact_check_results", [])]
                if state.get("final_report"):
                    row["report"] = state["final_report"]
                atomic_json(path, row)
        if not row.get("report"):
            raise RuntimeError("no_report_generated")
        row.update(status="complete", completed_at=timestamp())
    except Exception as exc:
        from openrouter_client import ProviderFailure

        code = (
            exc.code
            if isinstance(exc, ProviderFailure)
            else str(exc)
            if isinstance(exc, ValueError) and str(exc).startswith("structured_output_validation_failed:")
            else type(exc).__name__
        )
        message = "Research could not finish. Check the connection or try another available model. Collected sources are saved."
        if "structured_output" in code or code == "ValidationError":
            message = "The research model could not produce a usable response. Try again or choose a different model in Research options."
        elif code in ("AuthenticationError", "PermissionDeniedError"):
            message = (
                "The AI service rejected its credentials. Ask the workspace owner to check the provider key."
            )
        elif code == "RateLimitError":
            message = "The AI service is busy or has reached its usage limit. Wait a little or choose another configured model."
        elif code == "RuntimeError" and not row.get("sources"):
            message = "No readable sources were collected. Try a more specific question, or ask the workspace owner to check web-search access."
        row.update(status="failed", error=code, error_help=message)
    finally:
        observer.reset(activity_token)
        if gateway:
            row["model_measurements"] = gateway.measurements
        if search:
            row["search_measurements"] = search.events
        atomic_json(path, row)
        with active_lock:
            active_id = None


@app.post("/api/runs", status_code=202)
def start_run(request: RunRequest):
    global active_id
    if request.model not in MODELS:
        raise HTTPException(422, "Select one of the configured models.")
    if not request.topic.strip():
        raise HTTPException(422, "Enter a research topic.")
    if request.search_provider not in ("tavily", "firecrawl", "hybrid"):
        raise HTTPException(422, "Unknown search provider")
    readiness = research_configuration()
    if not readiness["configured_providers"].get(request.model):
        raise HTTPException(409, "Add the selected provider key to the server .env file.")
    available_search = readiness["search_providers"]
    if not (
        any(available_search.values())
        if request.search_provider == "hybrid"
        else available_search[request.search_provider]
    ):
        raise HTTPException(
            409, "Web search is not configured. Ask the workspace owner to add a Tavily or Firecrawl key."
        )
    with active_lock:
        if active_id:
            raise HTTPException(409, "A research run is already active.")
        active_id = str(uuid.uuid4())
        run_id = active_id
        row = {
            "id": run_id,
            "topic": request.topic.strip(),
            "model": request.model,
            "status": "queued",
            "created_at": timestamp(),
            "events": [],
            "sources": [],
            "source_count": 0,
            "report": "",
            "warnings": [],
        }
        row["options"] = request.model_dump(exclude={"topic"})
        try:
            atomic_json(RUNS / (run_id + ".json"), row)
            executor.submit(perform_research, run_id, request)
        except Exception:
            active_id = None
            raise
    return row


@app.get("/api/runs/{run_id}/download")
def download(run_id: str, format: str = "md"):
    row = read_run(run_id)
    if row["status"] != "complete" or not row.get("report"):
        raise HTTPException(409, "This run has no completed report.")
    if format == "md":
        return Response(
            row["report"],
            media_type="text/markdown",
            headers={"Content-Disposition": 'attachment; filename="research-report.md"'},
        )
    if format == "pdf":
        from reporting import save_pdf

        path = RUNS / (run_id + ".pdf")
        save_pdf(row["report"], path, overwrite=True)
        return FileResponse(path, filename="research-report.pdf", media_type="application/pdf")
    raise HTTPException(422, "Use md or pdf.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("DASHBOARD_PORT", "8765")))
