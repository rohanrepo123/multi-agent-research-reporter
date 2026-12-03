"""Local dashboard API. Research runs are separate from CLI-only evaluation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import uuid
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from evaluation.benchmark import atomic_json
from evaluation.provider_benchmark import OUTPUT
from evaluation.dense_retrieval import ARCHITECTURES
from openrouter_client import configured_keys, load_environment
from providers import MODELS, Gateway, provider, credential

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "reports" / "runs"
app = FastAPI(title="Research Atlas", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")
executor = ThreadPoolExecutor(max_workers=1)
active_lock = threading.Lock()
active_id = None
active_cancel_event = None
CHECKPOINT_DB = RUNS / "checkpoints.sqlite"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if (origin and origin != str(request.base_url).rstrip("/")) or request.headers.get("sec-fetch-site") == "cross-site":
            return Response("Cross-origin writes disabled", status_code=403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/config")
def config():
    return {"models": list(MODELS), "key_count": len(configured_keys()),
            "architectures": ARCHITECTURES, "evaluation": "CLI only",
            "configured_providers": {m: bool(credential(m)) for m in MODELS}, "provider_status": "not_probed", "active_run": active_id}


@app.get("/api/benchmark")
def benchmark():
    if not OUTPUT.exists():
        return {"status": "not_run", "rows": [], "summary": [], "blockers": [], "case_count": 0,
                "caveats": ["No saved benchmark found. Run the evaluation CLI to create one."]}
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
    if run["status"] in ("queued", "running", "cancelling") and run_id != active_id:
        run.update(status="interrupted", error="The server restarted before this run finished.")
    return run


@app.get("/api/runs")
def runs():
    result = []
    for path in sorted(RUNS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            row = read_run(path.stem)
            result.append({k: row.get(k) for k in ("id", "topic", "status", "model", "created_at",
                                                    "source_count", "elapsed_seconds")})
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
    research_depth: Literal["quick", "standard", "deep"] = "standard"
    output_format: Literal["markdown", "pdf", "both"] = "both"


def perform_research(run_id, request, *, resume=False):
    global active_id, active_cancel_event
    path = RUNS / (run_id + ".json")
    row = json.loads(path.read_text(encoding="utf-8"))
    client = None
    gateway = None
    search = None
    try:
        from config import Settings
        from graph import build_graph
        from state import initial_state
        from tools.scrape import WebScraper
        load_environment()
        os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
        from langgraph.checkpoint.sqlite import SqliteSaver
        settings = Settings(llm_provider=provider(request.model),
                            **{provider(request.model) + "_model": request.model},
                            max_sources=request.max_sources, search_provider=request.search_provider,
                            max_research_rounds={"quick": 1, "standard": 2, "deep": 4}[request.research_depth])
        from tools.search import make_search
        search = make_search(settings)
        scraper = WebScraper(settings.request_timeout, settings.source_char_limit,
                             settings.firecrawl_api_key.get_secret_value() if settings.firecrawl_api_key else None,
                             settings.scrape_cache_ttl_seconds)
        gateway = Gateway(request.model, settings)
        checkpoint_context = SqliteSaver.from_conn_string(str(CHECKPOINT_DB))
        checkpointer = checkpoint_context.__enter__()
        graph = build_graph(settings, model=gateway, search=search, scraper=scraper,
                            checkpointer=checkpointer)
        row.update(status="running", started_at=timestamp())
        if resume:
            row["resumed_at"] = timestamp()
        atomic_json(path, row)
        thread_config = {"configurable": {"thread_id": run_id}}
        if resume:
            snapshot = graph.get_state(thread_config)
            state = dict(snapshot.values)
            row["source_count"] = len(state.get("sources", {}))
            row["sources"] = [source.model_dump() for source in state.get("sources", {}).values()]
            row["warnings"] = state.get("warnings", [])
            row["report"] = state.get("final_report", "")
            stream_input = None
        else:
            state = initial_state(request.topic)
            stream_input = state
        import time
        started = time.perf_counter()
        stream_config = {**thread_config, "recursion_limit": 40}
        for update in graph.stream(stream_input, config=stream_config, stream_mode="updates"):
            for stage, values in update.items():
                state.update(values)
                elapsed = time.perf_counter() - started
                row["events"].append({"stage": stage, "at": timestamp(), "elapsed_seconds": round(elapsed, 3)})
                row["current_stage"] = stage
                row["elapsed_seconds"] = round(elapsed, 3)
                row["source_count"] = len(state.get("sources", {}))
                row["sources"] = [s.model_dump() for s in state.get("sources", {}).values()]
                row["warnings"] = state.get("warnings", [])
                if state.get("final_report"):
                    row["report"] = state["final_report"]
                atomic_json(path, row)
            if active_cancel_event and active_cancel_event.is_set():
                row.update(status="cancelled", cancelled_at=timestamp())
                row["events"].append({"stage": "cancelled", "at": timestamp(),
                                      "elapsed_seconds": round(time.perf_counter() - started, 3)})
                break
        if row.get("status") == "cancelled":
            pass
        elif not row.get("report") and not resume:
            raise RuntimeError("no_report_generated")
        elif not row.get("report") and resume:
            snapshot = graph.get_state(thread_config)
            if snapshot.next:
                row.update(status="interrupted", error="The resumed checkpoint did not finish the report.")
            else:
                raise RuntimeError("no_report_generated")
        else:
            row.update(status="complete", completed_at=timestamp(),
                       elapsed_seconds=round(time.perf_counter() - started, 3))
    except Exception as exc:
        from openrouter_client import ProviderFailure
        code = (exc.code if isinstance(exc, ProviderFailure) else
                str(exc) if isinstance(exc, ValueError) and
                str(exc).startswith("structured_output_validation_failed:") else type(exc).__name__)
        row.update(status="failed", error=code,
                   error_help="Check provider availability, API credentials, and network access. Completed source collection is preserved.")
    finally:
        if gateway:
            row["model_measurements"] = gateway.measurements
        if search:
            row["search_measurements"] = search.events
        row["scrape_measurements"] = getattr(locals().get("scraper"), "events", [])
        row["cost_estimate"] = None
        row["cost_status"] = "unavailable_without_verified_model_pricing"
        if row.get("started_at") and row.get("elapsed_seconds") is None:
            try:
                row["elapsed_seconds"] = round((datetime.now(timezone.utc) - datetime.fromisoformat(
                    row["started_at"])).total_seconds(), 3)
            except (ValueError, TypeError):
                pass
        atomic_json(path, row)
        with active_lock:
            if active_cancel_event:
                active_cancel_event.clear()
            active_id = None
            active_cancel_event = None
        if "checkpoint_context" in locals():
            checkpoint_context.__exit__(None, None, None)


@app.post("/api/runs", status_code=202)
def start_run(request: RunRequest):
    global active_id, active_cancel_event
    if request.model not in MODELS:
        raise HTTPException(422, "Select one of the configured models.")
    if not request.topic.strip():
        raise HTTPException(422, "Enter a research topic.")
    if request.search_provider not in ("tavily", "firecrawl", "hybrid"):
        raise HTTPException(422, "Unknown search provider")
    if request.research_depth not in ("quick", "standard", "deep"):
        raise HTTPException(422, "Research depth must be quick, standard, or deep.")
    if request.output_format not in ("markdown", "pdf", "both"):
        raise HTTPException(422, "Output format must be markdown, pdf, or both.")
    if not credential(request.model):
        raise HTTPException(409, "Add the selected provider key to the server .env file.")
    with active_lock:
        if active_id:
            raise HTTPException(409, "A research run is already active.")
        active_id = str(uuid.uuid4())
        active_cancel_event = threading.Event()
        run_id = active_id
        row = {"id": run_id, "topic": request.topic.strip(), "model": request.model,
               "configuration": {"search_provider": request.search_provider,
                                 "max_sources": request.max_sources,
                                 "research_depth": request.research_depth,
                                 "output_format": request.output_format},
               "status": "queued", "created_at": timestamp(), "events": [], "sources": [],
               "source_count": 0, "report": "", "warnings": [], "elapsed_seconds": None,
               "cost_estimate": None, "cost_status": "unavailable_without_verified_model_pricing"}
        try:
            atomic_json(RUNS / (run_id + ".json"), row)
            executor.submit(perform_research, run_id, request)
        except Exception:
            active_id = None
            raise
    return row


@app.post("/api/runs/{run_id}/cancel", status_code=202)
def cancel_run(run_id: str):
    global active_id, active_cancel_event
    run = read_run(run_id)
    with active_lock:
        if active_id != run_id or active_cancel_event is None:
            raise HTTPException(409, "This run is not active.")
        active_cancel_event.set()
        run.update(status="cancelling", cancel_requested_at=timestamp())
        atomic_json(run_path(run_id), run)
    return {"id": run_id, "status": "cancelling"}


def has_resumable_checkpoint(run_id):
    if not CHECKPOINT_DB.exists():
        return False
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    from langgraph.checkpoint.sqlite import SqliteSaver
    with SqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as checkpointer:
        config = {"configurable": {"thread_id": run_id}}
        snapshot = checkpointer.get_tuple(config)
        return bool(snapshot and snapshot.checkpoint.get("channel_values"))


@app.post("/api/runs/{run_id}/resume", status_code=202)
def resume_run(run_id: str):
    global active_id, active_cancel_event
    run = read_run(run_id)
    if run["status"] not in ("interrupted", "cancelled", "failed"):
        raise HTTPException(409, "Only interrupted, cancelled, or failed runs can be resumed.")
    if run.get("report"):
        raise HTTPException(409, "This run already has a completed report.")
    if not has_resumable_checkpoint(run_id):
        raise HTTPException(409, "No valid LangGraph checkpoint is available for this run.")
    request = RunRequest.model_validate({"topic": run["topic"], "model": run["model"],
                                         **run.get("configuration", {})})
    with active_lock:
        if active_id:
            raise HTTPException(409, "A research run is already active.")
        active_id = run_id
        active_cancel_event = threading.Event()
        run.update(status="queued", error=None, resume_requested_at=timestamp())
        atomic_json(run_path(run_id), run)
        try:
            executor.submit(perform_research, run_id, request, resume=True)
        except Exception:
            active_id = None
            active_cancel_event = None
            raise
    return {"id": run_id, "status": "queued"}


@app.get("/api/runs/{run_id}/download")
def download(run_id: str, format: str = "md"):
    row = read_run(run_id)
    if row["status"] != "complete" or not row.get("report"):
        raise HTTPException(409, "This run has no completed report.")
    if format == "md":
        return Response(row["report"], media_type="text/markdown", headers={
            "Content-Disposition": 'attachment; filename="research-report.md"'})
    if format == "pdf":
        from reporting import save_pdf
        path = RUNS / (run_id + ".pdf")
        save_pdf(row["report"], path, overwrite=True)
        return FileResponse(path, filename="research-report.pdf", media_type="application/pdf")
    raise HTTPException(422, "Use md or pdf.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("DASHBOARD_PORT", "8765")))
