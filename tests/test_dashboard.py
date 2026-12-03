import httpx
from openrouter_client import OpenRouterClient, ProviderFailure

def test_retry_and_rotation(monkeypatch):
    monkeypatch.setenv('OPENROUTER_MIN_INTERVAL','0')
    calls=[]
    def handler(request):
        calls.append(request.headers['authorization'])
        if len(calls)==1: return httpx.Response(429,headers={'retry-after':'0'},json={'error':'busy'})
        return httpx.Response(200,json={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}]})
    client=OpenRouterClient(['first','second'],transport=httpx.MockTransport(handler),sleep=lambda _:None)
    assert client.complete('nvidia/nemotron-3-ultra-550b-a55b:free',[])['text']=='ok'
    assert calls==['Bearer first','Bearer second']
    client.close()

def test_daily_quota_fails_over_to_second_account(monkeypatch):
    monkeypatch.setenv('OPENROUTER_MIN_INTERVAL','0')
    calls=[]
    def handler(request):
        calls.append(request.headers['authorization'])
        if len(calls)==1:
            return httpx.Response(429,json={'error':'daily quota exceeded'})
        return httpx.Response(200,json={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}]})
    client=OpenRouterClient(['first','second'],transport=httpx.MockTransport(handler),sleep=lambda _:None)
    import pytest
    assert client.complete('nvidia/nemotron-3-ultra-550b-a55b:free',[])['text']=='ok'
    assert calls==['Bearer first','Bearer second']
    client.close()

def test_all_daily_quotas_report_exhaustion(monkeypatch):
    monkeypatch.setenv('OPENROUTER_MIN_INTERVAL','0')
    def handler(request):
        return httpx.Response(429,json={'error':'daily quota exceeded'})
    client=OpenRouterClient(['first','second'],transport=httpx.MockTransport(handler),sleep=lambda _:None)
    import pytest
    with pytest.raises(ProviderFailure,match='all_keys_daily_quota_exhausted'):
        client.complete('nvidia/nemotron-3-ultra-550b-a55b:free',[])
    client.close()

def test_numbered_openrouter_environment_keys_are_numerically_ordered(monkeypatch):
    from openrouter_client import configured_keys
    for name in ('OPENROUTER_API_KEY','OPENROUTER_API_KEY_BACKUP','OPENROUTER_API_KEY_BACKUP2','OPENROUTER_API_KEYS'):
        monkeypatch.setenv(name,'')
    monkeypatch.setenv('OPENROUTER_API_KEY_2','second')
    monkeypatch.setenv('OPENROUTER_API_KEY_10','tenth')
    monkeypatch.setenv('OPENROUTER_API_KEY_1','first')
    assert configured_keys()==['first','second','tenth']

def test_api_has_no_evaluation_write():
    from fastapi.testclient import TestClient
    from dashboard import app
    with TestClient(app) as client:
        assert client.get('/').status_code==200
        assert client.get('/assets/app.js').status_code==200
        assert client.post('/api/benchmark').status_code==405
        assert client.post('/api/runs',headers={'Origin':'https://outside.example'},json={}).status_code==403
        cfg=client.get('/api/config').json()
        assert 'keys' not in cfg


def test_run_request_accepts_and_validates_depth_and_format():
    from dashboard import RunRequest
    assert RunRequest(topic="Research question", research_depth="deep", output_format="pdf").research_depth == "deep"
    import pytest
    with pytest.raises(ValueError):
        RunRequest(topic="Research question", research_depth="extreme")


def test_resume_refuses_run_without_checkpoint(monkeypatch, tmp_path):
    import json
    import uuid
    from fastapi.testclient import TestClient
    import dashboard
    run_id = str(uuid.uuid4())
    monkeypatch.setattr(dashboard, "RUNS", tmp_path)
    monkeypatch.setattr(dashboard, "has_resumable_checkpoint", lambda _: False)
    (tmp_path / f"{run_id}.json").write_text(json.dumps({
        "id": run_id, "topic": "Research question", "model": dashboard.MODELS[0],
        "configuration": {"search_provider": "hybrid", "max_sources": 8,
                           "research_depth": "standard", "output_format": "both"},
        "status": "interrupted", "report": "", "events": [], "sources": [],
    }), encoding="utf-8")
    with TestClient(dashboard.app) as client:
        response = client.post(f"/api/runs/{run_id}/resume")
    assert response.status_code == 409
    assert "checkpoint" in response.json()["detail"].lower()


def test_cancel_refuses_non_active_run(monkeypatch, tmp_path):
    import json
    import uuid
    from fastapi.testclient import TestClient
    import dashboard
    run_id = str(uuid.uuid4())
    monkeypatch.setattr(dashboard, "RUNS", tmp_path)
    monkeypatch.setattr(dashboard, "active_id", None)
    monkeypatch.setattr(dashboard, "active_cancel_event", None)
    (tmp_path / f"{run_id}.json").write_text(json.dumps({
        "id": run_id, "status": "complete", "report": "done", "events": [], "sources": [],
    }), encoding="utf-8")
    with TestClient(dashboard.app) as client:
        response = client.post(f"/api/runs/{run_id}/cancel")
    assert response.status_code == 409


def test_cancel_active_run_sets_cancellation_event(monkeypatch, tmp_path):
    import json
    import threading
    import uuid
    from fastapi.testclient import TestClient
    import dashboard
    run_id = str(uuid.uuid4())
    cancel_event = threading.Event()
    monkeypatch.setattr(dashboard, "RUNS", tmp_path)
    monkeypatch.setattr(dashboard, "active_id", run_id)
    monkeypatch.setattr(dashboard, "active_cancel_event", cancel_event)
    (tmp_path / f"{run_id}.json").write_text(json.dumps({
        "id": run_id, "status": "running", "report": "", "events": [], "sources": [],
    }), encoding="utf-8")
    with TestClient(dashboard.app) as client:
        response = client.post(f"/api/runs/{run_id}/cancel")
    assert response.status_code == 202
    assert cancel_event.is_set()
    assert json.loads((tmp_path / f"{run_id}.json").read_text(encoding="utf-8"))["status"] == "cancelling"


def test_resume_checkpointed_run_queues_same_run_id(monkeypatch, tmp_path):
    import json
    import uuid
    from fastapi.testclient import TestClient
    import dashboard
    run_id = str(uuid.uuid4())
    submitted = []
    monkeypatch.setattr(dashboard, "RUNS", tmp_path)
    monkeypatch.setattr(dashboard, "active_id", None)
    monkeypatch.setattr(dashboard, "active_cancel_event", None)
    monkeypatch.setattr(dashboard, "has_resumable_checkpoint", lambda _: True)
    monkeypatch.setattr(dashboard.executor, "submit", lambda *args, **kwargs: submitted.append((args, kwargs)))
    (tmp_path / f"{run_id}.json").write_text(json.dumps({
        "id": run_id, "topic": "Research question", "model": dashboard.MODELS[0],
        "configuration": {"search_provider": "hybrid", "max_sources": 8,
                           "research_depth": "standard", "output_format": "both"},
        "status": "interrupted", "report": "", "events": [], "sources": [],
    }), encoding="utf-8")
    with TestClient(dashboard.app) as client:
        response = client.post(f"/api/runs/{run_id}/resume")
    assert response.status_code == 202
    assert response.json() == {"id": run_id, "status": "queued"}
    assert submitted[0][0][1] == run_id
    assert submitted[0][1] == {"resume": True}


def test_sqlite_checkpointer_saves_resumable_graph_state(monkeypatch, tmp_path):
    from typing import TypedDict
    import pytest
    SqliteSaver = pytest.importorskip("langgraph.checkpoint.sqlite").SqliteSaver
    from langgraph.graph import END, START, StateGraph
    import dashboard

    class State(TypedDict):
        value: int

    run_id = "checkpoint-test"
    path = tmp_path / "checkpoints.sqlite"
    monkeypatch.setattr(dashboard, "CHECKPOINT_DB", path)
    with SqliteSaver.from_conn_string(str(path)) as saver:
        graph = StateGraph(State)
        graph.add_node("advance", lambda state: {"value": state["value"] + 1})
        graph.add_edge(START, "advance")
        graph.add_edge("advance", END)
        compiled = graph.compile(checkpointer=saver)
        compiled.invoke({"value": 1}, {"configurable": {"thread_id": run_id}})
    assert dashboard.has_resumable_checkpoint(run_id)
