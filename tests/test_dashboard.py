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
