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

def test_daily_quota_stops(monkeypatch):
    monkeypatch.setenv('OPENROUTER_MIN_INTERVAL','0')
    calls=[]
    def handler(request):
        calls.append(1)
        return httpx.Response(429,json={'error':'daily quota exceeded'})
    client=OpenRouterClient(['first','second'],transport=httpx.MockTransport(handler),sleep=lambda _:None)
    import pytest
    with pytest.raises(ProviderFailure,match='shared_quota_exhausted'):
        client.complete('nvidia/nemotron-3-ultra-550b-a55b:free',[])
    assert len(calls)==1
    client.close()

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
