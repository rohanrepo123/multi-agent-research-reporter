import httpx
import pytest

from tools.search import FirecrawlSearch


def test_search_parses_web_results_and_keeps_snippet_separate(monkeypatch):
    def handler(request):
        assert request.url.path == "/v2/search"
        return httpx.Response(200, json={"success": True, "data": {"web": [
            {"url": "https://example.org/page", "title": "Source", "description": "Discovery snippet"},
        ]}})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("httpx.Client", lambda **kwargs: client)
    result = FirecrawlSearch("test-key").search("test", 2)
    assert result[0].url == "https://example.org/page"
    assert result[0].snippet == "Discovery snippet"


def test_search_does_not_hide_authentication_errors(monkeypatch):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(401)))
    monkeypatch.setattr("httpx.Client", lambda **kwargs: client)
    with pytest.raises(httpx.HTTPStatusError):
        FirecrawlSearch("test-key").search("test", 2)


def test_tavily_retries_transient_server_error(monkeypatch):
    from tools.search import TavilySearch
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            response = httpx.Response(503)
        else:
            response = httpx.Response(200, json={"results": [
                {"url": "https://example.org", "title": "Example", "content": "Snippet"},
            ]})
        request = httpx.Request("POST", "https://api.tavily.com/search")
        response.request = request
        return response

    monkeypatch.setattr("httpx.post", post)
    result = TavilySearch("test-key").search("query", 1)
    assert len(calls) == 2
    assert result[0].title == "Example"
