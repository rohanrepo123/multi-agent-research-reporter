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
    monkeypatch.setattr("tools.search.httpx.Client", lambda **kwargs: client)
    result = FirecrawlSearch("test-key").search("test", 2)
    assert result[0].url == "https://example.org/page"
    assert result[0].snippet == "Discovery snippet"


def test_search_does_not_hide_authentication_errors(monkeypatch):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(401)))
    monkeypatch.setattr("tools.search.httpx.Client", lambda **kwargs: client)
    with pytest.raises(httpx.HTTPStatusError):
        FirecrawlSearch("test-key").search("test", 2)
