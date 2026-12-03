"""DuckDuckGo search: no search API key required."""
from tenacity import retry, stop_after_attempt, wait_random_exponential

from models import SearchHit


class DuckDuckGoSearch:
    @retry(stop=stop_after_attempt(3), wait=wait_random_exponential(min=1, max=5), reraise=True)
    def search(self, query: str, limit: int) -> list[SearchHit]:
        from ddgs import DDGS

        results = DDGS(timeout=20).text(query, max_results=limit, backend="duckduckgo")
        return [SearchHit(url=r["href"], title=r.get("title", "Untitled"),
                          snippet=r.get("body", "")) for r in results]

class TavilySearch:
    def __init__(self, key):
        self.key = key

    def search(self, query, limit):
        import httpx
        response = httpx.post("https://api.tavily.com/search", headers={"Authorization": "Bearer " + self.key},
            json={"query": query, "max_results": limit, "search_depth": "basic"}, timeout=30)
        response.raise_for_status()
        return [SearchHit(url=r["url"], title=r.get("title", "Untitled"), snippet=r.get("content", ""))
                for r in response.json()["results"]]

class HybridSearch:
    def __init__(self, backends):
        self.backends = backends
        self.events = []

    def search(self, query, limit):
        from concurrent.futures import ThreadPoolExecutor
        import time
        from urllib.parse import urldefrag
        scores, hits = {}, {}
        def call(backend):
            start = time.perf_counter()
            try:
                rows = backend.search(query, limit)
                return rows, {"provider": type(backend).__name__, "status": "complete", "latency_seconds": time.perf_counter()-start}
            except Exception as exc:
                return [], {"provider": type(backend).__name__, "status": "failed", "error": type(exc).__name__, "latency_seconds": time.perf_counter()-start}
        with ThreadPoolExecutor(max_workers=len(self.backends)) as pool:
            for rows, event in pool.map(call, self.backends):
                self.events.append(event)
                for rank, hit in enumerate(rows, 1):
                    key = urldefrag(str(hit.url))[0].rstrip('/')
                    hits.setdefault(key, hit)
                    scores[key] = scores.get(key, 0) + 1/(60+rank)
        if not hits:
            raise RuntimeError("all_search_providers_failed_or_empty")
        return [hits[key] for key in sorted(scores, key=scores.get, reverse=True)[:limit]]

def make_search(settings):
    mode = settings.search_provider
    backends = []
    if mode in ("ddg", "hybrid"):
        backends.append(DuckDuckGoSearch())
    if mode in ("tavily", "hybrid"):
        if settings.tavily_api_key:
            backends.append(TavilySearch(settings.tavily_api_key.get_secret_value()))
        elif mode == "tavily":
            raise ValueError("missing_tavily_key")
    search = HybridSearch(backends)
    if mode == "hybrid" and not settings.tavily_api_key:
        search.events.append({"provider": "TavilySearch", "status": "skipped", "error": "missing_tavily_key"})
    return search
