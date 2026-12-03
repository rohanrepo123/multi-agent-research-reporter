"""Search adapters for configured API providers."""

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from models import SearchHit


def _retryable_search_error(exc):
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status in (408, 425, 429) or status >= 500
    return False


_search_retry = retry(
    retry=retry_if_exception(_retryable_search_error),
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(multiplier=0.2, min=0.2, max=2),
    reraise=True,
)


class TavilySearch:
    def __init__(self, key):
        self.key = key

    @_search_retry
    def search(self, query, limit):
        import httpx
        response = httpx.post("https://api.tavily.com/search", headers={"Authorization": "Bearer " + self.key},
            json={"query": query, "max_results": limit, "search_depth": "basic"}, timeout=30)
        response.raise_for_status()
        return [SearchHit(url=r["url"], title=r.get("title", "Untitled"), snippet=r.get("content", ""))
                for r in response.json()["results"]]

class HybridSearch:
    def __init__(self, backends, cache_ttl_seconds=0):
        from tools.cache import TTLCache
        self.backends = backends
        self.events = []
        self.cache = TTLCache(cache_ttl_seconds)

    def search(self, query, limit):
        from concurrent.futures import ThreadPoolExecutor
        import time
        from urllib.parse import urldefrag
        cache_key = (query.strip().casefold(), limit)
        cached = self.cache.get(cache_key)
        if cached is not None:
            self.events.append({"provider": "search_cache", "status": "hit", "latency_seconds": 0.0})
            return cached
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
        result = [hits[key] for key in sorted(scores, key=scores.get, reverse=True)[:limit]]
        self.cache.set(cache_key, result)
        return result

class FirecrawlSearch:
    def __init__(self, key):
        self.key = key

    @_search_retry
    def search(self, query, limit):
        import httpx
        with httpx.Client(timeout=30) as client:
            response = client.post("https://api.firecrawl.dev/v2/search",
                headers={"Authorization": "Bearer " + self.key},
                json={"query": query, "limit": limit})
            response.raise_for_status()
        data = response.json().get("data", {})
        rows = data.get("web", []) if isinstance(data, dict) else data
        return [SearchHit(url=r["url"], title=r.get("title", "Untitled"),
                          snippet=r.get("description", "")) for r in rows]

def make_search(settings):
    mode = settings.search_provider
    backends = []
    if mode in ("tavily", "hybrid"):
        if settings.tavily_api_key:
            backends.append(TavilySearch(settings.tavily_api_key.get_secret_value()))
        elif mode == "tavily":
            raise ValueError("missing_tavily_key")
    if mode in ("firecrawl", "hybrid"):
        if settings.firecrawl_api_key:
            backends.append(FirecrawlSearch(settings.firecrawl_api_key.get_secret_value()))
        elif mode == "firecrawl":
            raise ValueError("missing_firecrawl_key")
    search = HybridSearch(backends, getattr(settings, "search_cache_ttl_seconds", 0))
    if mode == "hybrid":
        for name, configured in (("TavilySearch", settings.tavily_api_key),
                                 ("FirecrawlSearch", settings.firecrawl_api_key)):
            if not configured:
                search.events.append({"provider": name, "status": "skipped", "error": "missing_api_key"})
        if not backends:
            raise ValueError("hybrid_search_requires_tavily_or_firecrawl_key")
    if mode != "hybrid" and not backends:
        raise ValueError("missing_search_provider_key")
    return search
