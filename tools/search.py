"""Search adapters for configured API providers."""

from models import SearchHit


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

class FirecrawlSearch:
    def __init__(self, key):
        self.key = key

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
    search = HybridSearch(backends)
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
