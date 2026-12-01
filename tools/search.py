"""DuckDuckGo search: no search API key required."""
from tenacity import retry, stop_after_attempt, wait_random_exponential

from models import SearchHit
import httpx


class DuckDuckGoSearch:
    @retry(stop=stop_after_attempt(3), wait=wait_random_exponential(min=1, max=5), reraise=True)
    def search(self, query: str, limit: int) -> list[SearchHit]:
        from ddgs import DDGS

        results = DDGS(timeout=20).text(query, max_results=limit, backend="duckduckgo")
        return [SearchHit(url=r["href"], title=r.get("title", "Untitled"),
                          snippet=r.get("body", "")) for r in results]


class FirecrawlSearch:
    """Use the configured Firecrawl account for web discovery."""
    def __init__(self, api_key: str, timeout: float = 30):
        self.api_key, self.timeout = api_key, timeout

    def search(self, query: str, limit: int) -> list[SearchHit]:
        with httpx.Client(timeout=self.timeout, headers={"Accept-Encoding": "gzip, deflate"}) as client:
            response = client.post("https://api.firecrawl.dev/v2/search", json={"query": query, "limit": limit},
                                   headers={"Authorization": f"Bearer {self.api_key}"})
            response.raise_for_status()
            payload = response.json()
            if not payload.get("success"):
                raise ValueError("Firecrawl search was unsuccessful.")
            return [SearchHit(url=row["url"], title=row.get("title", "Untitled"),
                              snippet=row.get("description", "")) for row in payload.get("data", {}).get("web", [])][:limit]
