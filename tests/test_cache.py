from models import SearchHit
from tools.cache import TTLCache
from tools.search import HybridSearch


def test_ttl_cache_expiry_and_bounded_eviction():
    now = [0.0]
    cache = TTLCache(ttl_seconds=5, max_entries=1, clock=lambda: now[0])
    cache.set("a", [1])
    assert cache.get("a") == [1]
    cache.set("b", [2])
    assert cache.get("a") is None
    now[0] = 6
    assert cache.get("b") is None


def test_search_cache_avoids_repeat_provider_calls():
    class Backend:
        calls = 0

        def search(self, query, limit):
            self.calls += 1
            return [SearchHit(url="https://example.org/page", title="Example", snippet="Evidence")]

    backend = Backend()
    search = HybridSearch([backend], cache_ttl_seconds=30)
    assert search.search("query", 2) == search.search("query", 2)
    assert backend.calls == 1
    assert search.events[-1]["status"] == "hit"
