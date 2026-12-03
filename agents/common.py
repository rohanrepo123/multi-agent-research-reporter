"""Evidence acquisition and cross-model integrity checks."""
import hashlib
import logging
from datetime import datetime, timezone
from urllib.parse import urlsplit

from models import Source
from tools.scrape import public_url

logger = logging.getLogger(__name__)


def acquire(queries, sources, search, scraper, settings, limit=None):
    sources = dict(sources)
    warnings = []
    capacity = settings.max_sources if limit is None else limit
    for query in queries:
        if len(sources) >= capacity:
            break
        try:
            hits = search.search(query, settings.search_results)
        except Exception as exc:
            logger.warning("Search failed (%s)", type(exc).__name__)
            warnings.append(f"A search failed ({type(exc).__name__}).")
            continue
        for hit in hits:
            if len(sources) >= capacity:
                break
            try:
                url = public_url(hit.url)
                source_id = "S" + hashlib.sha256(url.encode()).hexdigest()[:12]
                if source_id in sources:
                    continue
                if hasattr(scraper, "scrape_with_metadata"):
                    document = scraper.scrape_with_metadata(url)
                    content = document["content"]
                else:
                    document = {}
                    content = scraper.scrape(url)
                sources[source_id] = Source(
                    id=source_id, url=url, title=document.get("title") or hit.title, content=content,
                    retrieved_at=datetime.now(timezone.utc).isoformat(),
                    domain=urlsplit(url).hostname,
                    publisher=document.get("publisher"), author=document.get("author"),
                    published_at=document.get("published_at"),
                )
            except Exception as exc:
                logger.warning("Source retrieval failed (%s)", type(exc).__name__)
                warnings.append(f"A source could not be retrieved ({type(exc).__name__}).")
    return sources, warnings


def evidence_payload(sources):
    return [source.model_dump() for source in sources.values()]


def validate_source_ids(items, sources):
    for item in items:
        unknown = set(item.source_ids) - sources.keys()
        if unknown:
            raise ValueError(f"Model referenced unknown source IDs: {sorted(unknown)}")
