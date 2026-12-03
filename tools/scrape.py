"""Public-web retrieval with bounded responses and validated redirect targets.

For an Internet-facing deployment, additionally enforce network-level egress policy:
DNS validation alone does not eliminate DNS-rebinding races.
"""
import ipaddress
import json
import socket
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential


def public_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
        raise ValueError("Only public HTTP(S) URLs without credentials are allowed.")
    if parts.port not in {None, 80, 443}:
        raise ValueError("Nonstandard network ports are not allowed.")
    addresses = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise ValueError("Private, loopback, and reserved network addresses are blocked.")
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path or "/", parts.query, ""))


class WebScraper:
    def __init__(self, timeout: float = 30, char_limit: int = 8000, firecrawl_key: str | None = None,
                 cache_ttl_seconds: int = 0):
        from tools.cache import TTLCache
        self.timeout, self.char_limit, self.firecrawl_key = timeout, char_limit, firecrawl_key
        self.cache = TTLCache(cache_ttl_seconds)
        self.events = []

    def scrape(self, url: str) -> str:
        return self.scrape_with_metadata(url)["content"]

    @retry(stop=stop_after_attempt(3), wait=wait_random_exponential(min=1, max=5),
           retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)), reraise=True)
    def scrape_with_metadata(self, url: str) -> dict[str, str | None]:
        url = public_url(url)
        cached = self.cache.get(url)
        if cached is not None:
            self.events.append({"status": "cache_hit", "url": url, "latency_seconds": 0.0})
            return cached
        import time
        started = time.perf_counter()
        with httpx.Client(timeout=self.timeout, follow_redirects=False, trust_env=False) as client:
            if self.firecrawl_key:
                response = client.post("https://api.firecrawl.dev/v2/scrape", json={
                    "url": url, "formats": ["markdown"], "onlyMainContent": True,
                }, headers={"Authorization": f"Bearer {self.firecrawl_key}"})
                response.raise_for_status()
                data = response.json()
                if not data.get("success"):
                    raise ValueError("Firecrawl returned an unsuccessful scrape.")
                payload = data.get("data", {})
                text = payload.get("markdown", "")
                metadata = self._clean_metadata(payload.get("metadata", {}))
            else:
                text, metadata = self._direct_document(client, url)
        text = text.strip()[:self.char_limit]
        if len(text) < 80:
            raise ValueError("Source has insufficient readable content.")
        document = {"content": text, **metadata}
        self.cache.set(url, document)
        self.events.append({"status": "complete", "url": url,
                            "latency_seconds": time.perf_counter() - started})
        return document

    @staticmethod
    def _clean_metadata(raw):
        if not isinstance(raw, dict):
            return {}
        def choose(*names):
            for name in names:
                value = raw.get(name)
                if isinstance(value, (str, int, float)) and str(value).strip():
                    return " ".join(str(value).split())[:240]
            return None
        return {"title": choose("title", "og:title"),
                "publisher": choose("siteName", "site_name", "og:site_name", "publisher"),
                "author": choose("author", "article:author"),
                "published_at": choose("publishedTime", "published_time", "article:published_time",
                                        "datePublished", "date_published", "date")}

    def _direct_document(self, client: httpx.Client, url: str):
        for _ in range(6):
            with client.stream("GET", public_url(url), headers={"User-Agent": "ResearchReportBot/1.0"}) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                kind = response.headers.get("content-type", "").lower()
                if not any(t in kind for t in ("text/html", "text/plain", "application/xhtml")):
                    raise ValueError("Unsupported source type; HTML and plain text only.")
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > 2_000_000:
                        raise ValueError("Source exceeds the 2 MB response limit.")
                raw = body.decode(response.encoding or "utf-8", errors="replace")
                if "text/plain" in kind:
                    return raw, {}
                soup = BeautifulSoup(raw, "html.parser")
                metadata = self._html_metadata(soup)
                for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                    tag.decompose()
                return soup.get_text(" ", strip=True), metadata
        raise ValueError("Too many redirects.")

    @staticmethod
    def _html_metadata(soup):
        metadata = {}
        for tag in soup.find_all("meta"):
            key = (tag.get("property") or tag.get("name") or "").strip().lower()
            value = tag.get("content")
            if key and value:
                metadata[key] = value
        title = soup.title.get_text(" ", strip=True) if soup.title else None
        raw = {
            "title": metadata.get("og:title") or metadata.get("twitter:title") or title,
            "site_name": metadata.get("og:site_name") or metadata.get("application-name"),
            "publisher": metadata.get("publisher"),
            "author": metadata.get("author") or metadata.get("article:author"),
            "published_time": next((metadata[key] for key in (
                "article:published_time", "og:published_time", "datepublished", "publishdate",
                "pubdate", "dc.date", "dcterms.created", "date") if metadata.get(key)), None),
        }
        for element in soup.select('time[datetime]'):
            raw["published_time"] = raw["published_time"] or element.get("datetime")
        for script in soup.select('script[type="application/ld+json"]'):
            try:
                payload = json.loads(script.string or script.get_text())
            except (json.JSONDecodeError, TypeError):
                continue
            nodes = payload if isinstance(payload, list) else [payload]
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                raw["published_time"] = raw["published_time"] or node.get("datePublished") or node.get("dateCreated")
                author = node.get("author")
                if isinstance(author, dict):
                    raw["author"] = raw["author"] or author.get("name")
                publisher = node.get("publisher")
                if isinstance(publisher, dict):
                    raw["publisher"] = raw["publisher"] or publisher.get("name")
        return WebScraper._clean_metadata(raw)

    def _direct(self, client: httpx.Client, url: str) -> str:
        return self._direct_document(client, url)[0]
