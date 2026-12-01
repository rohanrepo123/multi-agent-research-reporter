import socket

import httpx
import pytest

from tools.scrape import WebScraper, public_url


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.org", "http://user:pass@example.org",
    "http://example.org:8080", "http://127.0.0.1", "http://10.0.0.1",
    "http://169.254.169.254", "http://[::1]",
])
def test_block_unsafe_urls(url):
    with pytest.raises(ValueError):
        public_url(url)


def test_mixed_dns_answers_are_blocked(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: [
        (socket.AF_INET, 1, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET, 1, 6, "", ("10.0.0.1", 443)),
    ])
    with pytest.raises(ValueError, match="Private"):
        public_url("https://example.org")


def test_redirect_destination_is_validated(monkeypatch):
    visited = []

    def validate(url):
        visited.append(url)
        if "127.0.0.1" in url:
            raise ValueError("Private target")
        return url

    monkeypatch.setattr("tools.scrape.public_url", validate)
    transport = httpx.MockTransport(lambda req: httpx.Response(302, headers={"location": "http://127.0.0.1"}))
    with httpx.Client(transport=transport) as client:
        with pytest.raises(ValueError, match="Private"):
            WebScraper()._direct(client, "https://example.org")
    assert visited[-1] == "http://127.0.0.1"


@pytest.mark.parametrize("headers, body, error", [
    ({"content-type": "application/pdf"}, b"pdf", "Unsupported"),
    ({"content-type": "text/plain"}, b"x" * 2_000_001, "2 MB"),
], ids=["unsupported_mime", "oversized_body"])
def test_retrieval_limits(monkeypatch, headers, body, error):
    monkeypatch.setattr("tools.scrape.public_url", lambda url: url)
    transport = httpx.MockTransport(lambda req: httpx.Response(200, headers=headers, content=body))
    with httpx.Client(transport=transport) as client:
        with pytest.raises(ValueError, match=error):
            WebScraper()._direct(client, "https://example.org")
