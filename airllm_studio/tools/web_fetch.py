"""Fetch readable text from a public web page without executing page code."""

from __future__ import annotations

import html
import ipaddress
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import requests

from .base import BaseTool, ToolResult

MAX_BYTES = 1_000_000
MAX_TEXT = 24_000
REDIRECTS = 4


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "iframe", "form", "nav", "footer"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in self._SKIP:
            self.skip_depth += 1
        elif tag.lower() in {"p", "br", "div", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag.lower() in self._SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            text = " ".join((data or "").split())
            if text:
                self.parts.append(text + " ")

    def text(self) -> str:
        return " ".join(" ".join(self.parts).split())


def _validate_public_url(url: str) -> str:
    parsed = urlsplit((url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only absolute http:// and https:// public URLs are allowed.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are blocked.")
    host = parsed.hostname.rstrip(".").lower()
    if host in {"localhost", "localhost.localdomain", "metadata.google.internal"}:
        raise ValueError("Local and metadata hosts are blocked.")
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            addresses = [
                ipaddress.ip_address(item[4][0])
                for item in socket.getaddrinfo(
                    host, parsed.port or (443 if parsed.scheme == "https" else 80)
                )
            ]
        except OSError as exc:
            raise ValueError(f"Could not resolve public host: {exc}") from exc
    if not addresses or any(not addr.is_global for addr in addresses):
        raise ValueError("Private, loopback, link-local, and reserved network addresses are blocked.")
    return parsed.geturl()


class WebFetchTool(BaseTool):
    name = "web_fetch"
    description = (
        "Read text from a public web page. Arguments: JSON "
        '{"url": "https://example.com"}. Scripts are never executed.'
    )

    def run(self, arguments: str) -> ToolResult:
        try:
            raw = (arguments or "").strip()
            args = __import__("json").loads(raw) if raw.startswith("{") else {"url": raw}
            url = _validate_public_url(str(args.get("url", "")))
            response = None
            for _ in range(REDIRECTS + 1):
                response = requests.get(
                    url,
                    headers={
                        "User-Agent": "AirLLMStudio/0.3 (+public-page reader)",
                        "Accept": "text/html,text/plain",
                    },
                    timeout=(5, 15),
                    stream=True,
                    allow_redirects=False,
                )
                if response.is_redirect or response.is_permanent_redirect:
                    location = response.headers.get("Location")
                    response.close()
                    if not location:
                        raise ValueError("Page returned a redirect without a destination.")
                    url = _validate_public_url(urljoin(url, location))
                    continue
                break
            else:
                raise ValueError("Too many redirects.")
            assert response is not None
            with response:
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").lower()
                if not any(
                    item in content_type
                    for item in ("text/html", "text/plain", "application/xhtml")
                ):
                    raise ValueError(
                        f"Unsupported content type: {content_type or 'unknown'}"
                    )
                chunks = []
                total = 0
                for chunk in response.iter_content(16384):
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise ValueError("Page exceeds the 1 MB read limit.")
                    chunks.append(chunk)
                body = b"".join(chunks).decode(
                    response.encoding or "utf-8", errors="replace"
                )
                if "html" in content_type:
                    parser = _TextExtractor()
                    parser.feed(body)
                    page_text = parser.text()
                else:
                    page_text = html.unescape(body)
                page_text = page_text[:MAX_TEXT]
                if not page_text.strip():
                    return ToolResult(True, f"No readable text found at {url}", {"url": url})
                return ToolResult(
                    True, f"Page: {url}\n\n{page_text}",
                    {"url": url, "text": page_text},
                )
        except Exception as exc:
            return ToolResult(False, f"Web page fetch failed: {exc}")
