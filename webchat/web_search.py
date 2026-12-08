"""Small, dependency-free search and public web page extraction."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from html.parser import HTMLParser
import http.client
import ipaddress
import json
import os
import socket
import time
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen


PAGE_CHARS = 5_000
RAW_CHARS = 24_000
PAGE_TIMEOUT = 5
SEARCH_TIMEOUT = 8
USER_AGENT = "Mozilla/5.0 (compatible; LocalWebChat/1.0)"
DDG_HTML = "https://html.duckduckgo.com/html/"
DDG_LITE = "https://lite.duckduckgo.com/lite/"
TAVILY_URL = "https://api.tavily.com/search"
HTML_LIMIT = 512_000
MAX_RESULTS = 10


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    content: str = ""


class SearchResults(list):
    def __init__(self, results, provider):
        super().__init__(results)
        self.provider = provider


def search_provider():
    provider = os.environ.get("WEBCHAT_SEARCH_PROVIDER", "").strip().lower()
    return "tavily" if os.environ.get("TAVILY_API_KEY") and provider != "ddg" else "duckduckgo"


def _clean(text):
    return " ".join(text.split())


def _http_url(url):
    try:
        parts = urlsplit(url)
        return bool(
            parts.scheme in ("http", "https") and parts.hostname and not parts.username
            and parts.password is None and (parts.port is None or 0 < parts.port < 65536)
            and not any(char.isspace() or ord(char) < 32 or char == "\\" for char in url)
        )
    except ValueError:
        return False


def _ddg_url(href):
    if href.startswith(("//", "/")):
        href = urljoin(DDG_HTML, href)
    try:
        parts = urlsplit(href)
        if parts.hostname in ("duckduckgo.com", "html.duckduckgo.com", "lite.duckduckgo.com"):
            target = parse_qs(parts.query).get("uddg")
            if target:
                href = target[0]
    except ValueError:
        return ""
    return href if _http_url(href) else ""


class _DDGParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self.capture = None
        self.current = None

    def handle_starttag(self, tag, attrs):
        if self.capture:
            return
        attrs = dict(attrs)
        classes = set((attrs.get("class") or "").split())
        if tag == "a" and classes & {"result__a", "result-link"}:
            self.current = None
            self.capture = (tag, _ddg_url(attrs.get("href") or ""), [])
        elif classes & {"result__snippet", "result-snippet"} and self.current:
            self.capture = (tag, None, [])

    def handle_endtag(self, tag):
        if not self.capture or self.capture[0] != tag:
            return
        _, url, text = self.capture
        self.capture = None
        text = _clean("".join(text))
        if url is None:
            self.current.snippet = text
        elif url and text:
            self.current = SearchResult(text, url)
            self.results.append(self.current)

    def handle_data(self, data):
        if self.capture:
            self.capture[2].append(data)


def _unique_results(results, limit):
    if limit <= 0:
        return []
    kept = []
    seen = set()
    for result in results:
        if result.url not in seen:
            kept.append(result)
            seen.add(result.url)
        if len(kept) >= limit:
            break
    return kept


def parse_duckduckgo_html(html, max_results=5):
    parser = _DDGParser()
    parser.feed(html)
    parser.close()
    return _unique_results(parser.results, max_results)


def parse_tavily_results(payload, max_results=5):
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("Tavily did not return a results list.")
    results = []
    for row in payload["results"]:
        if not isinstance(row, dict) or not isinstance(row.get("url"), str) or not _http_url(row["url"]):
            continue
        title, snippet = row.get("title"), row.get("content")
        results.append(SearchResult(
            _clean(title) if isinstance(title, str) and title.strip() else row["url"],
            row["url"], _clean(snippet) if isinstance(snippet, str) else "",
        ))
    return _unique_results(results, max_results)


class _PageTextParser(HTMLParser):
    hidden_tags = {"script", "style", "nav", "footer", "noscript", "svg", "template", "head"}
    blocks = {"article", "aside", "br", "div", "h1", "h2", "h3", "h4", "h5", "hr", "li", "main",
              "p", "section", "td", "th", "tr"}

    def __init__(self):
        super().__init__()
        self.hidden = []
        self.parts = []
        self.length = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.hidden_tags:
            self.hidden.append(tag)
        elif tag in self.blocks and not self.hidden:
            self.handle_data(" ")

    def handle_endtag(self, tag):
        if self.hidden and self.hidden[-1] == tag:
            self.hidden.pop()
        elif tag in self.blocks and not self.hidden:
            self.handle_data(" ")

    def handle_data(self, data):
        if not self.hidden and self.length < HTML_LIMIT:
            self.parts.append(data)
            self.length += len(data)

    def text(self):
        return _clean("".join(self.parts))[:PAGE_CHARS]


def extract_page_text(html):
    parser = _PageTextParser()
    parser.feed(html)
    parser.close()
    return parser.text()


def _public_addresses(host, port):
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    for _, _, _, _, address in addresses:
        ip = ipaddress.ip_address(address[0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            raise ValueError("Search pages must use public addresses.")
    return addresses


def _public_connection(parts, timeout):
    port = parts.port or (443 if parts.scheme == "https" else 80)
    addresses = _public_addresses(parts.hostname, port)
    connection_type = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(parts.hostname, port, timeout=timeout)

    def connect_vetted(_address, timeout, source_address):
        deadline = time.monotonic() + timeout
        error = OSError("No public address available.")
        for family, kind, protocol, _, address in addresses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sock = socket.socket(family, kind, protocol)
            try:
                sock.settimeout(remaining)
                if source_address:
                    sock.bind(source_address)
                sock.connect(address)
                return sock
            except OSError as exc:
                sock.close()
                error = exc
        raise error

    # Preserve the hostname for Host and TLS validation while connecting to the vetted IP.
    connection._create_connection = connect_vetted
    return connection


def _fetch_page(url):
    deadline = time.monotonic() + PAGE_TIMEOUT
    for _ in range(4):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not _http_url(url):
            return ""
        parts = urlsplit(url)
        target = parts.path or "/"
        if parts.query:
            target += "?" + parts.query
        with closing(_public_connection(parts, remaining)) as connection:
            connection.request("GET", target, headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain"})
            with connection.getresponse() as response:
                if response.status in (301, 302, 303, 307, 308):
                    if location := response.getheader("Location"):
                        url = urljoin(url, location)
                        continue
                    return ""
                if response.status != 200:
                    return ""
                kind = response.headers.get_content_type()
                if kind not in ("text/html", "application/xhtml+xml", "text/plain"):
                    return ""
                raw = response.read(HTML_LIMIT)
                try:
                    html = raw.decode(response.headers.get_content_charset() or "utf-8", errors="replace")
                except LookupError:
                    html = raw.decode("utf-8", errors="replace")
                return _clean(html)[:PAGE_CHARS] if kind == "text/plain" else extract_page_text(html)
    return ""


def _try_page(url):
    try:
        return _fetch_page(url)
    except (OSError, ValueError, http.client.HTTPException):
        return ""


def _fetch_pages(results):
    if not results:
        return
    executor = ThreadPoolExecutor(max_workers=len(results))
    try:
        tasks = [executor.submit(_try_page, result.url) for result in results]
        finished, _ = wait(tasks, timeout=PAGE_TIMEOUT)
        remaining = RAW_CHARS
        for result, task in zip(results, tasks):
            if task in finished and remaining > 0:
                result.content = task.result()[:min(PAGE_CHARS, remaining)]
                remaining -= len(result.content)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _tavily_search(query, limit):
    request = Request(
        TAVILY_URL, method="POST",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "query": query, "max_results": limit, "include_raw_content": False, "search_depth": "basic",
        }).encode(),
    )
    request.add_unredirected_header("Authorization", f"Bearer {os.environ['TAVILY_API_KEY']}")
    with urlopen(request, timeout=SEARCH_TIMEOUT) as response:
        return parse_tavily_results(json.loads(response.read(HTML_LIMIT)), limit)


def _ddg_search(query, limit):
    for base in (DDG_HTML, DDG_LITE):
        request = Request(base + "?" + urlencode({"q": query}), headers={"User-Agent": USER_AGENT})
        try:
            with urlopen(request, timeout=SEARCH_TIMEOUT) as response:
                results = parse_duckduckgo_html(response.read(HTML_LIMIT).decode("utf-8", "replace"), limit)
        except (OSError, ValueError, http.client.HTTPException):
            continue
        if results:
            return results
    return []


def run_web_search(query, max_results=5, fetch_pages=True):
    limit = min(MAX_RESULTS, max(1, max_results))
    if search_provider() == "tavily":
        try:
            results = _tavily_search(query, limit)
        except (OSError, ValueError, http.client.HTTPException):
            pass
        else:
            if fetch_pages:
                _fetch_pages(results)
            return SearchResults(results, "tavily")
    results = _ddg_search(query, limit)
    if fetch_pages:
        _fetch_pages(results)
    return SearchResults(results, "duckduckgo")


def format_search_context(results):
    references = "\n".join(f"[{i}] {r.title}\nURL: {r.url}\n{r.snippet}" for i, r in enumerate(results, 1))
    pages = "\n\n".join(f"[{i}] Page text: {r.content}" for i, r in enumerate(results, 1) if r.content)
    return (references + ("\n\n" + pages if pages else ""))[:RAW_CHARS]


def extractive_fallback_brief(query, results, max_chars=4000):
    if max_chars <= 0:
        return ""
    if not results:
        return f"No search results were available for {query}."[:max_chars]
    citations = []
    available = max_chars
    for result in results:
        prefix = f"- {result.url}"
        if len(prefix) + 1 <= available:
            citations.append((prefix, result))
            available -= len(prefix) + 1
    if not citations:
        return f"Source URLs exceed the brief limit for {query}."[:max_chars]
    lines = []
    for index, (prefix, result) in enumerate(citations):
        budget = available // (len(citations) - index)
        excerpt = _clean(f"{result.title}. {result.snippet or result.content}")
        suffix = f" — {excerpt[:budget - 3].rstrip()}" if budget > 3 and excerpt else ""
        lines.append(prefix + suffix)
        available -= len(suffix)
    return "\n".join(lines)
