"""Tool definitions and implementations.

Each tool is an async function plus a JSON-schema description the model sees.
"""

import asyncio
import contextvars
import os
import re
from urllib.parse import urlparse

import httpx

from cache import CACHES, normalize_key
from config import (
    LANGSEARCH_API_KEY,
    LANGSEARCH_API_URL,
    TAVILY_API_KEY,
    WEB_SCRAPER_API_KEY,
    WEB_SCRAPER_API_URL,
    WOLFRAM_APP_ID,
    WOLFRAM_API_URL,
)

# ---------------------------------------------------------------------------
# File system workspace (sandboxed)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.join(os.getcwd(), "bot_files")
os.makedirs(BASE_DIR, exist_ok=True)


def safe_path(file_path: str) -> str:
    """Resolve and validate that the path is within BASE_DIR."""
    full_path = os.path.realpath(os.path.join(BASE_DIR, file_path))
    base_real = os.path.realpath(BASE_DIR)
    if full_path != base_real and not full_path.startswith(base_real + os.sep):
        raise ValueError(f"Access denied: {file_path} is outside the workspace")
    return full_path


# Files written during the current agent run. Used so a long job can attach
# the artifacts it produced to its final Discord message.
written_files: contextvars.ContextVar = contextvars.ContextVar("written_files", default=None)


def track_file(path: str):
    """Record a file written by a tool, if we are inside a tracked run."""
    tracker = written_files.get()
    if tracker is not None:
        tracker.append(path)


# ---------------------------------------------------------------------------
# Wolfram Alpha
# ---------------------------------------------------------------------------
_WA_SKIP_PODS = {
    "number line", "manipulatives illustration", "visual representation of the integral",
    "plots", "plot", "diagram", "web results", "interesting facts", "wikipedia entry",
    "related questions", "time plot", "polar plot", "3d plot", "contour plot",
}


def _wa_pod_text(pod: dict) -> str:
    """Concatenate the plaintext subpods of a Wolfram Alpha pod."""
    parts = []
    for sub in pod.get("subpods", []) or []:
        text = (sub.get("plaintext") or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


async def wolfram_alpha(query: str) -> str:
    """Query the Wolfram Alpha computational engine and format the result."""
    if not WOLFRAM_APP_ID:
        return "Error: WOLFRAM_APP_ID is not configured."

    params = {"input": query, "appid": WOLFRAM_APP_ID, "output": "json"}

    async with httpx.AsyncClient(timeout=45.0) as client:
        try:
            # Wolfram Alpha rejects the default httpx User-Agent with a 403,
            # so send a normal-looking one.
            resp = await client.get(
                WOLFRAM_API_URL,
                params=params,
                headers={"User-Agent": "Mozilla/5.0 (compatible; DiscordBot/1.0)"},
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as e:
            return f"Wolfram Alpha API error ({e.response.status_code}): {e.response.text[:300]}"
        except Exception as exc:
            return f"Wolfram Alpha error: {exc}"

    result = data.get("queryresult", {})

    if not result.get("success"):
        # Surface the "did you mean" hints so the model can retry.
        tips = result.get("tips")
        if tips:
            return "Wolfram Alpha could not evaluate that query. Suggestions: " + "; ".join(tips)
        return "Wolfram Alpha could not evaluate that query. Try rephrasing it more specifically."

    lines = []

    # Show how the query was interpreted first - this is often the key detail.
    for pod in result.get("pods", []) or []:
        if (pod.get("title") or "").lower() == "input interpretation":
            text = _wa_pod_text(pod)
            if text:
                lines.append(f"Interpreted as: {text}")
            break

    # Primary results carry the actual answer.
    primary = []
    secondary = []
    for pod in result.get("pods", []) or []:
        title = (pod.get("title") or "").strip()
        if title.lower() in _WA_SKIP_PODS:
            continue
        text = _wa_pod_text(pod)
        if not text:
            continue
        (primary if pod.get("primary") else secondary).append((title, text))

    for title, text in primary:
        lines.append(f"\n{title}:\n{text}")

    # A couple of secondary pods add useful context without bloating context.
    for title, text in secondary[:2]:
        lines.append(f"\n{title}:\n{text}")

    if not lines:
        return "Wolfram Alpha returned no readable result for that query."

    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Tavily: keyless, LLM-optimised search and page extraction
# ---------------------------------------------------------------------------
# Measured from this host (same class of datacenter IP as Render):
#   Tavily keyless /search   -> 200 in 0.92 s, exact scored results
#   Tavily keyless /extract  -> 200 in 0.38 s, clean raw_content
#   mrkrsl/web-search-mcp    -> 8.3 s, 0 results (Bing/Brave/DDG all blocked)
# Keyless mode needs no account; TAVILY_API_KEY (1,000 free credits/month)
# raises the rate limit when configured.
TAVILY_API_URL = os.getenv("TAVILY_API_URL", "https://api.tavily.com").rstrip("/")


def _tavily_headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if TAVILY_API_KEY:
        headers["Authorization"] = f"Bearer {TAVILY_API_KEY}"
    else:
        headers["X-Tavily-Access-Mode"] = "keyless"
    return headers


async def tavily_search(query: str, count: int = 5,
                        depth: str = "basic") -> list[dict]:
    """Ranked, scored web results with clean LLM-ready text. Returns [] on error."""
    query = (query or "").strip()
    if not query:
        return []
    count = min(max(int(count or 5), 1), 10)
    key = f"{normalize_key(query)}|{count}|{depth}"
    cached = CACHES.get("tavily_search", key)
    if cached is not None:
        return cached
    payload = {
        "query": query,
        "max_results": count,
        "search_depth": "basic" if depth != "advanced" else "advanced",
    }
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                f"{TAVILY_API_URL}/search",
                headers=_tavily_headers(), json=payload)
            if resp.status_code != 200:
                return []
            results = resp.json().get("results") or []
        out = [{"title": r.get("title") or r.get("url") or "",
                "url": r.get("url") or "",
                "text": (r.get("content") or "").strip(),
                "score": float(r.get("score") or 0.0)}
               for r in results if r.get("url")]
        CACHES.put("tavily_search", key, out)
        return out
    except Exception:
        return []


async def tavily_extract(url: str) -> str:
    """Read one URL's clean content in ~0.4 s, keyless."""
    url = (url or "").strip()
    if not url:
        return ""
    key = f"extract|{normalize_key(url)}"
    cached = CACHES.get("tavily_extract", key)
    if cached is not None:
        return cached
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                f"{TAVILY_API_URL}/extract",
                headers=_tavily_headers(), json={"urls": [url]})
            if resp.status_code != 200:
                return ""
            items = resp.json().get("results") or []
        text = "\n\n".join((i.get("raw_content") or "").strip()
                           for i in items if i.get("raw_content")).strip()
        if text:
            CACHES.put("tavily_extract", key, text)
        return text
    except Exception:
        return ''


def format_search_results(sources: list[dict]) -> str:
    """One shared shape for Tavily and LangSearch results."""
    lines = []
    for src in sources:
        body = (src.get("text") or "").strip()
        lines.append(f"### {src.get('title') or src.get('url')}\n"
                     f"{src.get('url')}\n{body}")
    return "\n\n".join(lines)


async def search_sources(query: str, count: int = 6) -> tuple[str, str]:
    """Best available search: Tavily first, LangSearch as fallback or second opinion.

    Returns (formatted_text, engine_name). Tavily is fast and scored;
    LangSearch is a second independent index, which matters when sources
    contradict each other.
    """
    tav = await tavily_search(query, count=count)
    if tav:
        return format_search_results(tav), "tavily"
    lang = await web_search(query, count=count, deep=True)
    return lang, "langsearch"


async def search_both(query: str, count: int = 6) -> tuple[str, str]:
    """Query both independent indices in parallel and merge, deduping URLs.

    One engine alone can hands back a stale or wrong number (e.g. 'China
    is the biggest country in Asia at 9.6M km2', omitting Russia). Two
    independent indices make conflicts visible instead of hiding them.
    """
    tav_task = tavily_search(query, count=count)
    lang_task = web_search(query, count=count, deep=True)
    tav, lang_text = await asyncio.gather(tav_task, lang_task,
                                          return_exceptions=True)
    tav = tav if isinstance(tav, list) else []
    lang_text = lang_text if isinstance(lang_text, str) else ""
    engines = []
    if tav:
        engines.append("tavily")
    if lang_text and not lang_text.startswith("Error:"):
        engines.append("langsearch")
    seen = set()
    merged = []
    for src in tav:
        url = (src.get("url") or "").strip()
        if url and url not in seen:
            seen.add(url)
            merged.append(src)
    for block in _parse_search_results(lang_text):
        url = (block.get("url") or "").strip()
        if url and url not in seen:
            seen.add(url)
            merged.append(block)
    if merged:
        return format_search_results(merged[:count + 4]), "+".join(engines)
    return lang_text or format_search_results(tav), "none"


# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------
async def web_search(query: str, count: int = 5, freshness: str = "noLimit",
                     deep: bool = True) -> str:
    """Search the web via LangSearch and format the results.

    The results are cached for a quarter of an hour. The model very often
    runs the same search twice - once to find out, once because it wants
    to be sure - and each search is a slow round trip the person is
    waiting through. Failures are not cached: a retry is worth making.
    """
    if not LANGSEARCH_API_KEY:
        return "Error: LANGSEARCH_API_KEY not configured."

    count = min(max(count, 1), 10)
    key = f"{normalize_key(query)}|{count}|{freshness}|{int(bool(deep))}"
    cached = CACHES.get("web_search", key)
    if cached is not None:
        return cached

    payload = {
        "query": query,
        "count": count,
        "freshness": freshness,
    }
    if deep:
        # Measured on the live LangSearch key (2026-12-31): `{"text": True,
        # "highlights": True}` hits the full-text + query-relevant-excerpts
        # index reliably (8/8 calls, 0.3-0.8 s, authoritative sources).
        # The old `{"text": {"maxCharacters": 3000}}` object form bounced
        # between that index and a weak ~150-char snippet index, which is
        # what fed spam/tag pages to the verifier.
        payload["contents"] = {"text": True, "highlights": True}

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            resp = await client.post(
                LANGSEARCH_API_URL,
                headers={
                    "Authorization": f"Bearer {LANGSEARCH_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as e:
            return f"LangSearch API error ({e.response.status_code}): {e.response.text}"
        except Exception as exc:
            return f"LangSearch error: {exc}"

    sources = data.get("data", {}).get("webPages", {}).get("value", [])
    if not sources:
        return "No results found."

    lines = []
    for src in sources:
        name = src.get("name", "")
        url = src.get("url", "")
        # Highlights are LangSearch's query-relevant excerpts and the API
        # docs recommend them as the first source of evidence; fall back to
        # full text, then snippet.
        highlights = [str(h).strip() for h in (src.get("highlights") or [])
                      if str(h).strip()]
        body = ("\n\n".join(highlights) if highlights
                else (src.get("text") or src.get("snippet", "")))
        published = src.get("datePublished")
        if published and body and "Published:" not in body[:120]:
            body = f"Published: {published}\n{body}"
        lines.append(f"### {name}\n{url}\n{body}")

    result = "\n\n".join(lines)
    CACHES.put("web_search", key, result)
    return result


# ---------------------------------------------------------------------------
# Reading a page, and mapping a site
# ---------------------------------------------------------------------------
# Search finds the page. This reads it. The bot used to hand the model
# search snippets alone - 3000 characters of the top of a page - and a
# research question that needed the third section of the fourth result
# had no way to reach it. `web_fetch` reads any page as clean Markdown;
# `web_links` maps a site so the model can follow the pages that matter
# instead of guessing at URLs.
#
# It is a hosted service (webscrapermcp.com) with its own key, because
# running a browser farm in this process was never an option on Render.
# Every answer is bounded and cached: a page read twice in a quarter of
# an hour is one call, not two, and the credits are finite.

# How much of a page reaches the model. A whole book in one tool result
# pushes the room out of the context window, and the model stops reading
# before it reaches the end anyway.
PAGE_TEXT_LIMIT = 12000
LINKS_LIMIT = 30

# Key-free page reader (r.jina.ai): returns the page as clean Markdown with
# no account or API key. The hosted scraper is still preferred when its key
# is present, because it gives title, description and a site's link index;
# this is the fallback that makes URL access actually work when that key is
# absent or out of credits.
JINA_READER_URL = os.getenv("JINA_READER_URL", "https://r.jina.ai").rstrip("/")
JINA_TIMEOUT = float(os.getenv("JINA_TIMEOUT", "65"))
_PRIVATE_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
_PRIVATE_PREFIXES = ("10.", "127.", "192.168.", "169.254.", "172.16.",
                     "172.17.", "172.18.", "172.19.", "172.2", "172.30.",
                     "172.31.")


def _safe_url(url: str) -> str:
    """Only public http(s) URLs get handed to the reader."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        raise ValueError("only http(s) URLs can be read")
    if host in _PRIVATE_HOSTS or host.startswith(_PRIVATE_PREFIXES):
        raise ValueError("private or local addresses cannot be read")
    return url


def _markdown_links(text: str, *, same_site: bool = True,
                    base_url: str = "", limit: int = LINKS_LIMIT) -> list[str]:
    """Pull distinct links out of a Markdown page."""
    base = (urlparse(base_url).netloc or "").lower()
    seen = set()
    out = []
    for href in re.findall(r"\[[^\]]{1,160}\]\((https?://[^)\s]+)\)", text):
        href = href.rstrip(".,;)")
        if same_site and base and urlparse(href).netloc.lower() != base:
            continue
        if href in seen:
            continue
        seen.add(href)
        out.append(href)
        if len(out) >= limit:
            break
    return out


async def _jina_read(url: str) -> dict:
    """Read one public page through Jina Reader, with no API key."""
    url = _safe_url(url.strip())
    try:
        async with httpx.AsyncClient(timeout=JINA_TIMEOUT,
                                     follow_redirects=True) as client:
            resp = await client.get(
                f"{JINA_READER_URL}/{url}",
                headers={"Accept": "text/plain", "X-Return-Format": "markdown"},
            )
    except Exception as exc:
        return {"error": f"page reader error: {exc}"}
    if resp.status_code != 200:
        return {"error": f"page reader could not open the URL "
                         f"(HTTP {resp.status_code})"}
    raw = resp.text or ""
    title = ""
    for line in raw.splitlines()[:5]:
        if line.startswith("Title: "):
            title = line[7:].strip()
    body = raw
    marker = "Markdown Content:"
    if marker in raw:
        body = raw.split(marker, 1)[1].strip()
    if not body.strip():
        return {"error": "nothing readable came back from that URL"}
    return {"title": title, "url": url, "text": body,
            "links": _markdown_links(body, same_site=False,
                                     base_url=url, limit=LINKS_LIMIT)}


async def _scraper_get(tool: str, params: dict) -> dict:
    """One call to the scraper's REST API. Errors come back as text."""
    if not WEB_SCRAPER_API_KEY:
        return {"error": "web scraper key not configured "
                         "(WEB_SCRAPER_API_KEY)"}
    url = f"{WEB_SCRAPER_API_URL}/{tool}"
    async with httpx.AsyncClient(timeout=90.0) as client:
        try:
            resp = await client.get(
                url,
                params=params,
                headers={"Authorization": f"Bearer {WEB_SCRAPER_API_KEY}"},
            )
            if resp.status_code == 402:
                return {"error": "web scraper is out of credits - it says to "
                                 "top up at webscrapermcp.com/pricing"}
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            return {"error": f"web scraper error: {exc}"}


def _unwrap(data) -> dict:
    """The answer lives in `data`; hold the rest of the envelope lightly."""
    if isinstance(data, dict) and isinstance(data.get("data"), dict):
        return data["data"]
    return data if isinstance(data, dict) else {}


async def web_fetch(url: str) -> str:
    """Read a public web page as Markdown, with its title and links.

    Use it after a search has found the page, when the answer needs the
    page itself rather than the top of it. Links in the page are listed
    at the end so a follow-up read can pick one without searching again.
    """
    if not url or not url.strip():
        return "Error: no URL given."
    url = url.strip()
    key = f"fetch|{normalize_key(url)}"
    cached = CACHES.get("web_fetch", key)
    if cached is not None:
        return cached

    try:
        url = _safe_url(url)
    except ValueError as exc:
        return f"Error: {exc}"

    page = {}
    payload = {}
    scraper_error = ""
    if WEB_SCRAPER_API_KEY:
        payload = await _scraper_get("web_fetch", {"url": url})
        if payload.get("error"):
            scraper_error = payload["error"]
        else:
            page = _unwrap(payload)

    text = (page.get("text") or page.get("markdown") or "").strip()
    if not text:
        # No scraper key, out of credits, or an unreadable page: try
        # Tavily's keyless extractor, then the keyless Jina reader.
        extracted = await tavily_extract(url)
        if extracted:
            page = {"title": "", "url": url, "text": extracted,
                    "links": _markdown_links(extracted, same_site=False,
                                             base_url=url, limit=LINKS_LIMIT)}
            text = extracted
        else:
            reader = await _jina_read(url)
            if reader.get("error"):
                reason = reader["error"]
                if scraper_error:
                    reason += f" (scraper also said: {scraper_error})"
                return f"Error: {reason}"
            page = reader
            text = (page.get("text") or "").strip()

    title = (page.get("title") or "").strip()
    description = (page.get("description") or "").strip()
    # The scraper often returns the page title as the first Markdown
    # heading; don't print the same heading twice.
    if title and text.lstrip().startswith("# "):
        first = text.lstrip().splitlines()[0][2:].strip()
        if first.lower() == title.lower():
            text = "\n".join(text.lstrip().splitlines()[1:]).lstrip("\n")
    out = []
    if scraper_error and "credits" in scraper_error.lower():
        out.append(f"(note: hosted scraper: {scraper_error})")
    if title:
        out.append(f"# {title}")
    out.append(url)
    if description:
        out.append(description)
    out.append("")
    if len(text) > PAGE_TEXT_LIMIT:
        out.append(text[:PAGE_TEXT_LIMIT].rstrip())
        out.append(f"... [the page continues - {len(text)} characters "
                   f"in total, {PAGE_TEXT_LIMIT} shown]")
    else:
        out.append(text)

    links = page.get("links") or []
    if links:
        out.append("")
        out.append("## Links on this page")
        for link in links[:LINKS_LIMIT]:
            if isinstance(link, dict):
                out.append(f"- {link.get('text') or link.get('title') or ''} "
                           f"{link.get('url') or ''}".rstrip())
            else:
                out.append(f"- {link}")
        if len(links) > LINKS_LIMIT:
            out.append(f"- ... and {len(links) - LINKS_LIMIT} more")

    result = "\n".join(out).strip()
    CACHES.put("web_fetch", key, result)
    return result


async def web_links(url: str, same_site: bool = True,
                    limit: int = 25) -> str:
    """List the links of a page, with the titles of the pages they lead to.

    Use it to map a site before reading several of its pages: the
    documentation of a thing, the pages of a story, the results of a
    table of contents - so the second read is the page that matters
    rather than the first one that was guessed at.
    """
    if not url or not url.strip():
        return "Error: no URL given."
    url = url.strip()
    limit = min(max(int(limit or 25), 1), 50)
    key = f"links|{normalize_key(url)}|{int(bool(same_site))}|{limit}"
    cached = CACHES.get("web_links", key)
    if cached is not None:
        return cached

    page = {}
    if WEB_SCRAPER_API_KEY:
        payload = await _scraper_get("web_links", {
            "url": url, "same_site": str(bool(same_site)).lower(),
            "limit": limit,
        })
        if not payload.get("error"):
            page = _unwrap(payload)

    links = page.get("links") or []
    if not links:
        # Without the scraper's site map key, read the page itself and
        # take its links out of the Markdown.
        fetched = await web_fetch(url)
        hrefs = _markdown_links(fetched, same_site=bool(same_site),
                                base_url=url, limit=limit)
        links = [{"title": "", "url": h} for h in hrefs]
    if not links:
        return f"No links found on {url}."

    out = [f"Links from {url}:"]
    for link in links[:limit]:
        if isinstance(link, dict):
            title = (link.get("title") or link.get("text") or "").strip()
            href = (link.get("url") or "").strip()
            if href:
                out.append(f"- {title or href}\n  {href}")
        else:
            out.append(f"- {link}")
    trimmed = page.get("trimmed")
    if trimmed:
        out.append(f"(the list was shortened: {trimmed})")

    result = "\n".join(out)
    CACHES.put("web_links", key, result)
    return result


async def web_keyword_suggestions(query: str, limit: int = 25) -> str:
    """Real search phrases people type around a topic (Google suggestions).

    Useful when a search returns scattered results: see how people actually
    phrase the question, then search that wording instead of guessing.
    """
    query = (query or "").strip()
    if not query:
        return "Error: no phrase given."
    limit = min(max(int(limit or 25), 1), 100)
    payload = await _scraper_get("web_keyword_suggestions",
                                 {"query": query, "limit": limit})
    if payload.get("error"):
        return f"Error: {payload['error']}"
    data = _unwrap(payload)
    suggestions = data.get("suggestions") or []
    if isinstance(suggestions, list) and suggestions and isinstance(suggestions[0], dict):
        lines = [f"- {s.get('suggestion') or s.get('query') or s.get('text') or s}"
                 for s in suggestions[:limit]]
    else:
        lines = [f"- {s}" for s in suggestions[:limit]]
    if not lines:
        return f"No suggestions found for {query!r}."
    return f"Search phrasings around {query!r}:\n" + "\n".join(lines)


async def web_domain_rank(domains: str) -> str:
    """How popular up to 5 websites are worldwide (top one million domains).

    A credibility signal when choosing between conflicting sources.
    """
    domains = (domains or "").strip()
    if not domains:
        return "Error: no domains given."
    payload = await _scraper_get("web_domain_rank", {"domains": domains})
    if payload.get("error"):
        return f"Error: {payload['error']}"
    data = _unwrap(payload)
    sites = data.get("websites") or []
    if not sites:
        return f"No rank data for {domains!r}."
    lines = []
    for site in sites[:5]:
        rank = site.get("rank")
        lines.append(f"- {site.get('domain')}: "
                     f"{'rank ' + str(rank) if rank else 'outside top 1M'}"
                     f"{' (' + str(site.get('change')) + ' in 30d)' if site.get('change') else ''}")
    return "Domain popularity (Tranco top 1M):\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Figure verification
# ---------------------------------------------------------------------------
# The model must not assert arithmetic it has not actually performed. This
# evaluates the expressions behind its claims so the numbers can be checked
# against a real engine rather than trusted from the model's head.
#
# Expressions are evaluated with a whitelisted AST walker - no names, no
# attribute access, no arbitrary calls - so nothing can escape the sandbox.

import ast
import math

_SAFE_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "floor": math.floor,
    "ceil": math.ceil, "fabs": math.fabs, "exp": math.exp, "log": math.log,
    "log2": math.log2, "log10": math.log10, "pow": pow, "min": min, "max": max,
    "sum": sum, "factorial": math.factorial, "gcd": math.gcd, "log1p": math.log1p,
}

_SAFE_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf}

_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}

_MAX_POW = 10000  # stop 10**1000000 style blow-ups


def _safe_eval(expr: str):
    """Evaluate an arithmetic expression using only whitelisted operations."""
    tree = ast.parse(expr, mode="eval")

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("only numbers are allowed")
            return node.value
        if isinstance(node, ast.BinOp):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"operator {type(node.op).__name__} not allowed")
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW:
                raise ValueError("exponent too large")
            return op(left, right)
        if isinstance(node, ast.UnaryOp):
            operand = walk(node.operand)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return operand
            raise ValueError("unary operator not allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError("function not allowed")
            if node.keywords:
                raise ValueError("keyword arguments not allowed")
            return _SAFE_FUNCS[node.func.id](*[walk(a) for a in node.args])
        if isinstance(node, ast.Name):
            if node.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[node.id]
            raise ValueError(f"name '{node.id}' is not allowed")
        if isinstance(node, (ast.List, ast.Tuple)):
            return [walk(e) for e in node.elts]
        raise ValueError(f"{type(node).__name__} not allowed")

    return walk(tree)


def _fmt(value) -> str:
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return str(value)
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:.6g}"
    return str(value)


async def verify_claims(checks: list) -> str:
    """Recompute the arithmetic behind claimed figures and report mismatches.

    Each check is {"expression": "<arithmetic>", "claimed": "<value>"} where
    `claimed` is what the answer asserts. The expression is evaluated here and
    compared, so any figure the model states can be proven rather than trusted.
    """
    if not checks:
        return "Error: no checks supplied."

    lines = []
    mismatches = 0
    for i, check in enumerate(checks, 1):
        if not isinstance(check, dict):
            lines.append(f"{i}. ERROR: check must be an object")
            mismatches += 1
            continue
        expr = str(check.get("expression", "")).strip()
        claimed = check.get("claimed")
        if not expr:
            lines.append(f"{i}. ERROR: missing expression")
            mismatches += 1
            continue
        try:
            actual = _safe_eval(expr)
        except Exception as exc:
            lines.append(f"{i}. ERROR: could not evaluate {expr!r}: {exc}")
            mismatches += 1
            continue

        actual_s = _fmt(actual)
        if claimed is None:
            lines.append(f"{i}. OK  {expr} = {actual_s}")
            continue
        claimed_s = str(claimed).strip()
        try:
            claimed_num = float(claimed_s.replace(",", "").replace("$", "").rstrip("%"))
        except ValueError:
            lines.append(f"{i}. OK  {expr} = {actual_s} (claimed: {claimed_s})")
            continue
        try:
            actual_num = float(actual_s)
        except (TypeError, ValueError):
            lines.append(f"{i}. OK  {expr} = {actual_s} (claimed: {claimed_s})")
            continue

        # Allow a small relative tolerance for rounding in the claim.
        tolerance = max(abs(claimed_num) * 0.005, 0.005)
        if abs(actual_num - claimed_num) <= tolerance:
            lines.append(f"{i}. OK  {expr} = {actual_s} (claimed {claimed_s})")
        else:
            mismatches += 1
            lines.append(
                f"{i}. MISMATCH  {expr} = {actual_s}, but the answer claims "
                f"{claimed_s}. Fix the number before presenting it."
            )

    header = f"Recomputed {len(checks)} figure(s); {mismatches} mismatch(es)."
    return header + "\n" + "\n".join(lines)


async def draw_diagram(spec: dict, filename: str = "diagram.png") -> str:
    """Draw a diagram and save it as a PNG in the workspace.

    `spec` is {"title": ..., "nodes": [...], "edges": [...]}. The layout is
    computed from each node's row/column, so the caller never has to work out
    coordinates.
    """
    if not isinstance(spec, dict):
        return "Error: draw_diagram needs a specification object."
    nodes = spec.get("nodes")
    if not nodes:
        return "Error: a diagram needs at least one node."

    name = os.path.basename(str(filename or "diagram.png"))
    if not name.lower().endswith(".png"):
        name += ".png"
    path = safe_path(name)

    try:
        from diagrams import diagram_to_png

        diagram_to_png(spec, path)
    except Exception as exc:
        return f"Error: could not draw the diagram: {exc}"

    track_file(path)
    return (
        f"Drew the diagram '{name}' ({len(nodes)} nodes) and saved it in the "
        f"workspace. It will be attached to your reply automatically."
    )


# ---------------------------------------------------------------------------
# File tools
# ---------------------------------------------------------------------------
async def read_file(file_path: str) -> str:
    """Read the contents of a file from the workspace."""
    try:
        path = safe_path(file_path)
    except ValueError as e:
        return str(e)
    if not os.path.exists(path):
        return f"Error: File not found: {file_path}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as exc:
        return f"Error reading file: {exc}"


async def write_file(file_path: str, content: str) -> str:
    """Write content to a file in the workspace. Creates/overwrites the file."""
    try:
        path = safe_path(file_path)
    except ValueError as e:
        return str(e)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        track_file(path)
        return f"Successfully wrote {len(content)} characters to {file_path}"
    except Exception as exc:
        return f"Error writing file: {exc}"


async def edit_file(file_path: str, old_string: str, new_string: str) -> str:
    """Edit a file by replacing old_string with new_string (first occurrence only)."""
    try:
        path = safe_path(file_path)
    except ValueError as e:
        return str(e)
    if not os.path.exists(path):
        return f"Error: File not found: {file_path}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        if old_string not in content:
            return f"Error: old_string not found in {file_path}"
        new_content = content.replace(old_string, new_string, 1)
        with open(path, "w", encoding="utf-8") as f:
            f.write(new_content)
        track_file(path)
        return f"Successfully edited {file_path}"
    except Exception as exc:
        return f"Error editing file: {exc}"


# ---------------------------------------------------------------------------
# Tool schemas shown to the model
# ---------------------------------------------------------------------------
# Fill colours a diagram node may use.
VALID_COLORS = (
    "red", "pink", "violet", "blue", "cyan", "green", "yellow", "orange",
    "gray", "brown", "black",
)

# ---------------------------------------------------------------------------
# Academic papers and PDFs
# ---------------------------------------------------------------------------
async def search_papers(query: str, limit: int = 5, year: int = 0) -> str:
    """Search academic literature (Google Scholar via scholarly)."""
    from papers import search_scholar

    return await search_scholar(query, limit=limit, year=year)


async def paper_details(title: str) -> str:
    """Look one paper up by title and return its full record."""
    from papers import paper_details as _details

    return await _details(title)


async def read_pdf(source: str, pages: str = "", max_chars: int = 60000) -> str:
    """Read a PDF from the workspace or from a URL and extract its text."""
    from pdf_reader import extract_pdf_text, fetch_pdf

    source = (source or "").strip()
    if not source:
        return "Error: no PDF source given."

    if source.startswith(("http://", "https://")):
        data, err = await fetch_pdf(source)
        if err:
            return f"Error downloading the PDF: {err}"
    else:
        try:
            path = safe_path(source)
        except ValueError as exc:
            return (f"{exc}. Use a path inside the workspace or an http(s) "
                    f"URL for the PDF.")
        if not os.path.exists(path):
            return f"Error: File not found: {source}"
        if not path.lower().endswith(".pdf"):
            return f"Error: {source} is not a PDF file."
        try:
            with open(path, "rb") as f:
                data = f.read()
        except Exception as exc:
            return f"Error reading the PDF: {exc}"

    try:
        max_chars = max(1000, min(int(max_chars or 60000), 200000))
    except Exception:
        max_chars = 60000

    return extract_pdf_text(data, pages=pages, max_chars=max_chars)


# ---------------------------------------------------------------------------
# Hugging Face Hub
# ---------------------------------------------------------------------------
async def hf_search_models(query: str, limit: int = 10, sort: str = "downloads") -> str:
    """Search the Hugging Face Hub for models."""
    from huggingface import search_models

    return await search_models(query, limit=limit, sort=sort)


async def hf_search_datasets(query: str, limit: int = 10, sort: str = "downloads") -> str:
    """Search the Hugging Face Hub for datasets."""
    from huggingface import search_datasets

    return await search_datasets(query, limit=limit, sort=sort)


async def hf_model_info(model_id: str) -> str:
    """Read a model's card, tags and file list from the Hub."""
    from huggingface import model_info

    return await model_info(model_id)


async def hf_dataset_info(dataset_id: str) -> str:
    """Read a dataset's card, tags and file list from the Hub."""
    from huggingface import dataset_info

    return await dataset_info(dataset_id)


async def hf_read_file(repo_id: str, path: str = "README.md",
                       repo_type: str = "model") -> str:
    """Read a file out of a Hub repository."""
    from huggingface import read_repo_file

    return await read_repo_file(repo_id, path=path, repo_type=repo_type)


async def hf_download(repo_id: str, repo_type: str = "model", filename: str = "",
                      max_bytes: int = 2 * 1024 * 1024 * 1024) -> str:
    """Download a model or dataset from the Hub into the workspace."""
    from huggingface import download_repo

    dest = os.path.join(BASE_DIR, "hf", repo_type, repo_id.replace("/", "--"))
    os.makedirs(dest, exist_ok=True)
    return await download_repo(repo_id, repo_type=repo_type, filename=filename,
                               dest=dest, max_bytes=max_bytes)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "wolfram_alpha",
            "description": (
                "Compute with WolframAlpha's computational engine. Use this FIRST for any "
                "math, algebra, calculus, statistics, physics, chemistry, unit conversion, "
                "or date question: derivatives, integrals, equations, simplification, "
                "factoring, matrices, probabilities, conversions. Prefer this over writing "
                "code for arithmetic and symbolic math. Returns the primary result and "
                "related details."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The query in natural language or Wolfram Language notation. "
                            "Be specific: 'integrate x^2 from 0 to 3', 'simplify (x^2-1)/ln(x)', "
                            "'solve x^2 + 3x - 4 = 0', '1500 kg to pounds'."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code",
            "description": (
                "Execute code. This is the DEFAULT for code - use it first. "
                "Use for data processing, string/file work, or algorithms on "
                "data you already have. For pure math and symbolic "
                "computation, use the wolfram_alpha tool instead.\n"
                "Only reach for kaggle_run when this sandbox cannot do the "
                "job: it needs a GPU, a Kaggle dataset, or a long training "
                "run. Kaggle is a fallback, not the first stop - it is slower "
                "and its token can be refused for kernels independently of "
                "the bot. Try here first, then fall back if it fails.\n"
                "It runs on the fast sandbox where one is configured, and on "
                "Kaggle otherwise, so a script that downloads something or "
                "installs a package works here too. A package the script "
                "installs is installed before the script runs, so importing "
                "it at the top works.\n"
                "FILES: write what the script produces into /kaggle/working "
                "(a relative path is fine) and the files are collected, kept "
                "for the next run, and attached to the reply."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "The code to execute"},
                    "language": {"type": "string", "description": "Programming language (python, javascript, bash)", "default": "python"},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kaggle_run",
            "description": (
                "Run a Python script on Kaggle's free cloud compute. Use this for "
                "the heavy work the quick sandbox is not for: training a model, "
                "fitting something over a real dataset, or anything that needs a "
                "GPU, PyTorch, scikit-learn, or a Kaggle dataset mounted for you.\n"
                "numpy, pandas, scikit-learn, scipy and PyTorch are already "
                "installed.\n"
                "IMPORTANT: this machine HAS internet access, so use it for "
                "anything that needs live data - downloading prices, calling an "
                "API, pip installing a package. The code tool's sandbox has no "
                "network, so if a script there failed on a connection, run it "
                "here instead.\n"
                "PACKAGES: if the script installs a package with pip, it is "
                "installed before the script runs, so importing it at the top "
                "of the script works. Nothing else needs to be done. If the "
                "script imports a package it never installs, the missing one "
                "is installed and the script is run again.\n"
                "FILES: write the files the script produces into "
                "/kaggle/working (the working directory - a relative path is "
                "fine). Files written anywhere else are not collected. The "
                "files are downloaded, attached to the reply, and kept for the "
                "next run, so a later run can read them with read_file.\n"
                "It takes about 20-30 seconds per run, so prefer the code tool "
                "for quick snippets and use this one when the job is genuinely "
                "heavy. The script's stdout is returned, along with any files it "
                "wrote."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The complete Python script to run.",
                    },
                    "datasets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Kaggle datasets to mount, by their full ref - "
                            "'owner/dataset-slug'. A bare name like 'titanic' "
                            "is looked up and mounted if it can be found. They "
                            "appear at /kaggle/input/<ref>/."
                        ),
                    },
                    "accelerator": {
                        "type": "string",
                        "description": (
                            "Empty for CPU (free and unlimited). 'NvidiaTeslaT4' "
                            "or 'NvidiaH100' for a GPU, 'TpuV5E8' for a TPU. GPU "
                            "and TPU time come out of a weekly quota - if the "
                            "quota is used up, the run on the CPU instead."
                        ),
                        "default": "",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Seconds to wait for the script (default 600).",
                        "default": 600,
                    },
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kaggle_datasets",
            "description": (
                "Search Kaggle's public datasets - thousands of curated, "
                "ready-to-use data sets that are free to download. Use it to "
                "find real data to work with instead of inventing it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "search": {
                        "type": "string",
                        "description": "What to look for, e.g. 'house prices', 'covid'.",
                    },
                    "limit": {"type": "integer", "description": "How many to return (default 15)", "default": 15},
                },
                "required": ["search"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kaggle_models",
            "description": (
                "Search Kaggle's trained models - ready-made models you can run "
                "inference with, instead of training one yourself."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "search": {
                        "type": "string",
                        "description": "What to look for, e.g. 'sentiment', 'resnet'.",
                    },
                    "limit": {"type": "integer", "description": "How many to return (default 15)", "default": 15},
                },
                "required": ["search"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information, news, facts, or anything not in your training data. Returns titles, URLs, and the page text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "count": {"type": "integer", "description": "Number of results (default 5, max 10)", "default": 5},
                    "freshness": {"type": "string", "description": "Time filter: 'noLimit' (default), 'oneDay', 'oneWeek', 'oneMonth', 'oneYear', or a date range 'YYYY-MM-DD..YYYY-MM-DD'", "default": "noLimit"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Read one public web page in full, as clean Markdown with its title, description and the links on it. Use it when a search result is not enough and the answer needs the page itself - a document, an article, a spec, a price page, a forum thread. Takes the page's URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The full http(s) URL of the page to read"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_links",
            "description": "List the links on a page, with the titles of the pages they lead to, across up to 4 pages of the same site. Use it to map a site before reading several of its pages - documentation, a series of articles, a table of contents - so the second read is the page that matters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The full http(s) URL of the page to start from"},
                    "same_site": {"type": "boolean", "description": "Only links on the same site (default true)"},
                    "limit": {"type": "integer", "description": "How many links to return (default 25, max 50)"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to the file to read (relative to workspace)"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_papers",
            "description": (
                "Search academic literature (Google Scholar via scholarly). Use this "
                "for finding peer-reviewed papers, preprints, journal articles and "
                "their citation counts - anything a plain web search would answer "
                "with blog posts instead. Returns title, authors, year, venue, "
                "citation count, abstract and a link for each hit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "What to search for, e.g. 'sparse attention transformer' "
                            "or 'CRISPR base editing efficiency'."
                        ),
                    },
                    "limit": {"type": "integer", "description": "Number of papers to return (default 5, max 15)", "default": 5},
                    "year": {"type": "integer", "description": "Only papers published in this year (0 = any)", "default": 0},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "paper_details",
            "description": (
                "Look up one paper by title and get its full record: abstract, "
                "authors, venue, year, citation count, DOI and a BibTeX citation. "
                "Use after search_papers when you need the details of a specific hit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "The exact title of the paper"},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_pdf",
            "description": (
                "Read a PDF and extract its text with PyMuPDF. Use it for papers, "
                "reports and any document you have a link or a workspace file for. "
                "The text comes back page by page, so you can cite the page you "
                "read something on."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Workspace path or http(s) URL of the PDF"},
                    "pages": {"type": "string", "description": "Pages to read, e.g. '1-3,7' (default: the whole document)"},
                    "max_chars": {"type": "integer", "description": "Maximum characters to return (default 60000)", "default": 60000},
                },
                "required": ["source"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hf_search_models",
            "description": (
                "Search the Hugging Face Hub for models. Use it to find a model "
                "that already does what the user wants - text generation, "
                "embeddings, image generation, speech, classification - instead "
                "of writing one from scratch. Returns the model id, its task, "
                "downloads, likes and tags."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, e.g. 'text-to-image' or 'code llama'"},
                    "limit": {"type": "integer", "description": "Number of models to return (default 10, max 50)", "default": 10},
                    "sort": {"type": "string", "description": "Sort by 'downloads' (default), 'likes', 'trending' or 'lastModified'", "default": "downloads"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hf_search_datasets",
            "description": (
                "Search the Hugging Face Hub for datasets. Use it when the task "
                "needs real data to work on - a corpus to analyse, a benchmark "
                "to run, images or audio to process. Returns the dataset id, "
                "downloads, likes and tags."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, e.g. 'financial sentiment' or 'medical images'"},
                    "limit": {"type": "integer", "description": "Number of datasets to return (default 10, max 50)", "default": 10},
                    "sort": {"type": "string", "description": "Sort by 'downloads' (default), 'likes', 'trending' or 'lastModified'", "default": "downloads"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hf_model_info",
            "description": (
                "Read one Hugging Face model: its card (what it does, how to "
                "run it), its tags, license, base model and the files in the "
                "repository. Use it after hf_search_models to find out how a "
                "specific model is meant to be used."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {"type": "string", "description": "The model id, e.g. 'meta-llama/Llama-3.1-8B-Instruct'"},
                },
                "required": ["model_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hf_dataset_info",
            "description": (
                "Read one Hugging Face dataset: its card (what is in it, how it "
                "is split, how to load it), its tags, license and the files in "
                "the repository. Use it after hf_search_datasets."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_id": {"type": "string", "description": "The dataset id, e.g. 'squad'"},
                },
                "required": ["dataset_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hf_read_file",
            "description": (
                "Read a file out of a Hugging Face repository - the model card, "
                "a config.json, a dataset script, a sample data file. Use it "
                "when the card does not say enough."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_id": {"type": "string", "description": "The repository id, e.g. 'meta-llama/Llama-3.1-8B-Instruct'"},
                    "path": {"type": "string", "description": "Path inside the repository (default: README.md)", "default": "README.md"},
                    "repo_type": {"type": "string", "description": "'model' (default) or 'dataset'", "default": "model"},
                },
                "required": ["repo_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hf_download",
            "description": (
                "Download a model or dataset from the Hugging Face Hub into the "
                "workspace, using the Hub token so gated repositories work too. "
                "Give a filename to download just that file, or leave it empty "
                "for the whole repository. The files land in the workspace, "
                "where you can read them with read_file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_id": {"type": "string", "description": "The repository id, e.g. 'gpt2' or 'squad'"},
                    "repo_type": {"type": "string", "description": "'model' (default) or 'dataset'", "default": "model"},
                    "filename": {"type": "string", "description": "One file to download (default: the whole repository)"},
                    "max_bytes": {"type": "integer", "description": "Size limit in bytes (default 2 GB)", "default": 2147483648},
                },
                "required": ["repo_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file in the workspace. Creates or overwrites the file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to the file to write (relative to workspace)"},
                    "content": {"type": "string", "description": "Content to write to the file"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit a file by replacing old_string with new_string (first occurrence only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to the file to edit"},
                    "old_string": {"type": "string", "description": "Text to find and replace"},
                    "new_string": {"type": "string", "description": "Text to replace old_string with"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_diagram",
            "description": (
                "Draw a diagram - a flowchart, architecture sketch, pipeline, or "
                "concept map - and send it as an image. Describe the nodes and the "
                "connections between them; the layout is worked out for you, so you "
                "only need to say what each box says and how the arrows run. Use this "
                "whenever a picture would explain something better than prose."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Optional title shown above the diagram.",
                    },
                    "nodes": {
                        "type": "array",
                        "description": "The boxes in the diagram.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {
                                    "type": "string",
                                    "description": (
                                        "A short unique id for this node, used by the "
                                        "edges to refer to it (e.g. 'start', 'search')."
                                    ),
                                },
                                "text": {
                                    "type": "string",
                                    "description": "The label inside the node.",
                                },
                                "shape": {
                                    "type": "string",
                                    "enum": ["rectangle", "diamond", "ellipse"],
                                    "description": (
                                        "rectangle for a step, diamond for a decision, "
                                        "ellipse for a start/end."
                                    ),
                                    "default": "rectangle",
                                },
                                "row": {
                                    "type": "integer",
                                    "description": (
                                        "Vertical position, 0 for the top. Nodes in "
                                        "the same row sit side by side."
                                    ),
                                },
                                "col": {
                                    "type": "integer",
                                    "description": (
                                        "Horizontal position. Use different columns to "
                                        "place nodes side by side; negative columns "
                                        "are allowed."
                                    ),
                                },
                                "color": {
                                    "type": "string",
                                    "enum": list(VALID_COLORS),
                                    "description": "Fill colour of the node.",
                                },
                            },
                            "required": ["id", "text"],
                        },
                    },
                    "edges": {
                        "type": "array",
                        "description": "The arrows between nodes.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "from": {"type": "string", "description": "Node id to draw from."},
                                "to": {"type": "string", "description": "Node id to draw to."},
                                "label": {"type": "string", "description": "Optional text on the arrow."},
                                "style": {
                                    "type": "string",
                                    "enum": ["solid", "dashed"],
                                    "description": "Line style of the arrow.",
                                },
                                "double": {
                                    "type": "boolean",
                                    "description": "Draw arrows at both ends.",
                                },
                            },
                            "required": ["from", "to"],
                        },
                    },
                },
                "required": ["nodes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_claims",
            "description": (
                "Recompute the arithmetic behind figures you are about to state and "
                "check them against what you claimed. Each check needs the expression "
                "that produces the number (e.g. '(127.6 - 90.2) / 90.2 * 100') and the "
                "value you intend to publish (e.g. '41.6'). Use this for EVERY derived "
                "figure you are about to give - growth rates, percentages, totals, "
                "differences, ratios, sums, averages - and for any figure you computed "
                "mentally rather than reading it off a source. It returns a pass/mismatch "
                "verdict per figure so you can correct anything that does not add up. "
                "Do not present a derived number you have not run through this."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "checks": {
                        "type": "array",
                        "description": "The figures to recompute and check.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "expression": {
                                    "type": "string",
                                    "description": (
                                        "Arithmetic expression producing the figure, "
                                        "e.g. '(127.6 - 90.2) / 90.2 * 100'. Plain "
                                        "arithmetic only - numbers, + - * / // % **, "
                                        "parentheses, and functions like sqrt/log/abs."
                                    ),
                                },
                                "claimed": {
                                    "type": "string",
                                    "description": "The value you intend to publish.",
                                },
                            },
                            "required": ["expression", "claimed"],
                        },
                    },
                },
                "required": ["checks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_agent_task",
            "description": (
                "Delegate a task to a specialised background agent. The agent runs "
                "in the background while the user keeps chatting, reports its "
                "progress, and posts its result (with any files it produced) when "
                "it finishes.\n"
                "Pick the agent that fits the work:\n"
                "AGENTS:\n"
                "{AGENTS}\n"
                "Use start_agent_task when the task needs several tools, several "
                "sources, or a substantial deliverable - not just a single lookup. "
                "A specialist with its own budget and workspace will do it better "
                "and more thoroughly than you can in one turn, so prefer delegating "
                "when it fits. Do not duplicate the work yourself once delegated.\n"
                "If the work splits into more than one piece, call this tool once "
                "per piece in the same turn - the agents then run in parallel.\n"
                "After starting a task, reply with one short line naming the agent "
                "you started and saying results will be posted here."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "agent": {
                        "type": "string",
                        "enum": ["research", "analyze", "code", "explore"],
                        "description": "Which specialist agent should handle this task.",
                    },
                    "topic": {
                        "type": "string",
                        "description": (
                            "A precise, self-contained description of the task, "
                            "including the specific questions to answer, the "
                            "constraints, and what the deliverable should be."
                        ),
                    },
                },
                "required": ["agent", "topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tavily_search",
            "description": ("Fast ranked web search with clean LLM-ready "
                            "result text and relevance scores. Primary "
                            "search engine; no API key needed."),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "count": {"type": "integer",
                              "description": "Number of results (default 5, max 10)",
                              "default": 5},
                    "depth": {"type": "string",
                              "description": "'basic' or 'advanced'",
                              "default": "basic"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tavily_extract",
            "description": ("Read one public URL's main content quickly as "
                            "clean text, keyless."),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The full http(s) URL"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_keyword_suggestions",
            "description": ("Show the real search phrases people type around "
                            "a word or question. Use it to rephrase a search "
                            "when results are scattered or contradicting."),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "A word or phrase to expand"},
                    "limit": {"type": "integer",
                              "description": "Maximum suggestions (default 25, max 100)",
                              "default": 25},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_domain_rank",
            "description": ("Compare the worldwide popularity of up to 5 "
                            "websites (top one million domains). Use it as a "
                            "credibility signal when sources disagree."),
            "parameters": {
                "type": "object",
                "properties": {
                    "domains": {"type": "string",
                                "description": "Comma-separated domains, up to 5"},
                },
                "required": ["domains"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "research_bundle",
            "description": ("Search the web, read the top distinct pages, and "
                            "return one compact evidence dossier with cited "
                            "passages. Use it when an answer is spread across "
                            "several sources, when you need details from "
                            "multiple pages, or when a search leaves the data "
                            "scattered."),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "The research question"},
                    "count": {"type": "integer",
                              "description": "How many search results to consider (default 6, max 10)",
                              "default": 6},
                    "pages": {"type": "integer",
                              "description": "How many distinct pages to read in full (default 4, max 4)",
                              "default": 4},
                },
                "required": ["query"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# One evidence bundle instead of scattered snippets
# ---------------------------------------------------------------------------
# A search returns up to ten pages, each clipped at 3,000 characters, and
# the answer to a real question is usually split across three of them. The
# model used to get a pile of fragments and have to issue several more tool
# calls to piece them together - "the data is all over the places". This
# does that work in one bounded step: search, read the distinct top pages,
# rank their paragraphs against the actual question, and hand back a single
# dossier where every passage carries the number of the source it came from.

BUNDLE_MAX_PAGES = 4
BUNDLE_PASSAGES_PER_PAGE = 2
BUNDLE_PASSAGE_CHARS = 750
BUNDLE_TEXT_LIMIT = 9500


def _domain(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def _parse_search_results(text: str) -> list[dict]:
    """Turn web_search's Markdown blocks into (title, url, text) records."""
    out = []
    for block in re.split(r"(?=^### )", text or "", flags=re.M):
        if not block.startswith("### "):
            continue
        lines = block.splitlines()
        title = lines[0][4:].strip()
        url = lines[1].strip() if len(lines) > 1 else ""
        if not url.startswith("http"):
            continue
        body = "\n".join(lines[2:]).strip()
        out.append({"title": title, "url": url, "text": body})
    return out


def _passages(text: str) -> list[str]:
    """Readable paragraphs, long enough to carry a fact, short enough to cite."""
    parts = re.split(r"\n\s*\n|\n(?=[A-Z0-9#*\-])", text or "")
    return [p.strip() for p in parts
            if 55 <= len(p.strip()) <= 2600]


def _rank_passages(passages: list[tuple[int, str]], query: str) -> list[tuple[int, str, float]]:
    """IDF-weighted lexical relevance to the question (same test as topics.py)."""
    import topics

    q = set(topics.tokenize(query))
    docs = [topics.tokenize(p) for _n, p in passages]
    idf = topics._idf(docs)
    scored = []
    query_has_numbers = bool(re.search(r"\d", query))
    for (num, text), words in zip(passages, docs):
        if not words:
            continue
        overlap = sum(idf.get(w, 1.0) for w in q & set(words))
        score = overlap / (len(words) ** 0.5 + 1.0)
        if query_has_numbers and re.search(r"\d", text):
            score += 0.25
        scored.append((num, text, round(score, 3)))
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored


async def research_bundle(query: str, count: int = 6,
                          pages: int = BUNDLE_MAX_PAGES) -> str:
    """Search, read the top distinct pages, and return one cited evidence dossier."""
    query = (query or "").strip()
    if not query:
        return "Error: no research question given."
    count = min(max(int(count or 6), 2), 10)
    pages = min(max(int(pages or BUNDLE_MAX_PAGES), 1), BUNDLE_MAX_PAGES)
    key = f"{normalize_key(query)}|{count}|{pages}"
    cached = CACHES.get("research_bundle", key)
    if cached is not None:
        return cached

    found, engine = await search_both(query, count=count)
    if found.startswith("Error:") or found == "No results found." or engine == "none":
        return "No results found."
    results = _parse_search_results(found)
    if not results:
        return "No readable sources found for that question."

    # Pick distinct domains first: five pages from one site is one source,
    # not five pieces of evidence.
    chosen = []
    per_domain = {}
    for r in results:
        d = _domain(r["url"])
        if per_domain.get(d, 0) >= 2:
            continue
        chosen.append(r)
        per_domain[d] = per_domain.get(d, 0) + 1
        if len(chosen) >= pages:
            break

    # LangSearch highlights / full text are already query-relevant excerpts
    # with their source URL, so only open the pages whose search body is too
    # thin to cite. This avoids a second round trip (and spam/tag pages)
    # on most detector verifications.
    need_fetch = [i for i, r in enumerate(chosen)
                  if len((r.get("text") or "").strip()) < 220]
    fetched = await asyncio.gather(
        *(web_fetch(chosen[i]["url"]) for i in need_fetch),
        return_exceptions=True)
    pages_by_index = dict(zip(need_fetch, fetched))
    sources = []
    candidates = []
    failed = []
    for i, r in enumerate(chosen, start=1):
        title = r["title"] or r["url"]
        if (i - 1) not in pages_by_index:
            # Search highlights / full text were already rich enough.
            body = r["text"]
        else:
            page = pages_by_index[i - 1]
            if isinstance(page, Exception) or str(page).startswith("Error:"):
                failed.append(r["url"])
                body = r["text"]
            else:
                lines = str(page).splitlines()
                # Drop only the reader's own header lines, not the first
                # paragraph of the page.
                if lines and lines[0].startswith("# "):
                    lines = lines[1:]
                if lines and lines[0].strip().startswith("http"):
                    lines = lines[1:]
                body = "\n".join(lines)
                body = re.sub(r"^Description:.*\n", "", body)
                body = body.split("## Links on this page", 1)[0]
        sources.append((i, title, r["url"]))
        for para in _passages(body)[:40]:
            candidates.append((i, para))

    ranked = _rank_passages(candidates, query) if candidates else []
    # Two strongest passages per source, then ordered by relevance.
    kept = []
    counts = {}
    for num, text, score in ranked:
        if counts.get(num, 0) >= BUNDLE_PASSAGES_PER_PAGE:
            continue
        counts[num] = counts.get(num, 0) + 1
        kept.append((num, text[:BUNDLE_PASSAGE_CHARS].rstrip(), score))

    out = [f"# Evidence bundle: {query}", "", "Sources:"]
    for num, title, url in sources:
        out.append(f"[{num}] {title} - {url}")
    out.append("")
    out.append("Most relevant passages (each tagged with its source):")
    total = 0
    for num, text, _score in kept:
        addition = f"[{num}] {text}\n"
        if total + len(addition) > BUNDLE_TEXT_LIMIT:
            break
        out.append(addition)
        total += len(addition)
    if failed:
        out.append(f"Note: {len(failed)} page(s) could not be opened; "
                   "their search text is used above instead.")
    out.append("")
    out.append("Answer from these passages, name the source number for "
               "specific claims, and say so if the sources disagree.")

    out.append(f"Search engine: {engine}")
    result = "\n".join(out).strip()
    CACHES.put("research_bundle", key, result)
    return result


def build_tool_list() -> list:
    """Assemble the full tool list, filling in the agent catalogue.

    Kept as a function (rather than a module constant) so the catalogue can be
    built from the registry without a circular import.
    """
    from agents import AGENTS, agent_catalogue  # local import avoids a cycle

    delegation = next(t for t in TOOLS if t["function"]["name"] == "start_agent_task")
    fn = delegation["function"]
    fn["description"] = fn["description"].replace("{AGENTS}", agent_catalogue())
    fn["parameters"]["properties"]["agent"]["enum"] = list(AGENTS)
    return TOOLS


# Jobs must not spawn further jobs.
JOB_TOOLS = [t for t in TOOLS if t["function"]["name"] != "start_agent_task"]
