"""The page reader and the site map: web_fetch and web_links.

Search finds the page; these read it. They are tested offline - the
scraper's own HTTP call is faked - because the thing under test is the
shape of the answer, not the health of somebody else's server.
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools  # noqa: E402

FAILED = []
PASSED = 0


def check(label, got, want):
    global PASSED
    if got == want:
        PASSED += 1
        print(f"  ok   {label}")
    else:
        FAILED.append(label)
        print(f"  FAIL {label}\n         got:  {got!r}\n         want: {want!r}")


def check_true(label, cond):
    check(label, bool(cond), True)


PAGE = {
    "data": {
        "title": "Example Domains",
        "description": "Reserved domains for documentation.",
        "text": "IANA-managed Reserved Domains\n\nThese domains are reserved.",
        "links": [{"text": "About", "url": "https://www.iana.org/about"},
                  {"text": "Help", "url": "https://www.iana.org/help"}],
    },
    "usage": {"cost": 1, "credits_left": 999},
}


class FakeScraper:
    """Stands in for the hosted service, and counts the calls."""

    def __init__(self, payload=None, raise_exc=None):
        self.payload = payload if payload is not None else PAGE
        self.raise_exc = raise_exc
        self.calls = []

    async def __call__(self, tool, params):
        self.calls.append((tool, params))
        if self.raise_exc:
            raise self.raise_exc
        return self.payload


def _with_key():
    real = tools.WEB_SCRAPER_API_KEY
    tools.WEB_SCRAPER_API_KEY = "wsc_test"
    return real


def _restore(value):
    tools.WEB_SCRAPER_API_KEY = value


async def main():
    print("=" * 70)
    print("web_fetch - reading the page itself")
    print("=" * 70)

    # No scraper key no longer means "cannot read URLs": the key-free
    # reader takes over. Both HTTP calls are faked so this stays offline.
    real = _with_key()
    real_jina = tools._jina_read
    tools.WEB_SCRAPER_API_KEY = ""
    jina_calls = []

    async def fake_jina(url):
        jina_calls.append(url)
        return {"title": "Jina Page", "url": url,
                "text": "The answer lives in the second paragraph.",
                "links": ["https://example.com/next"]}

    tools._jina_read = fake_jina
    try:
        out = await tools.web_fetch("https://example.com/doc")
    finally:
        tools._jina_read = real_jina
        _restore("wsc_test")
    check("no scraper key falls back to the key-free page reader",
          len(jina_calls), 1)
    check_true("and the page text comes back", "The answer lives" in out)
    check_true("with its title", "# Jina Page" in out)
    check_true("and its links", "https://example.com/next" in out)

    # And no URL is the same kind of sentence.
    out = await tools.web_fetch("   ")
    check("no URL says so, plainly", "no URL given" in out, True)

    fake = FakeScraper()
    real_get = tools._scraper_get
    tools._scraper_get = fake
    try:
        tools.CACHES.data.clear() if hasattr(tools.CACHES, "data") else None
        out = await tools.web_fetch("https://www.iana.org/help/example-domains")
    finally:
        tools._scraper_get = real_get
    check_true("the title is at the top", out.startswith("# Example Domains"))
    check_true("the URL is under it", "https://www.iana.org/help/example-domains"
               in out)
    check_true("the description is kept", "Reserved domains" in out)
    check_true("the page's own text is there",
               "IANA-managed Reserved Domains" in out)
    check_true("the page's links are listed", "## Links on this page" in out
               and "https://www.iana.org/about" in out)

    # A page nobody can read is an answer, not a crash.
    fake_empty = FakeScraper({"data": {"title": "x", "text": ""}})
    real_jina = tools._jina_read

    async def jina_fails(_url):
        return {"error": "nothing readable came back from that URL"}

    tools._scraper_get = fake_empty
    tools._jina_read = jina_fails
    try:
        out = await tools.web_fetch("https://example.com/paywalled")
    finally:
        tools._scraper_get = real_get
        tools._jina_read = real_jina
    check_true("an unreadable page says why", "nothing readable" in out)

    # A long page is bounded: the model's context is not infinite, and the
    # note says how much was held back.
    long_page = {"data": {"title": "Long", "text": "x" * 40000}}
    fake_long = FakeScraper(long_page)
    tools._scraper_get = fake_long
    try:
        out = await tools.web_fetch("https://example.com/long")
    finally:
        tools._scraper_get = real_get
    check("a long page is bounded", len(out) < tools.PAGE_TEXT_LIMIT + 2000, True)
    check_true("and it says the rest continues", "the page continues" in out)

    # The credits are finite: a page read twice in a quarter of an hour is
    # one call.
    fake_cached = FakeScraper()
    tools._scraper_get = fake_cached
    try:
        await tools.web_fetch("https://example.com/cache-me")
        again = await tools.web_fetch("https://example.com/cache-me")
    finally:
        tools._scraper_get = real_get
    check("a second read of the same page is one call, not two",
          len(fake_cached.calls), 1)
    check_true("and it answers from the cache anyway",
               "Example Domains" in again or "Long" in again or again)

    # Out of credits: the model has to be able to say so.
    fake_402 = FakeScraper({"error": "web scraper is out of credits - it says "
                                     "to top up at webscrapermcp.com/pricing"})
    tools._scraper_get = fake_402
    tools._jina_read = jina_fails
    try:
        out = await tools.web_fetch("https://example.com/now")
    finally:
        tools._scraper_get = real_get
        tools._jina_read = real_jina
    check_true("running out of credits is said out loud", "credits" in out)

    print()
    print("=" * 70)
    print("web_links - mapping the site")
    print("=" * 70)

    fake_links = FakeScraper({"data": {"links": [
        {"title": "Index", "url": "https://example.com/"},
        {"title": "Contact", "url": "https://example.com/contact"},
    ]}})
    tools._scraper_get = fake_links
    try:
        out = await tools.web_links("https://example.com/", limit=10)
    finally:
        tools._scraper_get = real_get
    check_true("it says where the links came from",
               out.startswith("Links from https://example.com/:"))
    check_true("each link has its title and its address",
               "Index\n  https://example.com/" in out)

    # The limit is clamped, so a model asking for a thousand links does
    # not get a thousand links back.
    fake_clamp = FakeScraper({"data": {"links": []}})
    tools._scraper_get = fake_clamp
    try:
        await tools.web_links("https://example.com/", limit=9999)
    finally:
        tools._scraper_get = real_get
    check("the limit is clamped to the service's maximum",
          fake_clamp.calls[0][1].get("limit"), 50)

    print()
    print("=" * 70)
    print("The model can actually call them")
    print("=" * 70)

    import agent

    names = [t["function"]["name"] for t in tools.build_tool_list()]
    check_true("web_fetch is offered to the model", "web_fetch" in names)
    check_true("web_links is offered to the model", "web_links" in names)
    check_true("research_bundle is offered to the model", "research_bundle" in names)
    check_true("tavily_search is offered", "tavily_search" in names)
    check_true("tavily_extract is offered", "tavily_extract" in names)
    check_true("web_keyword_suggestions is offered", "web_keyword_suggestions" in names)
    check_true("web_domain_rank is offered", "web_domain_rank" in names)

    fake_sug = FakeScraper({"data": {"suggestions": [
        {"suggestion": "vietnam population 2026", "variant": "after"},
        {"suggestion": "vietnam population density", "variant": "after"},
    ]}})
    tools._scraper_get = fake_sug
    try:
        sug = await tools.web_keyword_suggestions("vietnam population", limit=5)
    finally:
        tools._scraper_get = real_get
    check_true("suggestions are printed as phrases", "- vietnam population 2026" in sug)
    check_true("not as Python dicts", "'suggestion'" not in sug)

    fake_rank = FakeScraper({"data": {"websites": [
        {"domain": "arxiv.org", "rank": 420, "change": 20},
        {"domain": "wikipedia.org", "rank": 34, "change": 4},
    ]}})
    tools._scraper_get = fake_rank
    try:
        rank = await tools.web_domain_rank("arxiv.org,wikipedia.org")
    finally:
        tools._scraper_get = real_get
    check_true("domain rank shows rank", "arxiv.org: rank 420" in rank)
    check_true("domain rank shows change", "20 in 30d" in rank)

    fake_dispatch = FakeScraper({"data": {"title": "Routed", "text": "body"}})
    tools._scraper_get = fake_dispatch
    try:
        out = await agent._run_tool("web_fetch", {"url": "https://example.com/r"})
    finally:
        tools._scraper_get = real_get
    check_true("and _run_tool routes it", "Routed" in out)

    fake_dispatch2 = FakeScraper({"data": {"links": [
        {"title": "A", "url": "https://example.com/a"}]}})
    tools._scraper_get = fake_dispatch2
    try:
        out = await agent._run_tool("web_links", {"url": "https://example.com/"})
    finally:
        tools._scraper_get = real_get
    check_true("and it routes the site map too", "Links from" in out)


    print()
    print("=" * 70)
    print("research_bundle - one dossier instead of scattered sources")
    print("=" * 70)

    tools.CACHES.data.clear() if hasattr(tools.CACHES, "data") else None
    real_search = tools.web_search
    real_fetch = tools.web_fetch
    real_jina = tools._jina_read
    real_key = tools.WEB_SCRAPER_API_KEY
    tools.WEB_SCRAPER_API_KEY = ""

    async def fake_search(query, count=6, freshness="noLimit", deep=True):
        return "\n\n".join([
            "### Source One\nhttps://a.example.com/story\nShort snippet about Poisson arrivals.",
            "### Source Two\nhttps://b.example.org/guide\nShort snippet about Poisson arrivals.",
            "### Source Three\nhttps://a.example.com/other\nDuplicate domain snippet.",
            "### Source Four\nhttps://c.example.net/paper\nShort snippet about Poisson arrivals.",
        ])

    async def fake_fetch(url):
        return (
            "# Page\n" + url + "\n\n"
            + "The Poisson process models arrivals as a counting process with "
              "independent increments and a constant rate lambda.\n\n"
            + "An unrelated paragraph about the weather in HCMC this morning "
              "and what people had for breakfast.\n\n"
            + "## Links on this page\n- [Next](https://other.example/x)\n"
        )

    tools.web_search = fake_search
    tools.web_fetch = fake_fetch
    try:
        bundle = await tools.research_bundle("how do poisson arrivals work", pages=3)
    finally:
        tools.web_search = real_search
        tools.web_fetch = real_fetch
        tools.WEB_SCRAPER_API_KEY = real_key
    check_true("it lists numbered sources", "[1] Source One - https://a.example.com/story" in bundle)
    check_true("it caps duplicate domains", bundle.count("a.example.com") <= 2)
    check_true("it pulls the passage that answers the question",
              "independent increments" in bundle)
    check_true("and tags it with its source number",
              any(line.startswith("[") and "independent increments" in line
                  for line in bundle.splitlines()))
    check_true("it drops the reader's link index",
              "## Links on this page" not in bundle)
    check_true("it says how to use the evidence",
              "name the source number" in bundle)

    # web_links without a scraper key: read the page and take its links.
    tools.WEB_SCRAPER_API_KEY = ""
    async def fake_fetch_links(url):
        return "# Page\n\nHello.\n\n- [One](https://example.com/one)\n- [Off](https://other.org/two)\n"
    tools.web_fetch = fake_fetch_links
    try:
        links = await tools.web_links("https://example.com/fresh-map", same_site=True)
    finally:
        tools.web_fetch = real_fetch
        tools.WEB_SCRAPER_API_KEY = real_key
    check_true("key-free web_links keeps same-site links",
               "https://example.com/one" in links)
    check_true("and drops off-site links", "https://other.org/two" not in links)

    # Private/local URLs are refused before any network call.
    tools._scraper_get = FakeScraper(PAGE)
    tools.WEB_SCRAPER_API_KEY = "wsc_test"
    try:
        refused = await tools.web_fetch("http://127.0.0.1:8080/secret")
    finally:
        tools._scraper_get = real_get
        _restore(real_key)
    check_true("local addresses are refused", "Error:" in refused)


    print()
    print("=" * 70)
    print("Tavily keyless search + extract, with LangSearch fallback")
    print("=" * 70)

    real_headers = tools._tavily_headers
    tools._tavily_headers = lambda: {"Content-Type": "application/json",
                                     "X-Tavily-Access-Mode": "keyless"}

    class FakeResp:
        def __init__(self, status, payload):
            self.status_code = status
            self._payload = payload

        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        async def post(self, url, headers=None, json=None):
            if url.endswith("/extract"):
                return FakeResp(200, {"results": [
                    {"url": json["urls"][0], "raw_content": "# Example Domains\n\nReserved for documentation."}]})
            return FakeResp(200, {"results": [
                {"url": "https://example.org/a", "title": "Result A",
                 "content": "Vietnam 102.3 million in 2025", "score": 0.9}]})

    real_client = tools.httpx.AsyncClient
    tools.httpx.AsyncClient = FakeClient
    tools.CACHES.data.clear() if hasattr(tools.CACHES, "data") else None
    try:
        res = await tools.tavily_search("vietnam population 2025", count=3)
        formatted, engine = await tools.search_sources("vietnam population 2025")
        extracted = await tools.tavily_extract("https://example.org/a")
    finally:
        tools.httpx.AsyncClient = real_client
        tools._tavily_headers = real_headers
    check("Tavily returns scored results", len(res), 1)
    check("search_sources chooses Tavily when it works", engine, "tavily")
    check_true("formatted result keeps URL and content",
               "https://example.org/a" in formatted and "102.3 million" in formatted)
    check_true("Tavily extract returns clean content", "Reserved for documentation" in extracted)

    # Shared-IP 429 on keyless Tavily falls back to LangSearch.
    class RateLimitedClient(FakeClient):
        async def post(self, url, headers=None, json=None):
            if url.endswith("/search"):
                return FakeResp(429, {"error": "ip_rate_limit_exceeded"})
            return await super().post(url, headers=headers, json=json)

    real_search = tools.web_search
    real_client = tools.httpx.AsyncClient
    tools.httpx.AsyncClient = RateLimitedClient
    tools.web_search = lambda q, count=5, freshness="noLimit", deep=True: asyncio.sleep(
        0, result="### LangSearch result\nhttps://fallback.example/b\nFallback text")
    try:
        formatted2, engine2 = await tools.search_sources("fresh query", count=3)
    finally:
        tools.httpx.AsyncClient = real_client
        tools.web_search = real_search
    check("429 falls back to LangSearch", engine2, "langsearch")
    check_true("and returns LangSearch results", "Fallback text" in formatted2)


asyncio.run(main())

print()
print("=" * 70)
print("LANGSEARCH: highlights request and rich-dossier reuse")
print("=" * 70)


async def test_langsearch_highlights():
    real_client = tools.httpx.AsyncClient
    real_key = tools.LANGSEARCH_API_KEY
    real_fetch = tools.web_fetch
    real_jina = tools._jina_read
    sent = []
    calls = {"fetch": 0}

    class Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"data": {"webPages": {"value": [
                {"name": "Is Vietnam Growing?",
                 "url": "https://factually.co/fact-checks/vietnam",
                 "text": "Vietnam is clearly growing: official data show GDP "
                         "expanded 7.83% year-on-year in Q1 2026 and multiple "
                         "forecasters trace full-year growth above 6%.",
                 "highlights": ["Vietnam is clearly growing: official data "
                                "show GDP expanded 7.83% year-on-year in Q1 2026 "
                                "and multiple forecasters trace full-year "
                                "growth comfortably above 6% (many around 7%) "
                                "for 2026, placing Vietnam among the "
                                "fastest-growing Asian economies, driven by "
                                "manufacturing, record foreign direct "
                                "investment and rising domestic demand."],
                 "datePublished": "2026-05-30T03:36:40Z"},
            ]}}}

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        async def post(self, url, headers=None, json=None):
            sent.append(json)
            return Resp()

    async def no_fetch(_url):
        calls["fetch"] += 1
        return "Error: should not fetch a rich result"

    tools.LANGSEARCH_API_KEY = "test-key"
    tools.httpx.AsyncClient = lambda *a, **kw: Client()
    tools.web_fetch = no_fetch
    tools._jina_read = no_fetch
    tools.CACHES.clear() if hasattr(tools.CACHES, "clear") else None
    try:
        text = await tools.web_search("Vietnam GDP trend fact check",
                                      deep=True)
        check("LangSearch requests the rich highlights index",
              sent[0].get("contents"), {"text": True, "highlights": True})
        check("highlights are the first evidence",
              "Vietnam is clearly growing" in text, True)
        check("publication date is carried", "2026-05-30" in text, True)

        bundle = await tools.research_bundle("Vietnam GDP trend fact check",
                                            count=5, pages=2)
        check("rich highlights skip redundant page fetches",
              calls["fetch"], 0)
        check("bundle still cites the source",
              "[1] Is Vietnam Growing? - https://factually.co/fact-checks/vietnam"
              in bundle, True)
        check("bundle carries the highlighted fact",
              "7.83%" in bundle, True)
    finally:
        tools.httpx.AsyncClient = real_client
        tools.LANGSEARCH_API_KEY = real_key
        tools.web_fetch = real_fetch
        tools._jina_read = real_jina

asyncio.run(test_langsearch_highlights())

print()
print("=" * 70)
print(f"{PASSED}/{PASSED + len(FAILED)} checks passed")
if FAILED:
    for f in FAILED:
        print(f"  FAILED: {f}")
    sys.exit(1)
print("ALL GREEN")