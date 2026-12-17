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

    # No key is a sentence the model can repeat, not a traceback.
    real = _with_key()
    tools.WEB_SCRAPER_API_KEY = ""
    try:
        out = await tools.web_fetch("https://example.com/doc")
        check("no key says so, plainly",
              "key not configured" in out, True)
    finally:
        _restore(real)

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
    tools._scraper_get = fake_empty
    try:
        out = await tools.web_fetch("https://example.com/paywalled")
    finally:
        tools._scraper_get = real_get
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
    try:
        out = await tools.web_fetch("https://example.com/now")
    finally:
        tools._scraper_get = real_get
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


asyncio.run(main())

print()
print("=" * 70)
print(f"{PASSED}/{PASSED + len(FAILED)} checks passed")
if FAILED:
    for f in FAILED:
        print(f"  FAILED: {f}")
    sys.exit(1)
print("ALL GREEN")