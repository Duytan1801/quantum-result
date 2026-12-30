"""Factual-error repair: claim ledger, self-repair, grounding, soft delivery.

Offline only: every monitor / search / verifier call is faked, so no test
ever writes the live database or spends an API call.
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import factcheck  # noqa: E402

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


def main():
    print("=" * 70)
    print("prefilter and verdict parsing")
    print("=" * 70)
    check("backchannel skipped",
          factcheck.monitor_needed("ok =))))"), False)
    check("URL-only skipped",
          factcheck.monitor_needed("https://youtube.com/shorts/abc"), False)
    check("direct call to Lain skipped",
          factcheck.monitor_needed("lain, what is the capital of France"), False)
    check("factual assertion passes",
          factcheck.monitor_needed("vietnam là đất nước to nhất châu á"), True)
    check("numeric assertion passes",
          factcheck.monitor_needed("bank interest is 7% minus opportunity cost"), True)

    v = factcheck.parse_verdict(
        "incorrect_fact | largest country in Asia | Russia, about 17 million km2")
    check("verdict status", v.status, "incorrect_fact")
    check("canonical claim", v.claim, "largest country in Asia")
    check("truth extracted", "Russia" in v.truth, True)
    check("malformed verdict is safe off_topic",
          factcheck.parse_verdict("maybe something is wrong").status, "off_topic")
    check("off_topic is not actionable",
          factcheck.parse_verdict("off_topic | - | -").actionable, False)
    check("claim similarity merges surface variants",
          factcheck.same_claim("largest country in Asia", "biggest country Asia"),
          True)
    check("different numbers do not merge",
          factcheck.same_claim("population 99 million", "population 102 million"),
          False)

    print()
    print("=" * 70)
    print("claim ledger: per-claim, no global budget")
    print("=" * 70)
    now = time.time()
    led = factcheck.Ledger()
    c1 = led.observe(
        factcheck.Verdict("incorrect_fact", "largest country in Asia", "Russia"),
        now=now)
    check_true("high-impact error fires at tau=1", c1 is not None)
    c1.source_url = "https://example.org/asia-area"
    led.queue(c1)
    check("typing holds the floor",
          led.release(now=now + 60, last_human=now, typing=1), None)
    check("20s open-floor gap is required",
          led.release(now=now + 10, last_human=now), None)
    check("fast chat holds the floor",
          led.release(now=now + 60, last_human=now, chat_rate=1.2), None)
    got = led.release(now=now + 60, last_human=now, chat_rate=0.2)
    check("released when floor is open", got, c1)
    check("correction counter", led.stats["corrections"], 1)

    # A second, distinct error in the SAME conversation still gets through:
    # no global "1 per conversation" cap.
    c2 = led.observe(
        factcheck.Verdict("incorrect_fact", "Vietnam legal marriage age",
                          "men 20, women 18"), now=now + 90)
    check_true("a distinct second error is not blocked by the first", c2 is not None)
    check("two distinct claims corrected", led.stats["claims_opened"], 2)

    # Repeated mentions of one unresolved claim do not multiply messages.
    led2 = factcheck.Ledger()
    a = led2.observe(factcheck.Verdict("incorrect_fact", "NP complete",
                                       "in NP and NP-hard"), now=now)
    check("normal claim waits for tau=2", a, None)
    b = led2.observe(factcheck.Verdict("incorrect_fact", "NP complete",
                                       "in NP and NP-hard"), now=now + 10)
    check_true("fires on second turn", b is not None)
    led2.unverified(b)
    check("unverified claim enters cooldown, no repeat lookup",
          led2.observe(factcheck.Verdict("incorrect_fact", "NP complete",
                                         "in NP and NP-hard"), now=now + 20),
          None)

    # Self-repair: correct value in recent human turns closes the claim.
    led3 = factcheck.Ledger()
    closed = led3.observe(
        factcheck.Verdict("incorrect_fact", "largest country in Asia", "Russia"),
        now=now, recent_human=[("Lain", "actually Russia is the biggest", now)])
    check("self-repair suppresses the correction", closed, None)
    check("self-repair counted", led3.stats["self_repairs"], 1)

    # Self-repair right before release cancels a queued correction.
    led4 = factcheck.Ledger()
    q = led4.observe(
        factcheck.Verdict("incorrect_fact", "largest country in Asia", "Russia"),
        now=now)
    q.source_url = "https://example.org/asia-area"
    led4.queue(q)
    check("late self-repair cancels queued correction",
          led4.release(now=now + 60, last_human=now,
                       recent_human=[("Lain", "it's Russia actually", now + 30)]),
          None)
    check("and no correction was sent", led4.stats["corrections"], 0)

    # Newer pending claim replaces a stale one (one pending slot).
    led5 = factcheck.Ledger()
    x = factcheck.Claim("first claim", "truth 1")
    x.source_url = "https://example.org/1"
    x.last_seen = now - 500
    y = factcheck.Claim("second claim", "truth 2")
    y.source_url = "https://example.org/2"
    y.last_seen = now
    led5.queue(x)
    led5.queue(y)
    check("only one pending correction", led5.pending, y)
    check("stale pending counted", led5.stats["stale_dropped"], 1)

    print()
    print("=" * 70)
    print("grounded verification (recorded real-room cases)")
    print("=" * 70)

    bundle_yes = (
        "# Evidence bundle: vietnam là đất nước to nhất châu á Russia\n\n"
        "Sources:\n[1] Russia's area vs Vietnam - https://georank.org/size/russia/vietnam\n"
        "[2] Tổng quan - https://vi.wikivoyage.org/wiki/Vi%E1%BB%87t_Nam\n\n"
        "Most relevant passages (each tagged with its source):\n"
        "[1] Nga (phần nằm ở châu Á): khoảng 17.098.242 km2, là quốc gia lớn nhất "
        "châu Á và thế giới.\n")
    bundle_no = (
        "# Evidence bundle: HBO Asia\n\nSources:\n"
        "[1] HBO Asia - https://en.wikipedia.org/wiki/HBO_Asia\n\n"
        "Most relevant passages:\n[1] HBO Asia is a television network.\n")

    async def check_verifier():
        async def yes_complete(messages):
            return "YES | [1] | Russia is the largest country in Asia."

        async def no_complete(messages):
            return "NO | - | The dossier only mentions the topic."

        c = factcheck.Claim("largest country in Asia", "Russia")
        ok = await factcheck.verify(
            c, bundle_fn=lambda _q: asyncio.sleep(0, result=bundle_yes),
            complete_fn=yes_complete)
        check("real error with cited source is verified", ok, True)
        check("source URL resolved from [1]", c.source_url,
              "https://georank.org/size/russia/vietnam")
        c2 = factcheck.Claim("HBO Asian series", "It is not an HBO Asian series")
        ok2 = await factcheck.verify(
            c2, bundle_fn=lambda _q: asyncio.sleep(0, result=bundle_no),
            complete_fn=no_complete)
        check("unsupported correction is rejected", ok2, False)
        check("rejected claim has no source", c2.source_url, "")

        async def wrong_tag(messages):
            return "YES | [9] | hallucinated source"

        c3 = factcheck.Claim("x", "y")
        ok3 = await factcheck.verify(
            c3, bundle_fn=lambda _q: asyncio.sleep(0, result=bundle_yes),
            complete_fn=wrong_tag)
        check("unresolvable source tag is rejected", ok3, False)

    asyncio.run(check_verifier())

    print()
    print("=" * 70)
    print("soft, source-attributed delivery")
    print("=" * 70)
    c = factcheck.Claim("largest country in Asia", "Russia, about 17 million km2")
    c.source_title = "georank.org"
    line = factcheck.correction_line(c)
    check_true("no blame / no 'actually'",
               factcheck.is_acceptable_tone(line) and "actually" not in line.lower())
    check_true("cites the source", "georank.org" in line)
    check_true("bounded length", len(line) <= 280)
    check("blunt phrasing fails the tone guard",
          factcheck.is_acceptable_tone("no, not even close, you're wrong"), False)
    check("raw Discord mention fails the tone guard",
          factcheck.is_acceptable_tone("<@1499211380052721684> is wrong"), False)


main()

print()
print("=" * 70)
print(f"{PASSED}/{PASSED + len(FAILED)} checks passed")
if FAILED:
    for f in FAILED:
        print(f"  FAILED: {f}")
    sys.exit(1)
print("ALL GREEN")
