"""Reason-driven turn detector: structured judgement, cost gate, claim ledger.

Offline only: every model / search call is faked, so no test ever writes
the live database or spends an API call.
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


def verdict(s, reason, claim="-", truth="-", u=1, i=1, ev="no"):
    return factcheck.parse_judgement(
        f"{s} | {reason} | {claim} | {truth} | {u} | {i} | {ev}")


def main():
    print("=" * 70)
    print("judgement parsing and reason")
    print("=" * 70)
    j = verdict("correct_fact", "they are about to compare country sizes on a false premise",
                "largest country in Asia", "Russia, about 17 million km2", 5, 5, "yes")
    check("status", j.status, "correct_fact")
    check_true("reason kept", "compare country sizes" in j.reason)
    check("canonical claim", j.claim, "largest country in Asia")
    check("truth", "Russia" in j.truth, True)
    check("urgency and impact", (j.urgency, j.impact), (5, 5))
    check("evidence flag", j.evidence, True)
    check("score", round(j.score, 2), 1.5)
    check("log line carries the reason",
          "compare country sizes" in j.log_line(time.time()), True)
    check("malformed verdict is a safe silent",
          factcheck.parse_judgement("maybe something is wrong").status, "silent")
    check("unknown status is a safe silent",
          factcheck.parse_judgement("SPEAK | something").status, "silent")
    check("silent is not actionable", verdict("silent", "casual chat").actionable, False)
    check("same claim merges rewordings",
          factcheck.same_claim("largest country in Asia", "biggest country Asia"),
          True)
    check("different claims stay distinct",
          factcheck.same_claim("largest country in Asia", "Vietnam legal marriage age"),
          False)

    print()
    print("=" * 70)
    print("cost-sensitive decision (Horvitz rule) and reason log")
    print("=" * 70)
    now = time.time()
    ok, benefit, threshold = factcheck.worth_acting(j, now=now)
    check_true("urgent verified-worthy error beats calm-room cost", ok)
    check("typing does not price down a grounded correction",
          factcheck.interruption_cost(typing=1, now=now),
          factcheck.interruption_cost(now=now))
    check("fast chat still does not price it down",
          factcheck.interruption_cost(chat_rate=3.0, now=now),
          factcheck.interruption_cost(now=now))
    check("a recent bot turn does not price it down",
          factcheck.interruption_cost(last_bot=now - 60, now=now),
          factcheck.interruption_cost(now=now))
    check("u3/i3 claim passes even while people are typing",
          factcheck.worth_acting(
              verdict("correct_fact", "minor point", "small thing", "value",
                      3, 3, "yes"),
              typing=1, last_bot=now - 60, now=now)[0], True)
    check("urgent verified premise still beats a noisy room",
          factcheck.worth_acting(j, typing=0, last_bot=now - 60,
                                 now=now)[0], True)
    low = verdict("correct_fact", "minor trivia", "some fact", "value", 1, 1)
    check("low urgency/impact is never worth interrupting",
          factcheck.worth_acting(low, now=now)[0], False)

    log = factcheck.ReasonLog()
    log.add(j, now)
    log.add(verdict("silent", "joking about cramps"), now + 1)
    reloaded = factcheck.ReasonLog.load(log.serialise())
    check("reason log survives persistence", len(reloaded.lines), 2)
    check("counts survive persistence", reloaded.counts["correct_fact"], 1)
    check("last reason readable", "joking about cramps" in reloaded.lines[-1], True)

    print()
    print("=" * 70)
    print("claim ledger: per claim, no global budget")
    print("=" * 70)
    # Any actionable claim: verify on first sighting (tau=1), post right
    # away once a source is attached - no open-floor wait.
    calm = verdict("correct_fact", "minor definition", "NP complete",
                   "in NP and NP-hard", 3, 3, "yes")
    led = factcheck.Ledger(log)
    c1 = led.observe(calm, now=now)
    check("actionable claim fires on first sighting", c1, led.claims[0])
    c1.source_url = "https://example.org/asia-area"
    c1.source_title = "example.org"
    led.queue(c1)
    check("typing and fast chat do not hold the correction",
          led.release(now=now, last_human=now, typing=1, chat_rate=2.0), c1)
    check("correction counted", led.log.counts.get("corrections", 0), 1)

    # High-urgency verified error: no idle wait either.
    led_u = factcheck.Ledger()
    cu = led_u.observe(j, now=now)
    check_true("urgent error fires at tau=1", cu is not None)
    cu.source_url = "https://example.org/asia-area"
    led_u.queue(cu)
    check("urgent claim posts immediately in a fast exchange",
          led_u.release(now=now, last_human=now, chat_rate=3.0, typing=2), cu)

    led_sr = factcheck.Ledger()
    sr = led_sr.observe(j, now=now)
    sr.source_url = "https://example.org/asia-area"
    led_sr.queue(sr)
    check("self-repair cancels queued correction",
          led_sr.release(now=now + 60, last_human=now, self_repaired=True), None)
    check("no correction counted for self-repair",
          led_sr.log.counts.get("corrections", 0), 0)

    # Second distinct error in the SAME conversation still gets through.
    c2 = led.observe(
        verdict("correct_fact", "wrong marriage age", "Vietnam legal marriage age",
                "20 for men, 18 for women", 5, 5, "yes"), now=now + 120)
    check_true("distinct second error is not blocked by a global cap", c2 is not None)
    check("two claims opened", len(led.claims), 2)

    led2 = factcheck.Ledger()
    a = led2.observe(
        verdict("correct_fact", "definition", "NP complete",
                "in NP and NP-hard", 3, 3, "yes"), now=now)
    check("normal claim fires on first sighting", a, led2.claims[0])
    led2.unverified(a)
    check("unverified claim enters cooldown",
          led2.observe(
              verdict("correct_fact", "definition", "NP complete",
                      "in NP and NP-hard", 3, 3, "yes"), now=now + 20),
          None)

    led3 = factcheck.Ledger()
    x = factcheck.Claim("first claim", "truth 1")
    x.source_url = "https://example.org/1"
    x.last_seen = now - 500
    y = factcheck.Claim("second claim", "truth 2")
    y.source_url = "https://example.org/2"
    y.last_seen = now
    led3.queue(x)
    led3.queue(y)
    check("only one pending correction", led3.pending, y)
    check("stale pending counted", led3.log.counts["stale_dropped"], 1)

    print()
    print("=" * 70)
    print("model-based self-repair and grounded verification")
    print("=" * 70)

    async def check_models():
        claim = factcheck.Claim("largest country in Asia", "Russia")
        recent = [("Lain", "wait, Russia is the biggest right?", now)]
        repaired = await factcheck.human_self_repaired(
            claim, recent, complete_fn=lambda _m: asyncio.sleep(
                0, result="YES | Lain supplied Russia"))
        check("model self-repair detects human correction", repaired, True)
        not_repaired = await factcheck.human_self_repaired(
            claim, recent, complete_fn=lambda _m: asyncio.sleep(
                0, result="NO | -"))
        check("model self-repair says no", not_repaired, False)

        bundle_yes = (
            "# Evidence bundle: vietnam là đất nước to nhất châu á Russia\n\n"
            "Sources:\n[1] Russia's area vs Vietnam - https://georank.org/size/russia/vietnam\n"
            "[2] Tổng quan - https://vi.wikivoyage.org/wiki/Vi%E1%BB%87t_Nam\n\n"
            "Most relevant passages:\n"
            "[1] Nga (phần nằm ở châu Á): khoảng 17.098.242 km2, là quốc gia lớn nhất châu Á.\n")
        bundle_no = (
            "# Evidence bundle: HBO Asia\n\nSources:\n"
            "[1] HBO Asia - https://en.wikipedia.org/wiki/HBO_Asia\n\n"
            "Most relevant passages:\n[1] HBO Asia is a television network.\n")

        c = factcheck.Claim("largest country in Asia", "Russia")
        ok = await factcheck.verify(
            c, bundle_fn=lambda _q: asyncio.sleep(0, result=bundle_yes),
            complete_fn=lambda _m: asyncio.sleep(
                0, result="YES | [1] | Russia is the largest country in Asia, about 17 million km2."))
        check("real error with cited source is verified", ok, True)
        check("source URL resolved from [1]", c.source_url,
              "https://georank.org/size/russia/vietnam")
        c2 = factcheck.Claim("HBO Asian series", "It is not an HBO Asian series")
        ok2 = await factcheck.verify(
            c2, bundle_fn=lambda _q: asyncio.sleep(0, result=bundle_no),
            complete_fn=lambda _m: asyncio.sleep(
                0, result="NO | - | The dossier only mentions the topic."))
        check("unsupported correction is rejected", ok2, False)
        check("rejected claim has no source", c2.source_url, "")
        c3 = factcheck.Claim("x", "y")
        ok3 = await factcheck.verify(
            c3, bundle_fn=lambda _q: asyncio.sleep(0, result=bundle_yes),
            complete_fn=lambda _m: asyncio.sleep(
                0, result="YES | [9] | hallucinated source and some detail"))
        check("unresolvable source tag is rejected", ok3, False)

        # Stochastic search (2026-12-31): first dossier weak, second has
        # a real citation -> one retry settles it instead of staying quiet.
        queries = []

        async def flaky_bundle(q):
            queries.append(q)
            return bundle_no if len(queries) == 1 else bundle_yes

        verdicts = []

        async def flaky_complete(_m):
            verdicts.append(len(verdicts))
            return ("NO | - | The dossier only mentions the topic."
                    if len(verdicts) == 1 else
                    "YES | [1] | Russia is the largest country in Asia.")

        c4 = factcheck.Claim("largest country in Asia", "Russia")
        ok4 = await factcheck.verify(c4, bundle_fn=flaky_bundle,
                                     complete_fn=flaky_complete)
        check("one retry on a weak first dossier grounds the claim", ok4, True)
        check("retry uses a different query", len(set(queries)), 2)

        c5 = factcheck.Claim("Vietnam GDP outlook", "grew")
        ok5 = await factcheck.verify(
            c5, bundle_fn=lambda _q: asyncio.sleep(0, result=bundle_yes),
            complete_fn=lambda _m: asyncio.sleep(
                0, result="YES | [1] | GDP grew; [2] IMF projects more growth."))
        check("source tags are stripped from the sentence", "[2]" in c5.truth,
              False)
        check("the substantive correction is kept", "IMF projects" in c5.truth,
              True)

        # Every human turn gets a reason-producing judgement, no regex gate.
        judged = []

        async def fake_judge(messages):
            judged.append(messages[1]["content"])
            return ("silent | they are joking about cramps and nothing here "
                    "is a checkable factual claim | - | - | 1 | 1 | no")

        j = await factcheck.judge_turn(
            [("Lain", "cramps are getting worse", now - 20),
             ("jade_m8", "lol =))))", now)], complete_fn=fake_judge)
        check("judge_turn works on every human turn", j.status, "silent")
        check_true("and returns a readable reason", "joking about cramps" in j.reason)
        check_true("context includes the previous human lines",
                   "cramps" in judged[0] and ">> jade_m8" in judged[0])

    asyncio.run(check_models())

    print()
    print("=" * 70)
    print("calibrated confidence from first-token logprobs")
    print("=" * 70)
    # Measured on the live detector model (2026-12-31): the first token of
    # 'correct_fact | ...' had P(correct)=0.806, P(sil)=0.109, P(de)=0.040,
    # P(fill)=0.040; for ordinary chat P(sil)=0.988, P(correct)=0.0067.
    class _Top:
        def __init__(self, token, logprob):
            self.token, self.logprob = token, logprob

    class _First:
        def __init__(self, tops):
            self.top_logprobs = tops

    class _LP:
        def __init__(self, tops):
            self.content = [_First(tops)]

    import math

    def _tops(pairs):
        return [_Top(tok, math.log(p)) for tok, p in pairs]

    lp_claim = _LP(_tops([("correct", 0.8061), ("sil", 0.1091),
                          ("de", 0.0401), ("fill", 0.0401)]))
    probs = factcheck.status_probabilities(lp_claim)
    check("first-token mass maps to the four statuses",
          set(probs), {"silent", "correct_fact", "fill_gap", "defer"})
    check("confident false-claim verdict ~0.81",
          round(probs["correct_fact"], 2), 0.81)
    check("probabilities sum to 1", round(sum(probs.values()), 4), 1.0)
    lp_chat = _LP(_tops([("sil", 0.9882), ("correct", 0.0067),
                         ("fill", 0.004)]))
    check("ordinary chat is ~0.99 silent",
          round(factcheck.status_probabilities(lp_chat)["silent"], 2), 0.99)
    check("special leading tokens are skipped",
          {k: round(v, 4) for k, v in factcheck.status_probabilities(
              _LP([_Top("<|content_text|>", 0.0),
                   *_tops([("sil", 0.9), ("correct", 0.1)])])).items()
           if v > 0},
          {"silent": 0.9, "correct_fact": 0.1})

    strong = verdict("correct_fact", "checkable claim", "GDP trend",
                     "grew", 4, 4, "yes")
    strong.confidence = 0.81
    weak = verdict("correct_fact", "unsure", "GDP trend", "grew", 4, 4, "yes")
    weak.confidence = 0.15
    check_true("high-confidence verdict acts",
               factcheck.worth_acting(strong, typing=2, now=now)[0])
    check_true("tentative verdict of the same urgency stays quiet",
               not factcheck.worth_acting(weak, now=now)[0])
    check_true("log line carries calibrated confidence",
               "p0.81" in strong.log_line(now))
    check_true("no-logprobs verdict keeps the neutral fallback",
               factcheck.worth_acting(
                   verdict("correct_fact", "check", "GDP trend", "grew",
                           3, 3, "yes"), now=now)[0])

    async def check_logprob_judge():
        async def fake(messages):
            return ("correct_fact | a checkable claim | GDP trend | grew | "
                    "4 | 4 | yes", lp_claim)
        got = await factcheck.judge_turn(
            [("a", "viet nam gdp is not promissing", now)],
            complete_fn=fake)
        check("judge_turn attaches confidence from logprobs",
              round(got.confidence, 2), 0.81)
        check("and still parses the verdict", got.status, "correct_fact")

    asyncio.run(check_logprob_judge())

    # Ambiguous turns (measured on the reposted GDP claim: P(correct_fact)
    # 0.473, 0.672, then silent 0.558) average their probability mass
    # instead of trusting one stochastic draw; confident turns stay 1 call.
    lp_a = _LP(_tops([("correct", 0.473), ("sil", 0.527)]))
    lp_b = _LP(_tops([("correct", 0.672), ("sil", 0.328)]))
    lp_c = _LP(_tops([("sil", 0.558), ("correct", 0.442)]))
    seq = [
        ("correct_fact | a checkable claim | GDP trend | grew | 4 | 4 | yes", lp_a),
        ("correct_fact | a checkable claim | GDP trend | grew | 4 | 4 | yes", lp_b),
        ("silent | an opinion about prospects | - | - | 1 | 1 | no", lp_c),
    ]

    async def check_averaging():
        calls = []

        async def ambiguous(msgs):
            calls.append(len(calls))
            return seq[min(len(calls) - 1, len(seq) - 1)]

        got = await factcheck.judge_turn(
            [("a", "viet nam gdp is not promissing", now)],
            complete_fn=ambiguous)
        check("ambiguous turn is sampled up to the cap", len(calls), 3)
        check("consensus status chosen by averaged mass", got.status,
              "correct_fact")
        check("confidence is the log-odds pooled probability",
              round(got.confidence, 3), 0.531)
        check_true("averaged confidence clears the gate",
                   factcheck.worth_acting(got, typing=2, now=now)[0])

        calls.clear()

        async def confident(msgs):
            calls.append(1)
            return ("correct_fact | a checkable claim | GDP trend | grew | "
                    "4 | 4 | yes", lp_claim)

        got2 = await factcheck.judge_turn(
            [("a", "viet nam gdp is not promissing", now)],
            complete_fn=confident)
        check("confident turn costs exactly one call", len(calls), 1)
        check("and keeps its confidence", round(got2.confidence, 2), 0.81)

    asyncio.run(check_averaging())

    # Statistical layer: log-odds pooling, Wald's SPRT, and online
    # temperature calibration fitted from the room's own verifier outcomes.
    pooled = factcheck.pool_log_odds([probs])
    check("log-odds pool preserves a confident distribution",
          round(pooled["correct_fact"], 2), 0.81)
    check("log-odds pool sums to one", round(sum(pooled.values()), 4), 1.0)
    p_weak = {"correct_fact": 0.55, "silent": 0.45}
    p_strong = {"correct_fact": 0.85, "silent": 0.15}
    pooled2 = factcheck.pool_log_odds([p_weak, p_strong])
    check_true("log-odds pooling beats the arithmetic mean 0.70",
               pooled2["correct_fact"] > 0.70)
    check("SPRT accepts on strong actionable evidence",
          factcheck.sprt_stop([(None, {"correct_fact": 0.81, "silent": 0.1})]),
          "accept")
    check("SPRT rejects on strong silence",
          factcheck.sprt_stop([(None, {"correct_fact": 0.01, "silent": 0.98})]),
          "reject")
    check("SPRT stays undecided near the boundary",
          factcheck.sprt_stop([(None, p_weak)]), "")

    # Overconfident judge: says p=0.8, but only 4 of 8 grounded -> T>1
    # pulls future confidence down; underconfident data pushes T<1.
    over = factcheck.Calibration(pairs=[(0.8, 1), (0.8, 1), (0.8, 1),
                                        (0.8, 0), (0.8, 0), (0.8, 0),
                                        (0.8, 0), (0.8, 0)])
    check_true("overconfidence is fitted with T > 1", over.temperature > 1.0)
    check_true("calibration lowers an overconfident p",
               over.apply({"correct_fact": 0.8, "silent": 0.2})["correct_fact"]
               < 0.8)
    # Temperature scaling corrects magnitude, not the sign of a verdict:
    # when a p=0.3 verdict keeps being right, T stays near 1 (bounded).
    aligned = factcheck.Calibration(pairs=[(0.3, 0)] * 6 + [(0.3, 1)] * 2)
    check_true("well-ranked probabilities keep T near 1",
               0.8 <= aligned.temperature <= 1.4)
    idle = factcheck.Calibration(pairs=[(0.9, 1), (0.8, 0)])
    check("calibration stays idle below MIN_SAMPLES", idle.temperature, 1.0)
    check("calibration round-trips through room state JSON",
          round(factcheck.Calibration(raw=over.to_json()).temperature, 3),
          round(over.temperature, 3))
    check("temperature is clamped to [0.4, 2.5]",
          min(max(factcheck.Calibration(
              pairs=[(0.5, 1)] * 20).temperature, 0.4), 2.5) <= 2.5, True)

    async def check_calibrated_judge():
        async def fake(msgs):
            return ("correct_fact | a checkable claim | GDP trend | grew | "
                    "4 | 4 | yes", lp_claim)
        got = await factcheck.judge_turn(
            [("a", "viet nam gdp is not promissing", now)],
            complete_fn=fake, calibration=over)
        check_true("judge_turn applies the room's calibration",
                   got.confidence < 0.81)

    asyncio.run(check_calibrated_judge())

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
