"""Catch NameError / missing-import breaks in main.py's detector wiring.

The live factcheck failed with `NameError: name 'is_silenced' is not
defined` inside _factcheck_turn, because unit tests only exercised
factcheck.py and never main.py's call chain. This suite checks both the
static free names and the actual runtime call with fakes.
"""

import ast
import asyncio
import builtins
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import ROOT  # noqa: E402

sys.path.insert(0, ROOT)

import main  # noqa: E402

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


def undefined_names(func_node, module_globals):
    """Every loaded Name in a function must be local, global or builtin."""
    bound = set()
    for arg in (func_node.args.posonlyargs + func_node.args.args
                + func_node.args.kwonlyargs):
        bound.add(arg.arg)
    if func_node.args.vararg:
        bound.add(func_node.args.vararg.arg)
    if func_node.args.kwarg:
        bound.add(func_node.args.kwarg.arg)
    for node in ast.walk(func_node):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
            bound.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in (node.args.posonlyargs + node.args.args
                            + node.args.kwonlyargs):
                    bound.add(arg.arg)
        elif isinstance(node, ast.comprehension):
            for n in ast.walk(node.target):
                if isinstance(n, ast.Name):
                    bound.add(n.id)
    return sorted({n.id for n in ast.walk(func_node)
                   if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                   and n.id not in bound
                   and n.id not in module_globals
                   and not hasattr(builtins, n.id)})


def main_test():
    print("=" * 70)
    print("static check: no undefined names in wired functions")
    print("=" * 70)
    tree = ast.parse(open(os.path.join(ROOT, "main.py")).read())
    targets = {"_factcheck_turn", "_factcheck_release", "_factcheck_release",
               "on_message", "_tick_once", "_tick_channel"}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in targets:
                missing = undefined_names(node, vars(main))
                check(f"no undefined names in {node.name}", missing, [])

    print()
    print("=" * 70)
    print("runtime check: _factcheck_turn actually logs a decision")
    print("=" * 70)
    import factcheck
    import proactive
    import cadence

    now = __import__("time").time()
    real = {
        "recent": main._recent_messages_timed,
        "judge": factcheck.judge_turn,
        "typing": main.typing_authors,
        "detached": main.is_detached,
        "silenced": proactive.is_silenced,
        "state_for": proactive.state_for,
        "save_state": proactive.save_state,
        "chat_speed": cadence.chat_speed,
    }
    saved = []

    async def fake_recent(_channel, limit=16):
        return [("Damian", "vietnam is the biggest in asia", now - 5)]

    async def fake_judge_silent(_lines, calibration=None):
        return factcheck.parse_judgement(
            "silent | they are arguing about country sizes and nobody "
            "called Lain directly | - | - | 1 | 1 | no")

    async def fake_judge_defer(_lines, calibration=None):
        # Below the confidence floor (impact 2 < MIN_IMPACT 3), so this
        # must defer even though a grounded correction no longer waits
        # for an open floor or stops for somebody typing.
        return factcheck.parse_judgement(
            "correct_fact | they asserted a checkable fact | "
            "largest country in Asia | Russia | 3 | 2 | yes")

    async def fake_save(cid):
        saved.append(cid)

    async def run(judge, channel_id, typists, rate):
        main._recent_messages_timed = fake_recent
        factcheck.judge_turn = judge
        main.typing_authors = lambda _cid: list(typists)
        main.is_detached = lambda _cid: False
        proactive.is_silenced = lambda _cid, _now=None: False
        st = proactive.state_for(channel_id)
        st.decision_log = ""
        proactive.state_for = lambda cid: st
        proactive.save_state = fake_save
        cadence.chat_speed = lambda *a, **kw: {"rate": rate}
        try:
            await main._factcheck_turn(
                channel_id, None, "vietnam is the biggest in asia")
        finally:
            main._recent_messages_timed = real["recent"]
            factcheck.judge_turn = real["judge"]
            main.typing_authors = real["typing"]
            main.is_detached = real["detached"]
            proactive.is_silenced = real["silenced"]
            proactive.state_for = real["state_for"]
            proactive.save_state = real["save_state"]
            cadence.chat_speed = real["chat_speed"]
        FACTCHECK_BUSY_CLEAN = getattr(main, "FACTCHECK_BUSY", None)
        if FACTCHECK_BUSY_CLEAN is not None:
            FACTCHECK_BUSY_CLEAN.discard(channel_id)
        return st.decision_log

    log = asyncio.run(run(fake_judge_silent, "wiring-test", [], 0.0))
    check_true("silent reason was kept in memory", "silent" in log)
    check_true("silent reason text is readable",
               "arguing about country sizes" in log)
    check("silent verdicts never hit the database", saved, [])

    saved.clear()
    log2 = asyncio.run(
        run(fake_judge_defer, "wiring-test-2", ["1499211380052721684"], 0.4))
    check_true("deferred branch was taken", "deferred" in log2)
    check("deferred verdicts persist the decision log", saved,
          ["wiring-test-2"])

    # ---- end to end: false premise -> grounded correction actually posted
    # The live room test case: "gdp của việt nam luôn giảm". The judge
    # (faked) sees a u4/i4 checkable claim; verification (faked) grounds it
    # in a source; the floor is open; the room gets exactly one soft,
    # source-attributed line, and the bot marks itself as having spoken.
    sent = []
    noted = []
    saved2 = []
    t_now = time.time()

    async def fake_recent_old(_channel, limit=16):
        return [("Damian", "gdp của việt nam luôn giảm", t_now - 90)]

    async def fake_judge_claim(_lines, calibration=None):
        return factcheck.parse_judgement(
            "correct_fact | they asserted a checkable economic claim | "
            "vietnam gdp trend | Vietnam GDP grew about 7 percent a year "
            "since 2010 | 4 | 4 | yes")

    async def fake_verify(claim):
        claim.source_url = "https://example.com/wb-gdp"
        claim.source_title = "World Bank GDP (current US$)"
        return True

    async def fake_no_repair(_claim, _recent):
        return False

    async def fake_send_long(_channel, text, **kwargs):
        sent.append((text, kwargs))

    real_extra = {
        "verify": factcheck.verify,
        "repair": factcheck.human_self_repaired,
    }
    import proactive as proactive_mod
    real_note_bot = proactive_mod.note_bot
    real_language = proactive_mod.current_language
    real_save = proactive_mod.save_state
    real_send_long = main.send_long

    async def run2():
        main._recent_messages_timed = fake_recent_old
        factcheck.judge_turn = fake_judge_claim
        factcheck.verify = fake_verify
        factcheck.human_self_repaired = fake_no_repair
        main.typing_authors = lambda _cid: ["909453181916938301"]
        proactive_mod.is_silenced = lambda _cid, _now=None: False
        proactive_mod.note_bot = lambda _cid, *a, **kw: noted.append(_cid)
        proactive_mod.current_language = lambda _cid: "vi"
        st = proactive_mod.state_for("wiring-e2e")
        st.decision_log = ""
        st.last_human = t_now   # mid-argument: still posts right away
        st.last_bot = 0.0
        proactive_mod.state_for = lambda cid: st

        async def fake_save2(cid):
            saved2.append(cid)

        proactive_mod.save_state = fake_save2
        cadence.chat_speed = lambda *a, **kw: {"rate": 0.0}
        main.send_long = fake_send_long
        chan = object()
        try:
            await main._factcheck_turn(
                "wiring-e2e", chan, "gdp của việt nam luôn giảm")
            # _factcheck_turn queues the claim and spawns the release poll;
            # with no floor wait it posts on the first pass.
            await asyncio.sleep(1)
        finally:
            main._recent_messages_timed = real["recent"]
            factcheck.judge_turn = real["judge"]
            factcheck.verify = real_extra["verify"]
            factcheck.human_self_repaired = real_extra["repair"]
            main.typing_authors = real["typing"]
            proactive_mod.is_silenced = real["silenced"]
            proactive_mod.note_bot = real_note_bot
            proactive_mod.current_language = real_language
            proactive_mod.save_state = real_save
            proactive_mod.state_for = real["state_for"]
            cadence.chat_speed = real["chat_speed"]
            main.send_long = real_send_long
            getattr(main, "FACTCHECK_BUSY", set()).discard("wiring-e2e")
        return st.decision_log

    log3 = asyncio.run(run2())
    check_true("grounded claim was queued", "queued" in log3)
    check_true("one correction was sent", len(sent) == 1)
    if sent:
        line = sent[0][0]
        check_true("correction carries the source title",
                   "World Bank GDP" in line)
        check_true("correction is soft, not blaming",
                   "nhỏ mình vừa check" in line)
        check_true("correction fixes the premise not the person",
                   "damian" not in line.lower())
    check_true("bot marked itself as having spoken",
               noted == ["wiring-e2e"])
    check_true("decision log persisted", "queued" in saved2 and True
               or "wiring-e2e" in saved2)


main_test()

print()
print("=" * 70)
print(f"{PASSED}/{PASSED + len(FAILED)} checks passed")
if FAILED:
    for f in FAILED:
        print(f"  FAILED: {f}")
    sys.exit(1)
print("ALL GREEN")
