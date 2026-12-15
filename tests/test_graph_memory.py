"""The relational memory layer, in the states it can be in.

Graphiti is wired in behind a switch, so most of what needs testing is the
contract rather than the graph: that it is off unless asked for, that a test
room contributes to it, that a fact carrying a Discord handle is repaired on
the way out, and that the announcement the room gets is made once and only
when the thing it describes is really up.

Nothing here makes a network call. The graph module is deliberately lazy, so
a suite run on a machine without the graph installed still passes.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))

import _env  # noqa: E402

PASSED = []
FAILED = []


def check(label, got, want):
    if got == want:
        PASSED.append(label)
        print(f"  ok   {label}")
    else:
        FAILED.append(label)
        print(f"  FAIL {label}")
        print(f"         got:  {got!r}")
        print(f"         want: {want!r}")


def check_true(label, cond):
    check(label, bool(cond), True)


def test_the_switch():
    print()
    print("=" * 70)
    print("THE SWITCH, AND WHO IS ALLOWED TO WRITE")
    print("=" * 70)

    import graph_memory as gm

    check_true("the module imports and builds no graph at import",
               gm._state["graph"] is None)
    check_true("and it reports itself as not built",
               not gm.is_available())

    # On, unless turned off. The switch was "off unless asked for" until
    # the live status page showed why that is not a default: render.yaml
    # said GRAPH_MEMORY=1 and the process still read {'on': False}, because
    # a blueprint env value only reaches a service when Render re-syncs the
    # service definition - not on a plain git-push deploy. A switch that
    # needs a dashboard click nobody was told about is not a default, so the
    # default is on and the switch is there to turn it off.
    keep = os.environ.get("GRAPH_MEMORY")
    ROOM = "channel:1569"
    try:
        import importlib

        def _with_switch(value):
            os.environ["GRAPH_MEMORY"] = value
            return importlib.reload(gm)

        check_true("on by default", gm.GRAPH_MEMORY)
        off = _with_switch("0")
        check_true("0 turns it off", not off.enabled(ROOM))
        off = _with_switch("")
        check_true("and an empty value means off", not off.enabled(ROOM))
        on = _with_switch("1")
        check_true("1 means on, for a real room", on.enabled(ROOM))

        # And the test-room rule holds here exactly as it does in the
        # scope plan: a graph built from a test's messages is a graph that
        # remembers a test.
        check_true("a test room is never ingested",
                   not gm.enabled("channel:live-test"))
        check_true("nor a generated one",
                   not gm.enabled("channel:natural-test-1795411262"))
    finally:
        if keep is None:
            os.environ.pop("GRAPH_MEMORY", None)
        else:
            os.environ["GRAPH_MEMORY"] = keep


def test_the_group_id():
    print()
    print("=" * 70)
    print("A SCOPE IS A GROUP ID AND BACK AGAIN")
    print("=" * 70)

    import graph_memory as gm

    # Graphiti's group_id allows only alphanumerics, dashes and
    # underscores, and this project's scopes are written with a colon.
    # The first attempt at ingest failed on every single message because
    # of it.
    for scope in ("channel:1569657875368902666", "909453181916938301"):
        group = gm._group(scope)
        check_true(f"{scope!r} maps to something Graphiti accepts",
                   GROUP_OK(group))
        check(f"{scope!r} and back", gm._scope(group), scope)

    check_true("and a channel and a person cannot collide",
               gm._group("channel:1569") != gm._group("1569"))


def GROUP_OK(group: str) -> bool:
    import re

    return bool(re.fullmatch(r"[A-Za-z0-9_-]+", str(group)))


def test_the_facts_are_written_like_the_room_writes():
    print()
    print("=" * 70)
    print("A FACT IS WRITTEN THE WAY THE ROOM WRITES PEOPLE")
    print("=" * 70)

    import graph_memory as gm
    from proactive import clean_subject

    # The extraction pulls names out of the message, so a message about
    # Jade by her Discord handle produces a fact that says `jade_m8`.
    # Handed straight to the prompt, that is the exact defect
    # `handle_problem` refuses.
    fact = "jade_m8 wants to take a break from the statistics exam"
    cleaned = clean_subject(fact, [("jade_m8", "em")])
    check_true("the handle is replaced by the room's word",
               "jade_m8" not in cleaned and "em" in cleaned)
    check_true("and the fact survives cleaning", "statistics exam" in cleaned)


def test_the_announcement_is_honest_and_once():
    print()
    print("=" * 70)
    print("THE ANNOUNCEMENT")
    print("=" * 70)

    import inspect

    import main

    src = inspect.getsource(main._announce_graph_once)
    check_true("it refuses to fire when the switch is off",
               'GRAPH_MEMORY' in src and 'return' in src)
    check_true("and it will not claim a graph that is not up",
               "await graph_memory.graph()" in src
               and "if built is None" in src)
    check_true("and it says it once per deployment, not once per restart",
               "announced" in src)
    check_true("and it is called from on_ready",
               "_announce_graph_once()" in inspect.getsource(main.on_ready))

    # The line the room gets. It is in the room's own register, and it
    # claims the mechanism is up - which is the thing that is checked
    # above before it is said.
    check_true("the room is told in Vietnamese, like everything else",
               "mối quan hệ" in src)


def test_the_reads_survive_a_restart():
    print()
    print("=" * 70)
    print("WHAT SHE READ SURVIVES A RESTART")
    print("=" * 70)

    # The live room, on the seventh: five `proactive_read` rows of the same
    # subject inside half an hour, one after another. `state.reads` held
    # every one. It was marked dirty, it was never written, and it was never
    # read back - so a deploy wiped it and the bot read the same story
    # again. The list existed and the prompt asked for it; what was missing
    # was anywhere for it to live.
    import proactive

    state = proactive.ChannelState()
    state.reads = ["lob u meaning", "Self-locking nut M8"]
    proactive._changed(state, "reads")
    fields = proactive._state_fields(state)

    check_true("the reads are a stored field", "reads" in fields)
    back = proactive.ChannelState()
    proactive._apply_state(back, {"reads": fields["reads"]})
    check("and they come back as they went in", back.reads, state.reads)
    check_true("a query with spaces in it stays one query",
               "lob u meaning" in back.reads)


async def main():
    test_the_switch()
    test_the_group_id()
    test_the_facts_are_written_like_the_room_writes()
    test_the_announcement_is_honest_and_once()
    test_the_reads_survive_a_restart()

    print()
    print("=" * 70)
    print(f"{len(PASSED)}/{len(PASSED) + len(FAILED)} checks passed")
    if FAILED:
        print("FAILED: " + ", ".join(FAILED))
    print("=" * 70)
    sys.exit(1 if FAILED else 0)


asyncio.run(main())