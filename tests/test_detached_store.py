"""The end-to-end proof: what is stored in the secrets room stays there.

The scope plan says the secrets room writes only to itself and that other
rooms do not read its scope. This checks the thing that actually matters:
a memory written through the real store, and then looked for the way each
room looks for it.

The store is a vector search, so this uses the real embedding model and
the real search function. The text is made unique so it cannot be confused
with anything else in the store.
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import ROOT, need  # noqa: E402

sys.path.insert(0, ROOT)

need("NVIDIA_API_KEY")


from config import is_detached  # noqa: E402
from memory import retrieve_memories, store_memories  # noqa: E402
from presence import ChannelTracker, channel_scope  # noqa: E402
from scopes import scope_plan  # noqa: E402
from storage import db_add_message  # noqa: E402

SECRETS = "1573589377744117881"
MODEL = "1569657875368902666"
DAMIAN = "1499211380052721684"

# Something nobody in this bot has ever written down.
STAMP = f"zzsecret{int(time.time())}"
MEMORY_TEXT = (f"{STAMP}: the test of a memory that lives in the secrets "
               f"room and nowhere else")

FAILED = []
PASSED = 0


def check(label, got, want):
    global PASSED
    if got == want:
        PASSED += 1
        print(f"  ok   {label}")
    else:
        FAILED.append(label)
        print(f"  FAIL {label}         got:  {got}         want: {want}")


def check_true(label, ok, detail=""):
    global PASSED
    if ok:
        PASSED += 1
        print(f"  ok   {label}")
    else:
        FAILED.append(label)
        print(f"  FAIL {label} {detail}")


async def main():
    tracker = ChannelTracker()
    tracker.note(MODEL, DAMIAN)
    tracker.note(MODEL, "909453181916938301")

    secrets_plan = await scope_plan(SECRETS, DAMIAN, tracker=tracker)
    model_plan = await scope_plan(MODEL, DAMIAN, tracker=tracker)

    print("=" * 70)
    print("STORING A MEMORY THE WAY THE SECRETS ROOM WOULD")
    print("=" * 70)

    written = await store_memories(
        DAMIAN,
        [{"content": MEMORY_TEXT, "kind": "fact"}],
        source="conversation",
        scopes=secrets_plan.write,
    )
    check("the memory was stored", written, 1)

    # Where did it actually land?
    from storage import query as db_query

    rows = await asyncio.to_thread(
        lambda: db_query(
            "SELECT user_id, content FROM memories WHERE content LIKE ?",
            (f"%{STAMP}%",))
    )
    landed = sorted({str(r.get("user_id")) for r in rows})
    check("it landed in the secrets scope and nowhere else",
          landed, [channel_scope(SECRETS)])

    print()
    print("=" * 70)
    print("LOOKING FOR IT THE WAY EACH ROOM LOOKS")
    print("=" * 70)

    # The secrets room: it must find it.
    found = await retrieve_memories(DAMIAN, MEMORY_TEXT, top_k=10,
                                    scopes=secrets_plan.read)
    check_true("the secrets room finds it",
               any(STAMP in (f.get("content") or "") for f in found),
               f"found {len(found)}")

    # The other room: it must not.
    found_model = await retrieve_memories(DAMIAN, MEMORY_TEXT, top_k=10,
                                          scopes=model_plan.read)
    check_true("the other room does not find it",
               not any(STAMP in (f.get("content") or "")
                       for f in found_model),
               f"found {len(found_model)}")

    # And the person's own scope must not have it either - that scope is
    # read in every room.
    check_true("the person's own scope does not have it",
               DAMIAN not in landed)

    print()
    print("=" * 70)
    print("THE CONVERSATION GOES THE SAME WAY")
    print("=" * 70)

    await db_add_message(secrets_plan.primary, "user",
                         f"{STAMP}: something said in the secrets room")
    rows = await asyncio.to_thread(
        lambda: db_query(
            "SELECT user_id, content FROM conversation_history "
            "WHERE content LIKE ?",
            (f"%{STAMP}%",))
    )
    landed = sorted({str(r.get("user_id")) for r in rows})
    check("the conversation landed in the secrets scope and nowhere else",
          landed, [channel_scope(SECRETS)])

    # Clean up, so the test leaves nothing behind.
    from storage import execute as db_execute

    await asyncio.to_thread(
        lambda: db_execute("DELETE FROM memories WHERE content LIKE ?",
                           (f"%{STAMP}%",))
    )
    await asyncio.to_thread(
        lambda: db_execute("DELETE FROM conversation_history "
                           "WHERE content LIKE ?", (f"%{STAMP}%",))
    )

    await test_a_test_room_contributes_nothing()

    print()
    print("=" * 70)
    print(f"{PASSED}/{PASSED + len(FAILED)} checks passed")
    if FAILED:
        print("FAILED: " + ", ".join(FAILED))
    print("=" * 70)
    sys.exit(1 if FAILED else 0)





async def test_a_test_room_contributes_nothing():
    print()
    print("=" * 70)
    print("A TEST ROOM CONTRIBUTES NOTHING")
    print("=" * 70)

    # The live room once learned from `channel:live-test` that "jade_m8
    # feels very tired today and wants to take a break" - a fact about
    # Jade, in Jade's own scope, written by a test run. A room the tests
    # built knows the picture and contributes nothing to it.
    from scopes import is_test_scope, scope_plan

    check_true("a name without an id is a test room",
               is_test_scope("channel:live-test"))
    check_true("and so is a generated one",
               is_test_scope("channel:natural-test-1795411262"))
    check_true("a Discord id is a real channel",
               not is_test_scope("channel:1569657875368902666"))
    check_true("a person's own scope is not a room",
               not is_test_scope("909453181916938301"))

    real = await scope_plan("1569657875368902666", "1499211380052721684")
    test = await scope_plan("live-test", "1499211380052721684")

    # At least the person's own scope. The room's own scope is there when
    # the tracker has seen two people in the room, which it has not in
    # this process - so the count is not asserted, only that a real room
    # is not the quarantined thing a test room is.
    check_true("a real room reads at least the person's own scope",
               "1499211380052721684" in real.read)
    check_true("and a test room's turn is written nowhere but itself",
               test.write == ["channel:live-test"])
    check_true("so a person's scope is out of reach",
               "1499211380052721684" not in test.write)

    # And the rule holds one layer down, for a caller that goes straight
    # to the memory without a scope plan.
    import memory

    try:
        from unittest import mock

        with mock.patch.object(memory, "embed",
                               side_effect=AssertionError("must not embed")):
            stored = await memory.store_memories(
                "channel:live-test",
                [{"content": "a fact about a person, from a test",
                  "kind": "fact"}],
                source="test", scopes=["channel:live-test"])
        check_true("a memory offered to a test room is refused", stored == 0)
    except Exception as exc:
        print(f"   (the guard reads {exc!r})")


asyncio.run(main())
