"""The catch-up: putting the room back together.

The bot writes down every message it sees, and it does not see every
message: while it was asleep, restarting or deploying, the room kept
talking and those messages were never written down. The catch-up fills
the record in from Discord's own history of the channel.

The matching is the part with teeth. A row in the record belongs to the
Discord message it is CLOSEST to, not to every message that could be
it: people say "ok" twice in a quarter of an hour, and if the first
"ok" claimed both rows then the second "ok" would find no row and be
written down again.

    python3 tests/test_catchup.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _env  # noqa: E402,F401  (the tests' own environment)

import catchup  # noqa: E402
import storage  # noqa: E402

FAILED = []


def check(name, got, want):
    if got == want:
        print(f"  ok   {name}")
        return True
    print(f"  FAIL {name}")
    print(f"         got:  {got}")
    print(f"         want: {want}")
    FAILED.append(name)
    return False


def check_true(name, value):
    return check(name, bool(value), True)


def message(content, when, name="jade_m8"):
    return {"content": content, "key": catchup.normalise(content),
            "when": when, "name": name}


def row(row_id, content, when, name=""):
    return {"id": row_id, "content": content,
            "key": catchup.normalise(content), "when": when, "name": name}


def install(rows):
    """The record, in place of the database."""
    async def _rows(scope):
        return list(rows)

    storage.db_get_history_all = _rows


async def main():
    print("=" * 70)
    print("THE WORDS OF A MESSAGE")
    print("=" * 70)

    check("a mention is not part of what was said",
          catchup.normalise("<@123> hello"), "hello")
    check("and neither is the attachment mark",
          catchup.normalise("look [attached: image.png (x)]"),
          "look")
    check("the spacing does not matter",
          catchup.normalise("  hello   there  "), "hello there")
    check("the words are left alone",
          catchup.normalise("I said it"), "I said it")

    print()
    print("=" * 70)
    print("THE SAME WORDS SAID TWICE")
    print("=" * 70)

    # Two messages, the same words, a quarter of an hour apart, and one
    # row in the record for the first of them.
    said = [message("ok", 1000.0), message("ok", 1600.0)]
    install([{"id": 1, "role": "user", "content": "ok",
              "name": "", "created_at": "1970-01-01T00:16:41+00:00"}])
    the_plan = await catchup.plan("channel:x", said)
    check("the message that is in the record is matched to it",
          len(the_plan["to_patch"]) + len(the_plan["doubles"]), 1)
    check("the message that is not in the record is to be added",
          len(the_plan["missing"]), 1)
    check_true("and the one that is there is not added again",
               the_plan["missing"][0]["when"] == 1600.0)

    print()
    print("=" * 70)
    print("ONE MESSAGE, TWO ROWS")
    print("=" * 70)

    # The room used to keep the raw message and the same message with
    # the bot's mention taken out of it.
    said = [message("hello there", 1000.0)]
    install([
        {"id": 1, "role": "user", "content": "hello there", "name": "",
         "created_at": "1970-01-01T00:16:41+00:00"},
        {"id": 2, "role": "user", "content": "<@999> hello there",
         "name": "", "created_at": "1970-01-01T00:16:42+00:00"},
    ])
    the_plan = await catchup.plan("channel:x", said)
    check("one of them is to be removed", len(the_plan["doubles"]), 1)
    check_true("and it is the one that is not Discord's own text",
               the_plan["doubles"][0] == 2)
    check("nothing is to be added", len(the_plan["missing"]), 0)

    print()
    print("=" * 70)
    print("THE NEAREST MESSAGE WINS")
    print("=" * 70)

    # One row, and two messages with the same words. The row belongs to
    # the nearer one, and the farther one is the one that was missed.
    said = [message("yes", 1000.0), message("yes", 1400.0)]
    install([{"id": 1, "role": "user", "content": "yes", "name": "",
              "created_at": "1970-01-01T00:16:41+00:00"}])
    the_plan = await catchup.plan("channel:x", said)
    check("the row goes to the nearer message",
          len(the_plan["missing"]), 1)
    check_true("and the nearer one is the first of them",
               the_plan["missing"][0]["when"] == 1400.0)

    print()
    print("=" * 70)
    print("THE NAME AND THE MOMENT ARE PUT BACK")
    print("=" * 70)

    said = [message("hello", 1000.0, "jade_m8")]
    # The bot was busy and wrote this down ten minutes late.
    install([{"id": 1, "role": "user", "content": "hello", "name": "",
              "created_at": "1970-01-01T00:26:41+00:00"}])
    the_plan = await catchup.plan("channel:x", said)
    check("the row is to be repaired", len(the_plan["to_patch"]), 1)
    changes = dict(the_plan["to_patch"][0][1])
    check("the name goes on", changes.get("name"), "jade_m8")
    check_true("and the moment it was said",
               str(changes.get("created_at")).startswith("1970-01-01T00:16:40"))

    # A row that is too far away to be the same message is left alone.
    install([{"id": 1, "role": "user", "content": "hello", "name": "",
              "created_at": "1970-01-01T02:00:00+00:00"}])
    the_plan = await catchup.plan("channel:x", said)
    check("a row that is too far away is not repaired",
          len(the_plan["to_patch"]), 0)
    check("and it is counted as unmatched", the_plan["unmatched"], 1)

    print()
    print("=" * 70)
    print("NOTHING IS WRITTEN BY THE TESTS")
    print("=" * 70)

    check_true("the catch-up does not write in the tests",
               catchup.ALLOW_WRITES is False)
    said = [message("hello", 1000.0, "jade_m8")]
    install([{"id": 1, "role": "user", "content": "hello", "name": "",
              "created_at": "1970-01-01T02:00:00+00:00"}])
    report = await catchup.fill_in("channel:x", said)
    check("nothing was added", report.get("added", 0), 0)
    check("nothing was repaired", report.get("repaired", 0), 0)
    check_true("and the plan was still made", report.get("seen", 0) == 1)

    print()
    print("=" * 70)
    if FAILED:
        print(f"{len(FAILED)} failed: {', '.join(FAILED)}")
        raise SystemExit(1)
    print("all checks passed")


asyncio.run(main())
