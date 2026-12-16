"""The bot's own unprompted words, and finding them again.

The complaint this checks: the bot says something on its own, and later,
when somebody asks what it said, it does not know. The cause was that
the line was posted in the room and nowhere else - the room's record,
which is the only thing the bot reads when it is asked about the room,
had no trace of it.

So three things are checked here:

  * a line the bot starts by itself goes into the room's record, as an
    assistant row, under the room's own scope;
  * a scheduled message goes into the record too - the person's own scope
    when it was sent privately, the room's scope when it was posted in a
    room; and
  * the bot is allowed to quote itself when somebody asks it to, which the
    repeat check would otherwise stop.

Nothing here touches the network.

    python tests/test_proactive_record.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import ROOT  # noqa: E402

sys.path.insert(0, ROOT)

import proactive  # noqa: E402
import storage  # noqa: E402

FAILED = []
PASSED = 0

ROOM = "1569657875368902666"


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


class FakeChannel:
    def __init__(self, channel_id=ROOM):
        self.id = int(channel_id)
        self.name = "model"
        self.sent = []

    async def send(self, content, **kwargs):
        self.sent.append((content, kwargs))
        return None


async def test_the_proactive_line_is_recorded():
    print()
    print("=" * 70)
    print("A LINE THE BOT STARTS BY ITSELF")
    print("=" * 70)

    rows = []

    async def fake_add(scope, role, content, **kwargs):
        rows.append((scope, role, content))

    old = storage.db_add_message
    storage.db_add_message = fake_add
    try:
        await proactive.remember_said(ROOM, "the anime thing was true, e")
    finally:
        storage.db_add_message = old

    check("it goes in the room's own scope", rows[0][0], f"channel:{ROOM}")
    check("as something the bot said", rows[0][1], "assistant")
    check("and it is the line itself", rows[0][2], "the anime thing was true, e")

    # A line that is not there is not recorded, and a failure to record
    # is not a failure to speak.
    rows.clear()
    old = storage.db_add_message
    storage.db_add_message = fake_add
    try:
        await proactive.remember_said(ROOM, "")
        await proactive.remember_said("", "a line")
    finally:
        storage.db_add_message = old
    check("an empty line is not recorded", rows, [])

    async def broken_add(scope, role, content, **kwargs):
        raise RuntimeError("the database is having a moment")

    old = storage.db_add_message
    storage.db_add_message = broken_add
    try:
        await proactive.remember_said(ROOM, "still said")
        check_true("a broken database does not take the line back", True)
    except Exception:
        check_true("a broken database does not take the line back", False)
    finally:
        storage.db_add_message = old

    # And the line really is sent before it is recorded, so a failure
    # here cannot swallow the message.
    import inspect
    source = inspect.getsource(proactive.speak_once)
    check_true("the line is sent first",
               source.index("await send_long(") < source.index("await remember_said("))


async def test_the_scheduled_message_is_recorded():
    print()
    print("=" * 70)
    print("A SCHEDULED MESSAGE")
    print("=" * 70)

    import main as main_module

    rows = []

    async def fake_add(scope, role, content, **kwargs):
        rows.append((scope, role, content))

    class FakeUser:
        id = 909453181916938301

        async def send(self, content, **kwargs):
            rows.append(("sent", content))

    class FakeBot:
        def get_user(self, user_id):
            return FakeUser()

        def get_channel(self, channel_id):
            return FakeChannel(channel_id)

    old_bot = main_module.bot
    old_add = main_module.db_add_message
    main_module.bot = FakeBot()
    main_module.db_add_message = fake_add
    try:
        result = await main_module._send_scheduled({
            "to": "909453181916938301",
            "message": "dinner at seven",
            "where": "dm",
        })
    finally:
        main_module.bot = old_bot
        main_module.db_add_message = old_add

    check("it went out privately", result, "sent privately")
    # The message carries the tag, so the person can see it is theirs.
    check_true("and the message was sent",
               ("sent", f"<@{FakeUser.id}> dinner at seven") in rows)
    check("it is in the person's own record",
          (str(FakeUser.id), "assistant", "dinner at seven") in rows, True)

    # The same message, posted in a room.
    rows.clear()

    old_bot = main_module.bot
    old_add = main_module.db_add_message
    main_module.bot = FakeBot()
    main_module.db_add_message = fake_add
    try:
        result = await main_module._send_scheduled({
            "to": "909453181916938301",
            "message": "dinner at seven",
            "where": "room",
            "channel": ROOM,
        })
    finally:
        main_module.bot = old_bot
        main_module.db_add_message = old_add

    check("it went into the room", result, "posted")
    check("it is in the room's record",
          (f"channel:{ROOM}", "assistant", "dinner at seven") in rows, True)


def test_quoting_itself_is_allowed():
    print()
    print("=" * 70)
    print("QUOTING ITSELF")
    print("=" * 70)

    from agent import _asks_for_a_recall, repeats_history

    check_true("a question in English is a recall",
               _asks_for_a_recall("what did you just say?"))
    check_true("a question in Vietnamese is a recall",
               _asks_for_a_recall("mày vừa nói gì vậy"))
    check_true("so is asking for a repeat",
               _asks_for_a_recall("nói lại đi"))
    check_true("and asking what it meant",
               _asks_for_a_recall("ý mày là gì"))

    check_true("an ordinary question is not",
               not _asks_for_a_recall("what is the nvidia earnings date"))
    check_true("and neither is a remark",
               not _asks_for_a_recall("mệt quá đi"))

    # The check itself is unchanged: a copy is still a copy.
    line = ("cái anime cũng có thể bị vạ thế, e nói đúng lắm, "
            "mình thấy vậy nên mới nói vậy")
    check_true("the repeat check still sees a copy",
               repeats_history(line, [line]))

    # And the breaker is not used for a question that asks for a recall.
    import inspect
    import agent
    source = inspect.getsource(agent.run_agent_loop)
    check_true("the breaker skips a recall",
               "_asks_for_a_recall(original_request)" in source)


async def run_tests():
    await test_the_proactive_line_is_recorded()
    await test_the_scheduled_message_is_recorded()
    test_quoting_itself_is_allowed()

    print()
    print("=" * 70)
    print(f"{PASSED} passed, {len(FAILED)} failed")
    print("=" * 70)
    if FAILED:
        for name in FAILED:
            print(f"  FAILED: {name}")
        sys.exit(1)


asyncio.run(run_tests())
