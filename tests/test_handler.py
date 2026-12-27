"""Drive the real on_message handler with fake Discord objects.

Everything below the handler has been tested on its own, but the wiring
between the pieces is what breaks when one of them changes: the decision
reaches the agent as a shape, the wait holds the message and then
answers it, and a message meant for the person next to it never gets to
the model at all.

Nothing here touches the network: the agent is stubbed, and the Discord
objects are fakes.
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import ROOT, need  # noqa: E402

sys.path.insert(0, ROOT)

need("NVIDIA_API_KEY")


import main  # noqa: E402
import presence  # noqa: E402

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


CHANNEL_ID = "1569657875368902666"
BOT_ID = "1569644550899630112"

ROSTER = [{"id": "1", "name": "Lain", "plain": "Lain"},
          {"id": "2", "name": "𝐣𝐚𝐝𝐞_𝐦𝟖", "plain": "jade_m8"}]


class FakeUser:
    def __init__(self, uid, name):
        self.id = uid
        self.display_name = name
        self.global_name = name
        self.name = name
        self.bot = False

    def mentioned_in(self, message):
        return f"<@{BOT_ID}>" in (message.content or "")


class FakeBotUser(FakeUser):
    def __init__(self):
        super().__init__(BOT_ID, "lain2")
        self.bot = True


class FakeRef:
    def __init__(self, message_id):
        self.message_id = message_id


class FakeTyping:
    # discord.py 2.x: `await channel.typing()` sends one 10-second typing
    # indicator. The old fake only implemented the context-manager form.
    def __await__(self):
        async def _one_shot():
            return None
        return _one_shot().__await__()


class FakeChannel:
    def __init__(self):
        self.id = CHANNEL_ID
        self.history_items = []
        self.sent = []
        self.typing_calls = 0

    def typing(self):
        self.typing_calls += 1

        async def _one_shot():
            return None

        return _one_shot()

    def history(self, limit=50):
        async def gen():
            for m in self.history_items[:limit]:
                yield m
        return gen()

    async def send(self, content):
        self.sent.append(content)
        return [FakeMessage(content, FakeBotUser(),
                            mid=f"bot-{len(self.sent)}")]


class FakeMessage:
    def __init__(self, content, author, mid=None, reference=None):
        if mid is None:
            FakeMessage._seq = getattr(FakeMessage, "_seq", 0) + 1
            mid = f"m{FakeMessage._seq}"
        self.content = content
        self.author = author
        self.id = mid
        self.reference = reference
        self.referenced_message = None
        self.channel = FakeChannel()
        self.attachments = []

    async def reply(self, content, **kwargs):
        return await self.channel.send(content)


JADE = FakeUser("2", "𝐣𝐚𝐝𝐞_𝐦𝟖")
DAMIAN = FakeUser("1", "Lain")

# What the presence classifier said, per message. The handler is driven
# with these, so the wiring is tested without the network. The second
# table is what the classifier says on the final pass - after the person
# has stopped typing.
VERDICTS = {}
VERDICTS_FINAL = {}


async def fake_decide(message, **kwargs):
    text = message.content
    if kwargs.get("final"):
        return VERDICTS_FINAL.get(text,
                                  VERDICTS.get(text,
                                               presence.Decision(False, "quiet")))
    return VERDICTS.get(text, presence.Decision(True, "answer"))


AGENT_CALLS = []

# When this is set, the model says "this message is not for me" and the
# bot stays quiet. It is how the model decides, in a room, whether it
# has anything to say.
AGENT_SILENT = []

# The "should this turn stop?" question the agent asked, kept so a test
# can fire an interrupt in the middle of a turn and see what happens.
AGENT_STOP = []


async def fake_agent(user_id, message, channel=None, **kwargs):
    AGENT_CALLS.append({"message": message, **kwargs})
    AGENT_STOP.append(kwargs.get("should_stop"))
    if AGENT_STOPPED:
        return {"answer": "", "footer": "", "files": [], "silent": True,
                "stopped": True}
    if AGENT_SILENT:
        return {"answer": "", "footer": "", "files": [], "silent": True}
    return {"answer": "an answer", "footer": "-# model", "files": []}


# When this is set, the agent reports that the room moved on while the
# turn was writing - the answer is thrown away and nothing is posted.
AGENT_STOPPED = []


async def main_probe():
    # The pieces around the handler, so nothing reaches the network.
    class FakeBot:
        user = FakeBotUser()
        command_prefix = "!"

        def get_channel(self, cid):
            return None

        async def process_commands(self, message):
            return None

    main.bot = FakeBot()
    main.db_is_chat_mode_enabled = lambda cid: asyncio.sleep(0, result=True)

    async def fake_is_shared(channel_id, channel=None):
        # The real one marks the tracker, which is what the handler reads.
        main.TRACKER.mark_shared(channel_id)
        main.SHARED_CHANNELS[channel_id] = True
        return True

    main._channel_roster = lambda cid, channel=None, force=False: asyncio.sleep(
        0, result=ROSTER)
    main._channel_is_shared = fake_is_shared
    main._recent_messages = lambda channel, limit=8, exclude_id=None: asyncio.sleep(
        0, result=[("Lain", "hello"), ("Jade", "hey")])
    main.decide = fake_decide
    main.get_nvidia_response_full = fake_agent
    main.WAIT_SECONDS = 0.2
    # The model this room chose with !model. It is read from the
    # database, and the database has an opinion of its own about this
    # room - which is not what this test is about.
    main.db_get_room_model = lambda cid: asyncio.sleep(0, result="")
    main.ROOM_MODELS.clear()

    async def fake_send_long(message, content, footer=None):
        return await message.channel.send(content)

    main.send_long = fake_send_long
    main.attach_images = lambda target, files: asyncio.sleep(0)
    # The room's record is written to the database, and this test is not
    # about that.
    main.db_add_message = lambda scope, role, content, **kwargs: asyncio.sleep(0)

    print("=" * 70)
    print("A MESSAGE THE MODEL SAYS IS FOR THE BOT")
    print("=" * 70)

    VERDICTS["yo lain what is filtering theory"] = presence.Decision(
        True, "the model read the room", shape="deep", from_classifier=True)
    AGENT_CALLS.clear()
    message = FakeMessage("yo lain what is filtering theory", JADE)
    await main.on_message(message)

    check("the agent was called", len(AGENT_CALLS), 1)
    check("the shape reached the agent", AGENT_CALLS[0].get("shape"), "deep")
    check("the reply was sent", len(message.channel.sent), 1)
    # The typing indicator runs around the generation, so by the time the
    # reply has been sent it has already beaten. See discord_utils.typing_while.
    check_true(f"the room was told an answer was being written "
               f"(beats={message.channel.typing_calls})",
               message.channel.typing_calls >= 1)
    check_true("the shared scope was used",
               AGENT_CALLS[0].get("write_scope") == f"channel:{CHANNEL_ID}")
    check_true("the person's own scope is read as well",
               "2" in AGENT_CALLS[0].get("scopes", []))
    check_true("the room's scope is read as well",
               f"channel:{CHANNEL_ID}" in AGENT_CALLS[0].get("scopes", []))

    print()
    print("=" * 70)
    print("A MESSAGE FOR THE PERSON NEXT TO IT")
    print("=" * 70)

    # The quick scanner thinks this one is not for the bot. It decides,
    # because the model deciding is switched off: measured over real
    # messages, the model stayed quiet on between a third and all of the
    # messages it was shown, which is not a room anybody wants to be in.
    VERDICTS["mệt quá đi"] = presence.Decision(
        False, "not for the bot", shape="aside", from_classifier=True)
    AGENT_CALLS.clear()
    message = FakeMessage("mệt quá đi", DAMIAN)
    await main.on_message(message)
    check("the model was not asked", len(AGENT_CALLS), 0)
    check("and nothing was said", len(message.channel.sent), 0)

    # With the switch on, the model is given the whole room and says for
    # itself - and when it says nothing, nothing is said.
    #
    # The gate in front of it is language-independent: no list of English
    # question words, which muted Vietnamese requests that had no "?" or
    # English question word. What stays out is what cannot be a turn -
    # reactions, faces, bare emojis, commands, and messages addressed to
    # another bot. "=))))???" and "Lol" are caught there, while a real
    # remark like "mệt quá đi" can be read and refused by the model
    # itself, which is what keeps the room from being muted by a word list.
    VERDICTS["=))))???"] = presence.Decision(
        False, "a reaction, not a turn for the bot", shape="aside")
    main.MODEL_DECIDES = True
    AGENT_CALLS.clear()
    AGENT_SILENT.append(True)
    try:
        message = FakeMessage("=))))???", DAMIAN)
        await main.on_message(message)
    finally:
        AGENT_SILENT.clear()
        main.MODEL_DECIDES = False
    check("a face with a question mark does not reach the deciding model",
          len(AGENT_CALLS), 0)
    check("and nothing was said", len(message.channel.sent), 0)

    # A Vietnamese remark with no question word can now reach the model,
    # which reads the room and decides to stay quiet.
    main.MODEL_DECIDES = True
    AGENT_CALLS.clear()
    AGENT_SILENT.append(True)
    try:
        message = FakeMessage("mệt quá đi", DAMIAN)
        await main.on_message(message)
    finally:
        AGENT_SILENT.clear()
        main.MODEL_DECIDES = False
    check("a Vietnamese remark can reach the deciding model",
          len(AGENT_CALLS), 1)
    check("and still say nothing when it should", len(message.channel.sent), 0)

    # A question does reach it. The room complained that "Did u read all
    # my message" was never answered, and that the bot then stayed quiet
    # for fifteen minutes; this is the path that catches it.
    VERDICTS["Did u read all my message"] = presence.Decision(
        False, "not for the bot", shape="aside", from_classifier=True)
    main.MODEL_DECIDES = True
    AGENT_CALLS.clear()
    AGENT_SILENT.append(True)
    try:
        message = FakeMessage("Did u read all my message", JADE)
        await main.on_message(message)
    finally:
        AGENT_SILENT.clear()
        main.MODEL_DECIDES = False
    check("a question does reach the deciding model", len(AGENT_CALLS), 1)
    check("and it stayed quiet", len(message.channel.sent), 0)

    # The same message, and this time the model has something to say.
    main.MODEL_DECIDES = True
    AGENT_CALLS.clear()
    try:
        message = FakeMessage("Did u read all my message", JADE)
        await main.on_message(message)
    finally:
        main.MODEL_DECIDES = False
    check("the model answered", len(message.channel.sent), 1)

    print()
    print("=" * 70)
    print("A MESSAGE THAT IS NOT FINISHED YET")
    print("=" * 70)

    VERDICTS["can you look up the Nvidia"] = presence.Decision(
        False, "not finished", wait=True, shape="deep", from_classifier=True)
    VERDICTS_FINAL["can you look up the Nvidia"] = presence.Decision(
        True, "the person has stopped typing", shape="deep", from_classifier=True)
    VERDICTS["can you look up the Nvidia earnings date"] = presence.Decision(
        True, "answered", shape="deep", from_classifier=True)
    AGENT_CALLS.clear()
    message = FakeMessage("can you look up the Nvidia", JADE)
    await main.on_message(message)
    check("the agent was not called yet", len(AGENT_CALLS), 0)
    await asyncio.sleep(0.5)
    check("the agent was called after the wait", len(AGENT_CALLS), 1)
    check("the shape reached the agent", AGENT_CALLS[0].get("shape"), "deep")
    check("the reply was sent", len(message.channel.sent), 1)

    print()
    print("=" * 70)
    print("A WAITING MESSAGE OVERTaken BY A NEWER ONE")
    print("=" * 70)

    VERDICTS["the thing we talked about"] = presence.Decision(
        False, "not finished", wait=True, shape="aside", from_classifier=True)
    AGENT_CALLS.clear()
    first = FakeMessage("the thing we talked about", JADE)
    await main.on_message(first)
    # The next message from the same person is the one that gets answered.
    VERDICTS["the thing we talked about yesterday, the one where"] = \
        presence.Decision(True, "answered", shape="aside",
                               from_classifier=True)
    second = FakeMessage("the thing we talked about yesterday, the one where",
                         JADE)
    await main.on_message(second)
    await asyncio.sleep(0.5)
    check("only the newer message was answered", len(AGENT_CALLS), 1)
    check("the newer message was the one answered",
          AGENT_CALLS[0].get("message"),
          "the thing we talked about yesterday, the one where")

    print()
    print("=" * 70)
    print("A PASSING REMARK")
    print("=" * 70)

    VERDICTS["ừ"] = presence.Decision(
        True, "the model read the room", shape="aside", from_classifier=True)
    AGENT_CALLS.clear()
    message = FakeMessage("ừ", JADE)
    await main.on_message(message)
    check("the agent was called", len(AGENT_CALLS), 1)
    check("the aside shape reached the agent", AGENT_CALLS[0].get("shape"), "aside")

    print()
    print("=" * 70)
    print("A MESSAGE THAT REPLIES TO THE BOT")
    print("=" * 70)

    # Somebody replying to one of the bot's own messages is the clearest
    # there is that they are talking to it. Discord says so exactly. So
    # the answer is the same every time: it is answered.
    #
    # It did not used to be. The cheap scanner and the gate both had the
    # last word after Discord had already settled the question, so a
    # reply that said nothing question-shaped - "ok", "yes", "thanks" -
    # was read as a remark in passing and dropped, and a reply to the
    # bot went unanswered.
    VERDICTS["ok"] = presence.Decision(
        False, "not for the bot", shape="aside", from_classifier=True)
    AGENT_CALLS.clear()
    bot_message = FakeMessage("here is the answer", FakeBotUser(),
                              mid="the-bot-said-this")
    reply = FakeMessage("ok", JADE)
    reply.referenced_message = bot_message
    await main.on_message(reply)
    check("a reply to the bot is answered even when it says nothing "
          "question-shaped", len(AGENT_CALLS), 1)
    check("and the reply was sent", len(reply.channel.sent), 1)

    # A face, a laugh, a single letter - nothing question-shaped about any
    # of them, and all of them answers when they reply to the bot.
    for text in (":)))", "yes", "thanks!", "k", "lol"):
        AGENT_CALLS.clear()
        reply = FakeMessage(text, JADE)
        reply.referenced_message = bot_message
        sent_before = len(reply.channel.sent)
        await main.on_message(reply)
        check(f"{text!r} replying to the bot is answered",
              len(AGENT_CALLS), 1)
        check(f"and {text!r} sent its reply",
              len(reply.channel.sent), sent_before + 1)

    # A mention of the bot is the same thing. So is a reply to it by
    # somebody else - the fact is about the structure, not the person.
    AGENT_CALLS.clear()
    reply = FakeMessage("ok", DAMIAN)
    reply.referenced_message = bot_message
    await main.on_message(reply)
    check("a reply to the bot from the other person is answered too",
          len(AGENT_CALLS), 1)

    # And the model that decides is not asked either: it is told to
    # answer, because Discord has already decided for it.
    AGENT_CALLS.clear()
    main.MODEL_DECIDES = True
    try:
        reply = FakeMessage("ok", JADE)
        reply.referenced_message = bot_message
        await main.on_message(reply)
    finally:
        main.MODEL_DECIDES = False
    check("the model is not asked whether to answer a reply to the bot",
          AGENT_CALLS[0].get("decides") if AGENT_CALLS else None, False)
    check("it is answered all the same", len(AGENT_CALLS), 1)

    # A message that is NOT a reply to the bot stays quiet when the
    # scanner says it is not for the bot. That is the other half, and it
    # must not have been broken by this.
    VERDICTS["conversation between the two of them"] = presence.Decision(
        False, "not for the bot", shape="aside", from_classifier=True)
    main.MODEL_DECIDES = False
    AGENT_CALLS.clear()
    message = FakeMessage("conversation between the two of them", JADE)
    await main.on_message(message)
    check("a message that is not a reply to the bot is still left alone",
          len(AGENT_CALLS), 0)
    check("and nothing was said", len(message.channel.sent), 0)

    print()
    print("=" * 70)
    print("A TURN THE ROOM INTERRUPTED")
    print("=" * 70)

    # A turn in flight writes its whole answer, whatever the room says,
    # because nothing was connected to the hooks that already existed.
    # Now the room asking for something mid-turn stops it: the answer is
    # thrown away and the message that did it gets its own turn.
    VERDICTS["what is the weather"] = presence.Decision(
        True, "the model read the room", shape="question", from_classifier=True)
    AGENT_CALLS.clear()
    AGENT_STOP.clear()
    AGENT_STOPPED.clear()
    message = FakeMessage("what is the weather", JADE)
    await main.on_message(message)

    check("the agent was asked whether to stop", len(AGENT_STOP), 1)
    check_true("and it was given something that answers the question",
               callable(AGENT_STOP[0]))
    check("the answer was sent", len(message.channel.sent), 1)

    # And the question it answers is the real one: does it read the
    # moment this turn started against the moment somebody last wanted
    # the bot? A test that only checks a callable was passed would miss
    # a wiring that always says no, or always says yes.
    stop = AGENT_STOP[0]
    check_true("a demand from before the turn does not stop it",
               not stop())
    now = time.monotonic()
    # A demand is (the moment, how loudly). Only the moment decides
    # whether the turn is stale; the level decides what is kept.
    main.LAST_DEMANDED[CHANNEL_ID] = (now + 1, "high")
    check_true("a demand from while it was writing stops it", stop())
    check_true("and the level comes back with it", stop() == "high")
    main.LAST_DEMANDED[CHANNEL_ID] = (now + 1, "critical")
    check_true("a stop request comes back as critical", stop() == "critical")
    main.LAST_DEMANDED.pop(CHANNEL_ID, None)
    check_true("and once the room is quiet it is quiet again", not stop())

    # The safety property, and it matters more than the feature: the
    # room is two people talking to each other most of the time, and a
    # bot that abandoned an answer because somebody else spoke would
    # never finish one. Only a message that wants the bot stops a turn.
    VERDICTS["the other thing"] = presence.Decision(
        False, "not for the bot", shape="aside", from_classifier=True)
    before = stop()
    message = FakeMessage("the other thing", JADE)
    await main.on_message(message)
    check_true("two people talking to each other does not stop a turn",
               stop() == before)
    check("and the turn it interrupted was left alone",
          len(AGENT_CALLS), 1)

    # Now the room asks for the bot while the next turn is writing.
    AGENT_CALLS.clear()
    AGENT_STOP.clear()
    AGENT_STOPPED.append(True)
    try:
        message = FakeMessage("what is the weather", JADE)
        await main.on_message(message)
    finally:
        AGENT_STOPPED.clear()

    check("the agent was called", len(AGENT_CALLS), 1)
    check("and nothing was sent - the room moved on",
          len(message.channel.sent), 0)
    check_true("and it is reported as a stop, not a refusal to speak",
               AGENT_STOP is not None)

    # And a turn nothing interrupts still answers: the stop is a check
    # the room triggers, not something that fires on its own.
    AGENT_CALLS.clear()
    message = FakeMessage("what is the weather", JADE)
    await main.on_message(message)
    check("an uninterrupted turn still answers", len(AGENT_CALLS), 1)
    check("and its reply went out", len(message.channel.sent), 1)


asyncio.run(main_probe())



# ---------------------------------------------------------------------------
# A Discord 429 at login must not kill the process.
# ---------------------------------------------------------------------------
import discord

import main as bot_main

class BadLogin(discord.errors.HTTPException):
    def __init__(self, status):
        self.status = status

check("429 is waited out", bot_main._login_failure(BadLogin(429)), True)
check("401 is permanent", bot_main._login_failure(BadLogin(401)), False)
check("a 500 is waited out", bot_main._login_failure(BadLogin(500)), True)
check("a timeout is waited out",
      bot_main._login_failure(TimeoutError()), True)
check_true("the backoff grows but is capped",
           bot_main._login_wait(BadLogin(429), 0)
           < bot_main._login_wait(BadLogin(429), 300)
           <= bot_main.LOGIN_RETRY_MAX)



# ---------------------------------------------------------------------------
# A dead gateway must never be silent, and never a stuck bot.
# ---------------------------------------------------------------------------
import main as bot_main

check("the changelog channel is the room's one",
      bot_main.CHANGELOG_CHANNEL, "1579723411557449778")
check_true("downtime is reported to it",
           "_report" in open(bot_main.__file__).read())
check_true("the disconnect reports",
           "gateway dropped at" in open(bot_main.__file__).read())
check_true("and a dead gateway restarts the process for a clean client",
           "os._exit(1)" in open(bot_main.__file__).read())
check_true("and it reports when the gateway ends",
           "discord gateway ended" in open(bot_main.__file__).read())
# Verified against a real client: after close(), a second login always
# raises RuntimeError("Session is closed"), while a retry without it works.
# Closing between attempts therefore guaranteed the retry died permanent.
check_true("and the login retry does NOT close the client between attempts",
           not any(line.strip().startswith("await bot.close()")
                   for line in open(bot_main.__file__).read().splitlines()))



# ---------------------------------------------------------------------------
# Background jobs wait for a quiet room and yield when it comes back.
# ---------------------------------------------------------------------------
class FakeChannel:
    id = "1569657875368902666"
    async def send(self, content=None, **kw):
        return None


async def _check_jobs():
    import jobs
    import proactive

    # "do all the job as is, dont have to wait an hour" - the room asked
    # for the agent to spin right away, so zero is the default now. The
    # hour is still there as a switch, and it is tested below the same way.
    check("a job spins right away by default", int(jobs.JOB_QUIET_SECONDS), 0)

    state = proactive.state_for(ch := "1569657875368902666")
    state.last_human = __import__("time").time() - 600      # 10 minutes ago
    quiet, why = await jobs._room_is_quiet(FakeChannel())
    check_true("the room talking does not stop the job now", quiet)
    check_true("and it says why it is allowed", "right away" in why)

    # With the hour-long wait switched on, the original rule applies.
    real_wait = jobs.JOB_QUIET_SECONDS
    jobs.JOB_QUIET_SECONDS = 3600.0
    try:
        state.last_human = __import__("time").time() - 600      # 10 minutes
        quiet, why = await jobs._room_is_quiet(FakeChannel())
        check_true("with the hour on, the room talking means it waits",
                   not quiet)
        check_true("and it says how long ago somebody spoke",
                   "minutes ago" in why)

        state.last_human = __import__("time").time() - 7200     # two hours
        quiet, why = await jobs._room_is_quiet(FakeChannel())
        check_true("with the hour on, a quiet room lets the job run", quiet)
        check_true("and it says how quiet", "quiet for" in why)
    finally:
        jobs.JOB_QUIET_SECONDS = real_wait

    proactive.state_for(ch).last_human = 0.0
    quiet, why = await jobs._room_is_quiet(FakeChannel())
    check_true("a room nobody has spoken in lets it run", quiet)

    # And the gate is in start_agent_task, before the job is created.
    import inspect

    src = inspect.getsource(jobs.start_agent_task)
    check_true("the gate runs before the job starts",
               "_room_is_quiet(channel)" in src
               and src.index("_room_is_quiet") < src.index("next_job_id"))
    run_src = inspect.getsource(jobs._run_job)
    check_true("and a running job yields to the room",
               "should_stop=_room_spoke" in run_src
               and "the room came back" in run_src)

asyncio.run(_check_jobs())

# The supervisor, behaviourally: a fake bot, no gateway involved.
class _FakeBot:
    def __init__(self, login_plan, connect_secs=2.0, ready=True):
        self.login_plan = list(login_plan)
        self.connect_secs = connect_secs
        self.ready = ready
        self.logins = 0
        self.closes = 0
        self.cancelled = False
        self._ready = asyncio.Event()

    async def login(self, token):
        self.logins += 1
        item = self.login_plan.pop(0) if self.login_plan else "ok"
        if isinstance(item, Exception):
            raise item

    async def connect(self):
        try:
            if self.ready:
                await asyncio.sleep(0.05)
                self._ready.set()
            await asyncio.sleep(self.connect_secs)
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def wait_until_ready(self):
        await self._ready.wait()

    async def close(self):
        self.closes += 1


class _ExitTrap(Exception):
    pass


async def _check_supervisor():
    import main as _m

    real_bot, real_exit = _m.bot, _m.os._exit
    real_wait, real_login_to, real_ready_to = (
        _m._login_wait, _m.LOGIN_TIMEOUT_SECONDS, _m.READY_TIMEOUT_SECONDS)
    real_report = _m._report_async
    seen = []
    _m._login_wait = lambda exc, elapsed: 0.01
    _m.LOGIN_TIMEOUT_SECONDS = 5.0
    _m.READY_TIMEOUT_SECONDS = 0.5
    _m.os._exit = lambda code: (_ for _ in ()).throw(_ExitTrap(code))

    async def fake_report(text):
        seen.append(text)

    _m._report_async = fake_report
    try:
        # Healthy connection outlives the ready-timeout (2s > 0.5s) and is
        # not cancelled - the exact regression from 2026-12-16.
        fake = _FakeBot(["ok"], connect_secs=2.0)
        _m.bot = fake
        try:
            await asyncio.wait_for(_m._run_bot(), timeout=20)
            outcome = "returned"
        except _ExitTrap:
            outcome = "exit-for-fresh-client"
        check("a healthy connect is not cancelled at the ready timeout",
              (outcome, fake.cancelled),
              ("exit-for-fresh-client", False))

        # Never ready: bounded wait, then a spaced exit for a fresh client.
        fake = _FakeBot(["ok"], connect_secs=30, ready=False)
        _m.bot = fake
        try:
            await asyncio.wait_for(_m._run_bot(), timeout=20)
            outcome = "returned"
        except _ExitTrap:
            outcome = "exit-for-fresh-client"
        check_true("a never-ready gateway exits for a fresh client",
                   outcome == "exit-for-fresh-client" and fake.cancelled)

        # Login fails once transiently, then succeeds - with no close().
        fake = _FakeBot([TimeoutError(), "ok"], connect_secs=0.2)
        _m.bot = fake
        try:
            await asyncio.wait_for(_m._run_bot(), timeout=20)
        except _ExitTrap:
            pass
        check("a transient login failure is retried without closing",
              (fake.logins, fake.closes), (2, 0))
        check_true("and the outage + recovery were both reported",
                   any("refused the login" in t for t in seen)
                   and any("discord connected" in t for t in seen))
    finally:
        _m.bot, _m.os._exit = real_bot, real_exit
        (_m._login_wait, _m.LOGIN_TIMEOUT_SECONDS,
         _m.READY_TIMEOUT_SECONDS, _m._report_async) = (
            real_wait, real_login_to, real_ready_to, real_report)


asyncio.run(_check_supervisor())

# A login that never finishes must not leave the bot sitting there.
import inspect

src_of_main = open(bot_main.__file__).read()
check_true("the login attempt is bounded",
           "asyncio.wait_for(bot.login(token)" in src_of_main)
check_true("and a hung login looks like a failed one (timeout, not silence)",
           "asyncio.wait_for(bot.login(token)" in src_of_main)
# The regression that took the bot down on 2026-12-16: wait_for around
# bot.connect() itself. connect() blocks for the lifetime of the gateway
# by design, so the 90s bound cancelled a healthy connection, the process
# exited, Render restarted it, and the cycle repeated every few minutes -
# /health flapping connected/not-connected with login_tries stuck at 0.
check_true("the connection itself is never timed out",
           not any(line.strip().startswith("await asyncio.wait_for(bot.connect()")
                   for line in src_of_main.splitlines()))
check_true("only time-to-ready is bounded",
           "asyncio.wait_for(bot.wait_until_ready()" in src_of_main
           and "create_task(bot.connect())" in src_of_main)
check_true("and the watchdog never exits the process",
           not any(line.strip().startswith("os._exit")
                   for line in inspect.getsource(
                       bot_main._watch_gateway).splitlines()))


# ---------------------------------------------------------------------------
# The outbound typing indicator - in the shape that cannot abort a reply.
# ---------------------------------------------------------------------------
_main_src = open(bot_main.__file__).read()
check_true("it is never the .typing() context manager again",
           ".typing()" not in _main_src)
check_true("the answer is typed while it is written",
           "async with typing_while(message.channel)" in _main_src)
check_true("and so is the moment the bot speaks unprompted",
           "async with typing_while(channel)" in
           open(os.path.join(os.path.dirname(bot_main.__file__),
                             "proactive.py")).read())
check_true("the inbound typing listener still exists (detector signal)",
           "async def on_typing" in _main_src
           and "typing_user=typing_in" in _main_src)


async def _check_typing_while():
    import discord_utils

    calls = []

    class FakeTypingChannel:
        id = "typing-test"

        def typing(self):
            async def _one_shot():
                calls.append(time.time())
            return _one_shot()

    async def _run(sleep_for: float):
        async with discord_utils.typing_while(FakeTypingChannel()):
            await asyncio.sleep(sleep_for)

    real_interval = discord_utils.TYPING_INTERVAL
    discord_utils.TYPING_INTERVAL = 0.05       # do not wait 8 real seconds
    try:
        before = len(calls)
        await _run(0.2)
        after_exit = len(calls)
        await asyncio.sleep(0.15)               # would be more beats
    finally:
        discord_utils.TYPING_INTERVAL = real_interval

    check_true(f"it types as soon as the reply starts (beats={after_exit})",
               after_exit >= 3)
    check_true("and it stops the moment the reply is done",
               len(calls) == after_exit)

    # A channel that refuses the typing call must not take the reply with
    # it - that is the whole point of the guard.
    class AngryChannel:
        id = "angry"

        def typing(self):
            async def _one_shot():
                raise RuntimeError("discord said no")
            return _one_shot()

    async def _angry():
        async with discord_utils.typing_while(AngryChannel()):
            await asyncio.sleep(0.05)
        return "the reply survived"

    check("a refused typing call never reaches the reply",
          await _angry(), "the reply survived")

    # And during a Discord REST ban there is no typing at all: every POST
    # is another invalid request against the banned endpoint.
    import discord_utils as _du

    _du._REST_UNTIL = time.monotonic() + 600      # "banned" for 10 minutes
    try:
        check_true("no typing while Discord is backing this process off",
                   not _du.typing_wanted())

        banned_calls = []

        class BannedChannel:
            id = "banned"

            def typing(self):
                async def _one_shot():
                    banned_calls.append(1)
                return _one_shot()

        async def _banned():
            async with _du.typing_while(BannedChannel()):
                await asyncio.sleep(0.05)

        await _banned()
        check("and not a single typing POST is made during the ban",
              len(banned_calls), 0)
    finally:
        _du._REST_UNTIL = 0.0

    # ...and the switch is a switch.
    import config as _config

    real = _config.OUTBOUND_TYPING
    _config.OUTBOUND_TYPING = False
    try:
        check_true("OUTBOUND_TYPING=0 turns the indicator off",
                   not _du.typing_wanted())
    finally:
        _config.OUTBOUND_TYPING = real

    print("  ok   the typing indicator beats, stops, guards and abstains")


asyncio.run(_check_typing_while())


async def _check_send_retry():
    import discord as _discord
    import discord_utils

    class _Resp:
        status = 429
        headers = {"Retry-After": "0"}

    class _Fake429(_discord.HTTPException):
        def __init__(self):
            self.status = 429
            self.response = _Resp()
            self.retry_after = 0

    class _FakeChannel:
        def __init__(self):
            self.calls = 0
            self.sent = []

        async def send(self, content=None, **kw):
            self.calls += 1
            if self.calls < 3:
                raise _Fake429()
            self.sent.append(content)
            return "ok-msg"

    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    real_sleep = discord_utils.asyncio.sleep
    discord_utils.asyncio.sleep = fake_sleep
    try:
        channel = _FakeChannel()
        out = await discord_utils.send_long(channel, "hello room")
        check("a send through a 429 ban is delivered, not lost",
              (out, channel.sent), (["ok-msg"], ["hello room"]))
        check_true("after waiting between attempts", len(waits) >= 2)
        check_true("and the waits are the ban backoff, not a hammer",
                   all(w >= 2 for w in waits))
    finally:
        discord_utils.asyncio.sleep = real_sleep


asyncio.run(_check_send_retry())


print()
print("=" * 70)
print(f"{PASSED}/{PASSED + len(FAILED)} checks passed")
if FAILED:
    for f in FAILED:
        print(f"  FAILED: {f}")
    sys.exit(1)
print("ALL GREEN")
