"""Speaking first, and the decision to answer.

Two things are checked here:

  * the gate. There is no cap on how much the bot talks and no quiet
    window any more - Neuro-sama's number is a minute of silence, and
    after that the small model decides.
  * the answer decision. A message the bot has decided to answer stays
    decided: the second look, made after the person has stopped typing,
    is allowed to turn "wait" into "answer" but not to turn "answer" into
    silence.

    python tests/test_proactive.py
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import ROOT  # noqa: E402

sys.path.insert(0, ROOT)

import presence  # noqa: E402
import prompts
import proactive  # noqa: E402
import storage  # noqa: E402
from config import (PROACTIVE_MAX_PER_DAY, PROACTIVE_MIN_GAP_MINUTES,  # noqa: E402
                    PROACTIVE_MIN_IDLE_SECONDS, PROACTIVE_QUIET_HOURS,
                    PROACTIVE_TICK_SECONDS)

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


class FakeAuthor:
    id = 1499211380052721684
    bot = False
    name = "Lain"
    display_name = "Lain"


class FakeMessage:
    def __init__(self, content, message_id="12345"):
        self.content = content
        self.id = message_id
        self.author = FakeAuthor()


async def main():
    print("=" * 70)
    print("THE GATE")
    print("=" * 70)

    check("there is no cap on how much it talks", PROACTIVE_MAX_PER_DAY, 0)
    check("there are no quiet hours", PROACTIVE_QUIET_HOURS, "")
    check("it checks every minute", PROACTIVE_TICK_SECONDS, 60)
    check("two minutes of silence is enough", PROACTIVE_MIN_IDLE_SECONDS, 120)
    check("the gap is ten minutes", PROACTIVE_MIN_GAP_MINUTES, 10)

    channel = "123456789"
    now = 1_700_000_000.0

    state = proactive.state_for(channel)
    state.last_human = now - 120          # two minutes ago
    state.last_proactive = 0.0
    state.last_bot = 0.0
    state.ignored = 0
    state.today = 0
    state.day = ""

    ok, why = proactive.gate(channel, now=now)
    check_true(f"a quiet room is a moment to speak ({why})", ok)

    # A room that is busy is not.
    state.last_human = now - 10
    ok, why = proactive.gate(channel, now=now)
    check_true("a busy room is not a moment", not ok)

    # A message that was ignored makes the next one wait longer, but the
    # bot is never capped for good.
    state.last_human = now - 3600
    state.ignored = 3
    ok, why = proactive.gate(channel, now=now)
    check_true(f"the backoff still holds ({why})", ok)

    state.ignored = 0
    state.today = 99
    ok, why = proactive.gate(channel, now=now)
    check_true(f"there is no daily cap ({why})", ok)

    print()
    print("=" * 70)
    print("THE MOMENT DECISION")
    print("=" * 70)

    check("the kind and the thing to say",
          proactive._parse_moment("SPEAK join | a thought about the news")[:2],
          ("join", "a thought about the news"))
    check("it asks what to look up",
          proactive._parse_moment(
              "SPEAK join | a thought about the news | nvidia earnings"),
          ("join", "a thought about the news", "nvidia earnings"))
    check("a dash means nothing to look up",
          proactive._parse_moment("SPEAK join | a thought | -"),
          ("join", "a thought", ""))
    check("quiet is quiet",
          proactive._parse_moment("QUIET the room is busy"), ("", "", ""))

    # The same remark twice is not a remark.
    said = [("the bot", "cơ chế salt ổn thật."), ("Damian", "ok")]
    check_true("the same line is a repeat",
               proactive.repeats("cơ chế salt ổn thật.", said))
    check_true("the same thought in other words is a repeat",
               proactive.repeats("cơ chế salt ổn thật đó", said))
    check_true("a different line is not a repeat",
               not proactive.repeats("tidal xóa hết bài ai rồi", said))

    print()
    print("=" * 70)
    print("THE SUBJECT SHE KEEPS COMING BACK TO")
    print("=" * 70)

    # The sentences change and the subject does not. A bot that brings up
    # the same topic three evenings running is rereading its own notes,
    # so the subject is remembered apart from the line and the next
    # decision is told to pick a different one.
    subject_channel = "subject-test"
    proactive.STATE.pop(subject_channel, None)
    proactive.note_subject(subject_channel, "AI and reality perception")
    proactive.note_subject(subject_channel, "network protocols")
    proactive.note_subject(subject_channel, "a book barcode")
    proactive.note_subject(subject_channel, "AI and reality perception")
    check("the subject is remembered",
          proactive.state_for(subject_channel).subjects,
          ["network protocols", "a book barcode", "AI and reality perception"])
    # The second telling of a subject is not a second subject: the
    # list is de-duplicated, so there are three here, not four.
    check("the same subject twice is still one subject",
          len(proactive.state_for(subject_channel).subjects), 3)
    for extra in range(9):
        proactive.note_subject(subject_channel, f"later {extra}")
    check("and once there are more than six, only six are kept",
          len(proactive.state_for(subject_channel).subjects), 6)

    context = proactive._context_text(
        channel_name="model", people="Damian", lines=[("Damian", "hi")],
        now=time.time(), subjects=["AI and reality perception"])
    check_true("the decision is told what she already brought up",
               "AI and reality perception" in context)

    # The decision is asked not to repeat a subject, and a small model
    # asked a question like that does sometimes answer with the same
    # thing anyway - so the answer is checked rather than trusted.
    check_true("the same story in other words is the same subject",
               proactive._same_subject("MSS asset connection",
                                       ["MSS asset Kang Wei"]))
    check_true("a different story is not the same subject",
               not proactive._same_subject("1password breach",
                                          ["MSS asset Kang Wei"]))
    check_true("a subject with nothing in common is new",
               not proactive._same_subject("book barcode",
                                          ["MSS asset Kang Wei"]))

    print()
    print("=" * 70)
    print("THE LINE")
    print("=" * 70)

    # The model continues from "Lain:", so sometimes it writes the name
    # again, and sometimes it writes a line and then a thought about it.
    check("the name on the front is taken off",
          proactive._clean_generated("Lain: hello there\nand more"),
          "hello there")
    check("only the first line is the line",
          proactive._clean_generated("first thing\nsecond thing"),
          "first thing")

    # In a quiet room the last dozen messages are the bot talking to
    # itself, so the people come first.
    crowded = [("Damian", "a"), ("Jade", "b"), ("the bot", "x"),
               ("the bot", "y"), ("the bot", "z"), ("the bot", "w")]
    balanced = proactive._balanced(crowded)
    check("the people are kept",
          [p for p in balanced if p[0] != "the bot"],
          [("Damian", "a"), ("Jade", "b")])
    check("only a couple of her own lines are kept",
          len([p for p in balanced if p[0] == "the bot"]), 2)

    # The examples in the prompt are there for the tone. A model asked to
    # continue a transcript will sometimes continue it with one of them,
    # and a bot that says the same three sentences on rotation is worse
    # than one that says nothing.
    from prompts import proactive_examples

    example = proactive_examples("Vietnamese")[0]
    ok, why = proactive.check_line(example)
    check_true(f"an example line is not posted ({why})", not ok)
    ok, why = proactive.check_line("mấy đứa cứ bàn về AI đó :))")
    check_true(f"a line of her own is fine ({why})", ok)

    # A swapped subject is POSTED now, deliberately. The overlap check
    # that refused it scored 83% for a real line and 83% for a canned echo
    # - no signal - so it was removed; see
    # test_the_example_check_measures_something.
    swapped = example.replace("cái này", "cái kang wei")
    ok, why = proactive.check_line(swapped)
    check_true(f"a swapped-subject line is posted - the overlap check is gone ({why})",
               ok)

    # The subject she has in mind decides which of the things she knows
    # she is thinking about. Left to itself she reaches for whichever
    # one is first in the list.
    from prompts import build_proactive_turn

    turn = build_proactive_turn(bot_name="Lain", target="Tidal AI songs",
                                 news=[{"headline": "Tidal removes AI songs",
                                        "detail": "the label pulled them",
                                        "sources": []}])
    check_true("the turn says what the subject is",
               "The subject she has in mind" in turn)
    check_true("the turn keeps the news that matches",
               "Tidal removes AI songs" in turn)

    print()
    print("=" * 70)
    print("WHERE THE LINE CAME FROM")
    print("=" * 70)

    # A line built on the news alone has nothing before it in the room
    # that mentions it, and nothing was looked up - so it read as a
    # thought out of nowhere. The room could not tell what it had been
    # reading. The turn now asks her to name the item, briefly, so the
    # line is traceable to something.
    turn = build_proactive_turn(
        bot_name="Lain", target="Netflix licence fee",
        news=[{"headline": "Netflix licence fee",
               "detail": "UK users will pay more",
               "body": "the BBC will charge a fee"}],
        lines=[("jade_m8", "e met qua")])
    check_true("the turn names the news she has been reading",
               "Lain knows these things" in turn)
    check_true("and it says the thing in it that struck her, not the item",
               "that struck her" in turn)
    check_true("and she does not announce that she read it",
               "no 'saw that'" in turn)

    # And the same when something was looked up for her: the old rule
    # told her not to say she had looked it up, which is exactly what
    # made the line untraceable.
    turn = build_proactive_turn(
        bot_name="Lain", target="the pointer pointer site",
        found="Pointer Pointer is a 2012 art piece by Studio Moniker",
        lines=[("jade_m8", "whats the problem")])
    check_true("the turn says what she read",
               "What she read just now" in turn)
    check_true("and it asks for what she makes of it, not the citation",
               "what she makes of it" in turn)
    check_true("and the example is a thought, not a summary",
               "ever notice those photos never point at your" in turn)

    # The old rule not to mention the lookup is still there - it is the
    # *thing* she names, not the act of looking it up.
    check_true("she is still not told to announce a search",
               "do not say that she looked it up" in turn)

    print()
    print("=" * 70)
    print("THE ANSWER DECISION")
    print("=" * 70)

    # The classifier says "answer" the first time and "quiet" the second
    # time. The second look does not get to take the answer back.
    calls = []

    async def flipping(text, **kwargs):
        calls.append(kwargs.get("final"))
        if kwargs.get("final"):
            return (False, False, "question")
        return (True, False, "question")

    old = presence.classify_reply
    presence.classify_reply = flipping
    presence._DECISIONS.clear()
    try:
        message = FakeMessage("What u thinking bout this lain", "msg-1")
        first = await presence.decide(
            message, is_dm=False, shared=True, bot_user_id="1",
            bot_names=("lain2", "lain"), chat_on=True,
            roster=[{"id": "2", "name": "Lain"}], roster_line="Lain")
        second = await presence.decide(
            message, is_dm=False, shared=True, bot_user_id="1",
            bot_names=("lain2", "lain"), chat_on=True,
            roster=[{"id": "2", "name": "Lain"}], roster_line="Lain",
            final=True)
    finally:
        presence.classify_reply = old
        presence._DECISIONS.clear()

    check_true("the first look says answer", first.reply)
    check_true("the second look does not take it back", second.reply)

    print()
    print("=" * 70)
    print("THE TICK")
    print("=" * 70)

    # The bug: after a deploy, the in-memory map of rooms is empty until
    # somebody says something, and the tick skipped every channel that was
    # not in it. So a room where nobody had spoken since the deploy - the
    # room the bot exists for - was never even looked at.
    import storage

    spoke = {}

    class FakeChannel:
        id = 1569657875368902666
        name = "model"

    class FakeBot:
        def get_channel(self, cid):
            return FakeChannel()

        class user:
            id = "1"
            name = "lain2"

    async def fake_chat_channels():
        # A room of the test's own, not the room the bot is really in:
        # the tick writes the state back at the end, and a test must
        # never write over what the live bot is doing. The number is not
        # a Discord id, so a stray write cannot land in a real room.
        return ["123456789"]

    async def fake_is_shared(cid, channel=None):
        return True

    async def fake_last_human(channel):
        return time.time() - 600

    async def fake_news(limit=8, force=False):
        return []

    async def fake_recent(channel, limit=12, exclude_id=None):
        return [("Damian", "hello")]

    async def fake_roster(cid, channel=None, force=False):
        return []

    async def fake_speak_once(**kwargs):
        spoke["line"] = kwargs.get("channel_id")
        return "a line"

    async def proactive_on(cid, default=True):
        return True

    # The bot's own record of the room is stored, and the tick reads it
    # before it does anything. The room in this test has never been
    # spoken in, so the stored state is empty - the real one is not,
    # and a test must not depend on what the live bot did this morning.
    async def fake_proactive_state(cid):
        return {}

    import main as main_module

    old = (main_module.bot, main_module._channel_is_shared,
           main_module._last_human_at, main_module._read_news,
           main_module._recent_messages, main_module._channel_roster,
           main_module.bot_canonical_name, main_module.bot_name_variants,
           main_module.db_is_proactive_enabled,
           storage.db_list_chat_channels, proactive.speak_once,
           storage.db_get_proactive_state)
    main_module.bot = FakeBot()
    main_module._channel_is_shared = fake_is_shared
    main_module._last_human_at = fake_last_human
    main_module._read_news = fake_news
    main_module._recent_messages = fake_recent
    main_module._channel_roster = fake_roster
    main_module.bot_canonical_name = lambda user: "Lain"
    main_module.bot_name_variants = lambda user: ("lain", "lain2")
    # The switch is read from the database, and the database has an
    # opinion of its own about this room - which is not what this test
    # is about.
    main_module.db_is_proactive_enabled = proactive_on
    storage.db_list_chat_channels = fake_chat_channels
    storage.db_get_proactive_state = fake_proactive_state
    proactive.speak_once = fake_speak_once
    main_module.SHARED_CHANNELS.clear()
    try:
        await main_module._tick_once()
        check_true("the tick speaks in a room it has not seen since the deploy",
                   spoke.get("line") == "123456789")

        # And the case the live bot was actually failing in: after a
        # restart the guild's channel cache is empty - it is filled by
        # the events Discord sends, and a room nobody has spoken in never
        # sends any. `get_channel` returned None, the tick returned
        # without a word, and the bot was mute until somebody spoke. The
        # API does not forget, so the tick asks it.
        class EmptyCacheBot(FakeBot):
            def get_channel(self, cid):
                return None

            async def fetch_channel(self, cid):
                return FakeChannel()

        main_module.bot = EmptyCacheBot()
        main_module.CHANNELS_BY_ID.clear()
        spoke.clear()
        await main_module._tick_once()
        check_true("an empty channel cache does not silence the tick",
                   spoke.get("line") == "123456789")
        check_true("and the answer is kept, so it is one call per process",
                   "123456789" in main_module.CHANNELS_BY_ID)
        main_module.bot = FakeBot()
    finally:
        (main_module.bot, main_module._channel_is_shared,
         main_module._last_human_at, main_module._read_news,
         main_module._recent_messages, main_module._channel_roster,
         main_module.bot_canonical_name, main_module.bot_name_variants,
         main_module.db_is_proactive_enabled,
         storage.db_list_chat_channels, proactive.speak_once,
         storage.db_get_proactive_state) = old


    # And a room that is not a room - one person, no history - is still
    # left alone.
    spoke.clear()
    main_module.SHARED_CHANNELS.clear()

    async def not_shared(cid, channel=None):
        return False

    old_shared = main_module._channel_is_shared
    old_speak = proactive.speak_once
    main_module._channel_is_shared = not_shared
    proactive.speak_once = fake_speak_once
    try:
        await main_module._tick_once()
    finally:
        main_module._channel_is_shared = old_shared
        proactive.speak_once = old_speak

    check_true("a private chat is left alone", not spoke)

    # The switch: a room where proactive talking has been turned off is
    # left alone, whatever the rest of the state says.
    spoke.clear()

    async def switched_off(cid, default=True):
        return False

    old_enabled = main_module.db_is_proactive_enabled
    main_module.db_is_proactive_enabled = switched_off
    try:
        await main_module._tick_once()
    finally:
        main_module.db_is_proactive_enabled = old_enabled

    check_true("a room with proactive talking off is left alone", not spoke)

    # The tick has to actually start. It used to be started by a line
    # inside on_ready that imported its settings from the wrong module,
    # and the ImportError killed on_ready at the end - so the bot logged
    # in, answered messages, and never once looked for a moment to speak.
    import main as main_module

    old_task = main_module.TICK_TASK
    main_module.TICK_TASK = None
    try:
        main_module._start_tick()
        started = main_module.TICK_TASK
        check_true("the tick starts", started is not None and not started.done())
        if started is not None:
            started.cancel()
    finally:
        main_module.TICK_TASK = old_task

    print()
    print("=" * 70)
    print("THE UNPROMPTED LINE IS NOT A NEWS BULLETIN")
    print("=" * 70)

    # Measured on the room's own log: sixteen of thirty-five unprompted
    # lines opened with "saw that", "just read" or "vừa thấy", and nine
    # ended with "lol". A formula with a signature. Three separate
    # things had to be true to fix it.
    from prompts import build_proactive_prompt, build_proactive_turn

    roster = [{"id": "909453181916938301", "name": "jade_m8", "plain": "jade_m8"}]
    system = build_proactive_prompt(
        {}, shared=True, roster=roster, bot_name="Lain",
        bot_aliases=("lain2",), voice_lines=["e met qua"], kind="follow_up",
        target="jade has been at it all day", news=None, found="",
        language="", said_before=[])
    turn = build_proactive_turn(
        bot_name="Lain", news=[{"headline": "Eight Sleep firmware",
                                "detail": "open source firmware for the Pod 3"}],
        target="Eight Sleep firmware", lines=[("jade_m8", "e met qua")])

    check_true("the prompt that writes the line is given the template "
               "ban, not just the news source",
               "Do not open by announcing that you read something" in system)
    check_true("and the ending tic is banned too",
               "Do not end with 'lol' or 'haha'" in system)
    check_true("the news block says to say what struck her, not the item",
               "that struck her" in turn)
    check_true("and one item, once",
               "One item, once" in turn)

    # And the rule has to reach the line whether or not something was
    # looked up - the log's template lines came off the news path.
    found_turn = build_proactive_turn(
        bot_name="Lain", target="the pointer site",
        found="Pointer Pointer is a 2012 art piece by Studio Moniker",
        lines=[("jade_m8", "x")])
    check_true("and it is still said with something it read",
               "what she makes of it" in found_turn)
    check_true("the ban is in the system prompt in both cases",
               "Do not open by announcing that you read something" in system)

    # The cute. The adjectives were in the prompt and the lines were
    # still flat, because what reads as cute is the shape of the
    # sentence: warm and needling at once.
    check_true("the voice note says what cute looks like here",
               "You are cute in the way a kid is cute when she is "
               "paying attention" in system)
    check_true("and it is teasing, not cheering",
               "warm and needling at once" in system)
    check_true("and the examples show it in the room's own register",
               "dậy đi e ơi" in system)
    check_true("and it is not a hype machine",
               "being a hype machine" in system)

    # The same story three times in one afternoon was the other half.
    check("the subject memory is six", proactive.SUBJECT_MEMORY, 6)
    from prompts import build_proactive_prompt as bpp  # noqa: F401

    shown = [line.strip() for line in
             proactive._context_text(
                 channel_name="model", people="jade_m8",
                 lines=[("jade_m8", "x")], now=9999999999.0,
                 subjects=[f"s{i}" for i in range(1, 9)]
             ).splitlines()
             if line.strip().startswith("- s")]
    check("the moment prompt is told the last six subjects",
          len(shown), 6)

    print()
    print("=" * 70)
    print("SHE IS THEIR DAUGHTER, NOT THEIR GIRLFRIEND")
    print("=" * 70)

    # What she IS to these people was not said anywhere in the prompt,
    # and the room read the gap as the obvious thing. Its own log:
    # "thì chết chung chứ chết một mình gì, mình đứng đây đồng lõa với em
    # mà 😌" and "e khóc đi rồi anh ôm" - a partner. Neuro-sama is Vedal's
    # daughter; the relationship here is that one.
    from prompts import build_proactive_prompt, build_system_prompt

    roster = [{"id": "909453181916938301", "name": "jade_m8", "plain": "jade_m8"}]
    system = build_proactive_prompt(
        {}, shared=True, roster=roster, bot_name="Lain",
        bot_aliases=("lain2",), voice_lines=["e met qua"], kind="follow_up",
        target="jade is tired", news=None, found="", language="",
        said_before=[])

    check_true("the unprompted prompt says she is their daughter",
               "You are their daughter" in system)
    check_true("and says plainly what she is not",
               "not anybody's girlfriend" in system)
    check_true("the partner moves are banned by name",
               "No partner moves" in system)
    check_true("and the shapes the log actually produced are named",
               "chết chung" in system and "đồng lõa" in system)
    check_true("and the example is a daughter's, not a boyfriend's",
               "dậy đi e ơi" in system)

    # And the same stance has to be in the reply prompt, because that is
    # where the flirty lines were being written too.
    reply = build_system_prompt({}, "", shared=True, roster=roster,
                                bot_name="Lain")
    check_true("the reply prompt says she is their daughter too",
               "You are their daughter" in reply)
    check_true("and it bans the same partner moves",
               "anh ôm" in reply)
    check_true("and says never to conspire with them",
               "chết chung" in reply)
    # The rule has to name the shapes to ban them - and naming them
    # puts those words in the prompt, which is a real tension. What
    # matters is that the transcript the model is shown to continue
    # has no partner line in it.
    for _lang, examples in prompts.PROACTIVE_EXAMPLES.items():
        for line in examples:
            check_true(f"the {_lang} example {line[:22]!r} is not a partner line",
                       "anh ôm" not in line and "khóc đi rồi" not in line)

    print()
    print("=" * 70)
    await test_reads_and_silent_actions()
    test_the_daughter_register_is_checked_not_asked_for()
    test_the_repeat_check_reads_the_whole_line()
    test_a_refused_line_means_say_something_else()
    test_the_moment_decision_is_scored()
    test_the_moment_decision_is_told_what_she_already_read()
    test_everything_she_reads_is_remembered()
    test_a_read_that_was_alreadydone_is_refused()
    test_a_cheap_quiet_is_an_opinion_not_the_verdict()
    test_the_floor_is_not_a_mute_switch()
    test_the_example_check_measures_something()
    test_her_own_lines_have_one_shape_everywhere()



async def test_reads_and_silent_actions():
    """What she reads is kept, and she can read without speaking."""
    print()
    print("=" * 70)
    print("SHE KEEPS WHAT SHE READ, AND CAN READ WITHOUT SPEAKING")
    print("=" * 70)

    # Neuro-sama has two primitives here and the bot had neither. Both
    # need no credentials, and both are about the same thing: what she
    # reads.
    channel = "silent-read-test"
    proactive.STATE.pop(channel, None)

    added: list[dict] = []

    async def fake_add(scope, role, content, **kwargs):
        added.append({"scope": scope, "role": role, "content": content,
                      **kwargs})

    # ephemeral_context: a lookup used to vanish the moment the line was
    # written. She read the same story again an hour later, and "what
    # did you just read?" had no answer.
    async def fake_web_search(query, count=4):
        return f"### something about {query}\nhttps://example.com/{query}"

    import tools

    old_storage_add = storage.db_add_message
    old_web_search = tools.web_search
    storage.db_add_message = fake_add
    tools.web_search = fake_web_search
    try:
        kept = await proactive.gather("eight sleep firmware",
                                      channel_id=channel)
        check_true("a lookup comes back", "eight sleep firmware" in kept)
        read_rows = [r for r in added if r.get("role") == "tool"]
        check("and it is kept in the room's own record", len(read_rows), 1)
        check_true("with the read itself on it", "eight sleep firmware"
                   in (read_rows[0].get("content") or ""))
        check_true("marked as a read, not a reply",
                   read_rows[0].get("name") == "proactive_read")

        # And the escape hatch: a lookup that should stay private.
        added.clear()
        gone = await proactive.gather("a one-off question",
                                      channel_id=channel, ephemeral=True)
        check_true("an ephemeral lookup still comes back", "one-off" in gone)
        check("and is not kept",
              len([r for r in added if r.get("role") == "tool"]), 0)

        # The short memory on top of the stored read.
        proactive.remember_read(channel, "eight sleep firmware")
        check("it is remembered",
              proactive.state_for(channel).reads, ["eight sleep firmware"])
        # The same query twice is one memory, not two - the same rule the
        # subjects follow.
        proactive.remember_read(channel, "eight sleep firmware")
        check("and the same query twice is remembered once",
              proactive.state_for(channel).reads, ["eight sleep firmware"])
        for extra in range(9):
            proactive.remember_read(channel, f"later {extra}")
        check("and only six are kept",
              len(proactive.state_for(channel).reads), proactive.READ_MEMORY)
    finally:
        storage.db_add_message = old_storage_add
        tools.web_search = old_web_search

    # silent: an action taken without saying anything.
    written: list = []
    gathered: list = []

    async def fake_decide_moment(**kwargs):
        return proactive.SILENT_ACTION, "the firmware story", "firmware", 4, "relevance"

    async def fake_write_line(**kwargs):
        written.append(kwargs)
        return "a line that should never be written"

    async def fake_gather(query, **kwargs):
        gathered.append(query)
        return "what she read"

    # A room of its own: the reads list is part of the state, and
    # the state is per channel.
    silent_channel = "silent-action-test"
    proactive.STATE.pop(silent_channel, None)
    channel = type("C", (), {"id": 1, "send": None})()
    old = (proactive.decide_moment, proactive.write_line, proactive.gather)
    proactive.decide_moment = fake_decide_moment
    proactive.write_line = fake_write_line
    proactive.gather = fake_gather
    try:
        said = await proactive.speak_once(
            channel_id=silent_channel,
            channel=channel,
            bot=type("B", (), {"user": type("U", (), {"id": 1})()})(),
            bot_name="Lain", roster=[], lines=[("jade_m8", "em đâu rồi")],
            now=1.0)
        check("a silent read says nothing", said, "")
        check("nothing was written", written, [])
        check("and the lookup happened", gathered, ["firmware"])
        check_true("and it is recorded in the room's own decision log",
                   "silent read" in (proactive.state_for(silent_channel).last_decision or ""))
        check("and it is remembered as read",
              proactive.state_for(silent_channel).reads, ["firmware"])
    finally:
        (proactive.decide_moment, proactive.write_line,
         proactive.gather) = old
    proactive.STATE.pop(silent_channel, None)


    print()
    print("=" * 70)
    print("A SUBJECT IS RETIRED FOR A WHILE, NOT FOR EVER")
    print("=" * 70)

    # The live room sat on "nothing worth saying" every minute for two
    # hours, with the gate open and the room idle, because the subjects
    # window was full and nothing new had been said. A bot that has said
    # everything once is not a bot that should be silent for ever.
    import time as _time

    subs = ["Jade's feeling", "the c.ai sale", "the Twitch CEO",
            "the search agent", "the hair comment", "gold"]
    now = _time.time()

    text = proactive._context_text(
        channel_name="model", people="jade_m8", lines=[("jade_m8", "x")],
        now=now, news=None, idle_minutes=150,
        subjects=subs, stamps=[now - 60 * i for i in range(6)])
    check_true("with every subject fresh, they are forbidden",
               "already brought up" in text)
    check_true("and none are offered back",
               "may return to one of these" not in text)

    # The same six, six hours on: they are hers again.
    text = proactive._context_text(
        channel_name="model", people="jade_m8", lines=[("jade_m8", "x")],
        now=now, news=None, idle_minutes=6 * 60,
        subjects=subs, stamps=[now - 60 * i - 6 * 3600 for i in range(6)])
    check_true("after a rest they are offered back",
               "may return to one of these" in text)
    check_true("and the offer names them",
               "gold" in text.split("may return to one of these")[-1])
    check_true("and they are no longer forbidden",
               "already brought up" not in text)

    # And the floor itself. Two hours, because the room's own repeats
    # were 109 and 72 minutes apart - a two-hour floor blocks both - and
    # the live room sat idle for 171 minutes with a full window, so six
    # hours would have kept it mute for another three.
    half = proactive.SUBJECT_REST_SECONDS
    text = proactive._context_text(
        channel_name="model", people="jade_m8", lines=[("jade_m8", "x")],
        now=now, news=None, idle_minutes=2,
        subjects=["one"], stamps=[now - half + 60])
    check_true("just under the floor it is still forbidden",
               "may return to one of these" not in text)
    text = proactive._context_text(
        channel_name="model", people="jade_m8", lines=[("jade_m8", "x")],
        now=now, news=None, idle_minutes=3,
        subjects=["one"], stamps=[now - half - 60])
    check_true("just over it, it is offered back",
               "may return to one of these" in text)

    # And the check that refuses a repeat has to agree with the prompt
    # that offered the subject back. It did not: the prompt offered the
    # rested subjects and `_same_subject` then refused every one of them,
    # so the room stayed mute with a list of things it was allowed to
    # say and a rule saying it could not say them.
    import inspect

    src_text = inspect.getsource(proactive.decide_moment)
    check_true("the repeat check uses only the fresh subjects",
               "_rested_subjects(all_subjects, stamps, now)" in src_text)
    check_true("and it is computed before the loop that asks again",
               src_text.index("used = [s for s in all_subjects")
               < src_text.index("for attempt in range(2):"))

    # A subject with no age - a row from before this existed - is old
    # enough to say again, because the alternative is one that can
    # never be said.
    text = proactive._context_text(
        channel_name="model", people="jade_m8", lines=[("jade_m8", "x")],
        now=now, news=None, idle_minutes=10,
        subjects=subs, stamps=[])
    check_true("a subject with no age is offered back",
               "may return to one of these" in text)

    # And noting a subject again does not fill the window: it moves to
    # the front with a new age.
    channel = "subject-age-test"
    proactive.STATE.pop(channel, None)
    for subject in subs:
        proactive.note_subject(channel, subject)
    for i in range(9):
        proactive.note_subject(channel, f"later {i}")
    state = proactive.state_for(channel)
    check("only the last five are kept",
          len(state.subjects), proactive.SUBJECT_MEMORY)
    check_true("and their ages came with them",
               len(state.subject_stamps) == len(state.subjects))
    proactive.STATE.pop(channel, None)


    print()
    print("=" * 70)
    print("THE WINDOW IS BIGGER THAN THE ROTATION")
    print("=" * 70)

    # The live room, on the 4th of December: 89 unprompted lines in a day
    # and a half, and 49 of them the same five news stories said over. Jade's
    # "U YAPPIN ALOT" is in the log with it.
    #
    # The reason was arithmetic. The bot works through about six topics at
    # roughly twenty-minute intervals, so the same story comes round every
    # six to eight lines - and the repeat check compared the new line with
    # the last FIVE. The window was smaller than the rotation, so the line
    # the check was compared with was always the wrong one.
    # Forty, not sixteen. Sixteen covered two rotations, and the room
    # then showed a different shape: the bot re-opened two stories today
    # that it had answered the day before. The Khmer Rouge answer was
    # 24 of its own lines back - outside sixteen, inside forty - because
    # the room went quiet for a day and then had a whole conversation in
    # between. The window has to span conversations, not rotations.
    check("the window spans conversations", proactive.SAME_REMARK_WINDOW,
          40)
    check_true("and it is bigger than two rotations",
               proactive.SAME_REMARK_WINDOW
               > proactive.SUBJECT_MEMORY * 2)

    # And the checks actually use it, both of them: the model that reads the
    # line against the ones before it, and the word-level one.
    import inspect

    src_text = inspect.getsource(proactive._same_remark)
    check_true("the self-check uses the window",
               "[-SAME_REMARK_WINDOW:]" in src_text)
    check_true("and so does the word check",
               inspect.getsource(proactive.repeats).count(
                   "[-SAME_REMARK_WINDOW:]") >= 1)


def test_the_daughter_register_is_checked_not_asked_for():
    print()
    print("=" * 70)
    print("THE DAUGHTER REGISTER IS CHECKED, NOT ASKED FOR")
    print("=" * 70)

    # The prompt asks for the daughter register and the model occasionally
    # answers as a girlfriend, or as somebody taking a rise out of Jade.
    # Both were said live on the same afternoon, after the prompt had
    # already banned them twice - which is why the rule is now a check.
    from guard import dig_problem, partner_problem

    roster = [{"id": "909453181916938301",
               "name": "\U0001d6a3\U0001d629_\U0001d4be\U0001d4b8",
               "plain": "jade_m8"}]

    # The three lines the room actually got, and what was wrong with each.
    live = [
        ("wait jade_m8 is literally selling chat histories now",
         "it calls jade_m8 by their handle - they are 'em'"),
        ("is jade actually just sleeping all day or is that the "
         "girlfriend act", "it is in the partner register (girlfriend)"),
        ("i bet jade_m8 would actually like that jade ai thing, "
         "silence is her whole brand",
         "it calls jade_m8 by their handle - they are 'em'"),
    ]
    for line, want in live:
        ok, why = proactive.check_line(line, roster)
        check_true(f"{line[:40]!r} is not posted", not ok)
        check(f"and the reason is the right one", why, want)

    # And a name is not a handle. The room likes "maybe just clean the
    # lint out jade" and it is in the record; what she does not get
    # called is her username. Measured over the room's own 107 lines:
    # these checks refuse three of them and nothing else.
    for line in ("maybe just clean the lint out jade",
                 "clancy stepping down right before cutting four hundred "
                 "jobs is some timing, jade",
                 "what the heck is that sound"):
        ok, why = proactive.check_line(line, roster)
        check_true(f"{line[:40]!r} is still posted ({why})", ok)

    # The same two rules on the reply side, not only the unprompted one.
    check("a reply with neither says so",
          partner_problem("maybe just clean the lint out jade"), "")
    check_true("the partner register is named where it is",
               partner_problem("is that the girlfriend act") == "girlfriend")
    check_true("and so is the Vietnamese one",
               partner_problem("e khóc đi rồi anh ôm") == "anh ôm")
    check_true("a dig is named where it is",
               dig_problem("silence is her whole brand") == "her whole brand")
    check_true("and 'that's the X act' is a dig",
               "act" in dig_problem("is that the girlfriend act"))
    check("and a normal line has neither",
          dig_problem("that lint trap has not been touched in months"), "")

    # A line that says nothing about anybody has nothing to check.
    check("nothing in it means nothing wrong",
          partner_problem("") + dig_problem(""), "")



def test_the_repeat_check_reads_the_whole_line():
    print()
    print("=" * 70)
    print("THE REPEAT CHECK READS THE WHOLE LINE")
    print("=" * 70)

    # The live room, on the 5th of December. The bot re-opened the rabies
    # story as if it had never said it. It had said it the day before,
    # eight of its own lines back, in an answer 1141 characters long.
    #
    # The repeat check was fed the same thirty messages the classifier
    # reads, and every one of them cut to three hundred characters. The
    # words the repeat shares with that answer - "virus" at character
    # 342, "first" at 374 - live past the cut, so the check compared the
    # new line with the first quarter of the old one and found nothing in
    # common.
    answer = (
        "the Milwaukee protocol is the experimental rabies treatment from "
        "2004, made by Dr Rodney Willoughby at Children's Hospital of "
        "Wisconsin in Milwaukee. he put Jeanna Giese - bitten by a bat, "
        "sixteen years old, and already past the point any vaccine had "
        "ever worked - into a chemically induced coma while her own immune "
        "system started building antibodies, with ketamine, midazolam and "
        "ribavirin holding the virus down and suppressing brain activity "
        "so it could not damage her while she relearned to walk and talk. "
        "the first survivors came out of it nearly killed by the treatment "
        "itself and the numbers are murky: a handful of survivors out of "
        "about a hundred attempts, with everything from the preview to "
        "the patient's own account disagreeing on the details"
    )
    repeat = ("kinda wild they just put kids in a coma for rabies and hope "
              "the virus burns out first")

    # The answer is long enough that the shared words are past the cut.
    check_true("the answer is longer than the classifier's window",
               len(answer) > 300)
    for word in ("virus", "first"):
        check_true(f"and {word!r} is past character 300 in it",
                   answer.lower().find(word) > 300)

    # What the classifier's window holds of it, and what the whole
    # answer holds of it.
    short = [("the bot", answer[:300])]
    whole = [("the bot", answer)]
    check_true("the short feed does not see the repeat",
               not proactive.repeats(repeat, short))
    check_true("the whole answer does",
               proactive.repeats(repeat, whole))

    # And the caller that reads the room's record at full length is the
    # one that makes the difference. The signature takes it, and it falls
    # back to the classifier's window when it was not given any.
    import inspect

    params = inspect.signature(proactive.speak_once).parameters
    check_true("speak_once takes the bot's own lines at full length",
               "said_before" in params)
    check_true("and it is used by the check",
               "repeats(text, said_before)"
               in inspect.getsource(proactive.speak_once))



def test_a_refused_line_means_say_something_else():
    print()
    print("=" * 70)
    print("A REFUSED LINE MEANS SAY SOMETHING ELSE")
    print("=" * 70)

    # On the 5th of December the bot's own last decision in the room was
    # `dropped - it calls jade_m8 by their handle - they are 'em'`, and
    # after that it said nothing for the rest of the day. The handle
    # check was right; what was missing was anything to do after it.
    # Every subject the room had left was named after somebody's
    # username, so every line it could write was refused, and a refusal
    # meant silence.
    roster = [{"id": "909453181916938301",
               "name": "\U0001d6a3\U0001d629_\U0001d4be\U0001d4b8",
               "plain": "jade_m8"}]

    # The subjects the live database has, exactly as they were stored.
    stored = {
        "last_proactive": "1796462013",
        "last_decision": "dropped - it calls jade_m8 by their handle - "
                         "they are 'em'",
        "subjects": "jade_m8's silence - about: actually ai bet brand jade "
                    "jade_m8 silence thing whole@1796459928 | "
                    "jade_m8's history channel idea - about: call channel "
                    "history make need overthink text@1796462039",
    }

    # A subject is written the way the room writes the person.
    people = proactive._roster_terms(roster)
    clean = proactive.clean_subject("jade_m8's silence - about: jade_m8 "
                                    "silence thing", people)
    check_true("the subject is written with her term, not her handle",
               "jade_m8" not in clean and "em" in clean)

    # And the state carries its own people, so the repair works in a
    # process that never read the room from Discord.
    state = proactive.ChannelState()
    proactive._apply_state(state, stored)
    check("a state read with no people stored repairs nothing yet",
          sum(1 for s in state.subjects if "jade_m8" in s), 2)
    state.people = [f"{n}|{t}" for n, t in people]
    proactive._changed(state, "people")
    stored["people"] = proactive._state_fields(state)["people"]

    again = proactive.ChannelState()
    proactive._apply_state(again, stored)
    check_true("and the same state read back a second time is clean",
               not any("jade_m8" in s for s in again.subjects))
    check_true("every one of them can be said", all(
        proactive.check_line(s, roster)[0] for s in again.subjects))

    # And the structural half: a refusal re-asks the decision instead of
    # going quiet. The room's own behaviour is the proof - the rehearsal
    # that seeds this exact state runs the real speak_once.
    import inspect

    once = inspect.getsource(proactive.speak_once)
    check_true("a line is checked against every rule in one place",
               "_why_not(text)" in once)
    check_true("and a refusal asks the decision for something else",
               once.count("decide_moment(") >= 2)
    check_true("and the rewrite is checked again before it is said",
               once.count("_why_not(text)") >= 2)



def test_the_moment_decision_is_scored():
    print()
    print("=" * 70)
    print("THE MOMENT DECISION IS SCORED")
    print("=" * 70)

    # Liu et al. (2024), "Proactive Conversational Agents with Inner
    # Thoughts": 95% of a room's messages are self-selection, and a model
    # predicting the next speaker is at 12.1% there - against 69.7% on
    # turn-allocation. So who-speaks-next is the wrong instrument for the
    # unprompted line. What their subjects reported doing instead was
    # scoring a candidate thought on eight motivations before saying it:
    # relevance (77 mentions), information gap (33), balance (33),
    # coherence (30), dynamics (30), expected impact (23), urgency (14),
    # originality (16) - and the five levels are their words, from
    # "would not say it even if asked" to "would interrupt to say it".
    check("the floor is the paper's Neutral (lowered from High: High muted the room)",
          proactive.MOMENT_MOTIVATION, 3)
    check_true("the eight motivations are the eight they measured",
               len(proactive.MOTIVATIONS) == 8)
    check_true("relevance leads them", proactive.MOTIVATIONS[0] == "relevance")

    # The old two-part form still reads, because a form that stopped
    # working would be worse than one that lost its reason.
    check("the old form still reads",
          proactive._parse_moment_full("SPEAK join | a thought | -")[:3],
          ("join", "a thought", ""))

    # And the new one carries the score and the reason, in either order.
    for text, want in (
        ("SPEAK join | a thought | - | 5 | urgency", (5, "urgency")),
        ("SPEAK join | a thought | - | urgency 5", (5, "urgency")),
        ("SPEAK follow_up | the bank | - | relevance, 3", (3, "relevance")),
        ("SPEAK join | a thought | - | 2", (2, "")),
    ):
        _, _, _, score, why = proactive._parse_moment_full(text)
        check(f"{text[-24:]!r} reads its score and reason", (score, why), want)

    # Which is what the room asked for. Jade's "U YAPPIN ALOT" is in the
    # log next to 89 unprompted lines in a day, and the honest answer is a
    # floor rather than a cap: the cap already exists and this is what sits
    # under it.
    quiet = proactive._parse_moment_full("SPEAK join | a thought | - | 2 | dynamics")
    check_true("a 2 is below the floor", quiet[3] < proactive.MOMENT_MOTIVATION)
    say = proactive._parse_moment_full("SPEAK join | a thought | - | 5 | urgency")
    check_true("and a 5 is not", say[3] >= proactive.MOMENT_MOTIVATION)

    # And the prompt asks for them, so the score arrives at all.
    from proactive import MOMENT_PROMPT

    src = MOMENT_PROMPT
    check_true("the prompt asks for a score and a reason",
               "<1-5> | <which motivation>" in src)
    check_true("and it names the floor to the model",
               "the floor is 4" in src)



def test_the_moment_decision_is_told_what_she_already_read():
    print()
    print("=" * 70)
    print("THE DECISION IS TOLD WHAT SHE ALREADY READ")
    print("=" * 70)

    # The live room, on the 6th: six `proactive_read` rows one after
    # another between 05:22 and 05:32, every one of them the same
    # subject. `state.reads` held all six. No prompt ever saw the list -
    # `remember_read` promises "so the moment decision can be told what
    # she has already read today", and it was written and never read.
    import inspect

    src = inspect.getsource(proactive.decide_moment)
    check_true("the decision takes the list of reads",
               "reads=()," in src)
    check_true("and tells the model what it already knows",
               "You have already read these up" in src)
    check_true("and tells it not to look them up again",
               "Do not look any of them up again" in src)
    check_true("and to talk from what it read instead of going quiet",
               "talk about them from what you read" in src)

    # And both callers hand the list over, so neither the first look nor
    # the one after a refusal goes back to the same story.
    once = inspect.getsource(proactive.speak_once)
    check_true("the first decision is given the reads",
               once.count("reads=state.reads") >= 1)
    check_true("and so is the one after a refusal",
               once.count("reads=state.reads") >= 2)



def test_everything_she_reads_is_remembered():
    print()
    print("=" * 70)
    print("EVERYTHING SHE READS IS REMEMBERED")
    print("=" * 70)

    # The live room, on the eighth: fifteen `proactive_read` rows of the
    # same subject inside a quarter of an hour. `remember_read` was called
    # on the silent-read branch only - the branch the feature was invented
    # for - and every one of those fifteen came down the other path, the
    # lookup that arrives with a line instead of on its own. So the list
    # stayed empty, the next decision was never told, and it read the same
    # thing again.
    import inspect

    once = inspect.getsource(proactive.speak_once)
    # Every gather that keeps what it read is followed by remembering it.
    keeps = once.count("gather(query, channel_id=channel_id)")
    remembers = once.count("remember_read(channel_id, query)")
    check_true(f"each of the {keeps} lookups that keep is remembered",
               keeps == remembers and keeps >= 2)
    check_true("and it is remembered only when there was something to read",
               "if found:" in once)

    # And the list survives, which is the other half of it: a list in
    # memory is a list a deploy wipes.
    state = proactive.ChannelState()
    state.reads = ["cailon meaning in english", "lob u meaning"]
    proactive._changed(state, "reads")
    fields = proactive._state_fields(state)
    check_true("the reads are a stored field", "reads" in fields)
    back = proactive.ChannelState()
    proactive._apply_state(back, {"reads": fields["reads"]})
    check("and they come back as they went in", back.reads, state.reads)


def test_a_read_that_was_alreadydone_is_refused():
    print()
    print("=" * 70)
    print("A READ THAT WAS ALREADY DONE IS REFUSED")
    print("=" * 70)

    # The live room, on the eighth. The reads list was handed over to the
    # moment decision, the list held the previous read, the prompt named it
    # at the model - and the model read the same page four more times
    # inside a quarter hour. Being told and doing it anyway is the same
    # failure the daughter-register rules had, so it is checked here too.
    from proactive import _same_read

    reads = ["cailonma meaning"]
    for query in ("cailon meaning", "what does cailon mean",
                  "cailonma meaning", "cailon"):
        check_true(f"{query!r} is refused - it is the same read",
                   _same_read(query, reads))
    for query in ("elon musk x mail", "milwaukee protocol rabies",
                  "what is a borel measurable"):
        check_true(f"{query!r} is not", not _same_read(query, reads))

    # Spelling drift counts, which is what the room actually wrote: the
    # queries went "cailonma meaning" and then "what does cailon mean",
    # with not one word in common.
    check_true("a typo is the same read",
               _same_read("khmer rouge national bank",
                          ["the history of the khmer rouge economy"]))

    # But a short prefix is not a match - "ai" and "aiviz" are different
    # things, and a check that calls them the same would refuse every
    # lookup about anything.
    check_true("a short prefix is not a read",
               not _same_read("aiviz", ["ai"]))

    # And the check is wired into the decision, not just written: a
    # repeated read asks once more, like a repeated subject does.
    import inspect

    src = inspect.getsource(proactive.decide_moment)
    check_true("the decision checks the read as well as the subject",
               "_same_read(query, reads)" in src)
    check_true("and a repeated read asks again rather than being trusted",
               "was already read here" in src)



def test_a_cheap_quiet_is_an_opinion_not_the_verdict():
    print()
    print("=" * 70)
    print("A CHEAP QUIET IS AN OPINION, NOT THE VERDICT")
    print("=" * 70)

    # Three days of a talking room and an unprompted-silent bot. The
    # decision chain runs the cheap model first, and a QUIET from it ended
    # the whole decision - so the strongest model in the project never got
    # to weigh in on whether the room had anything worth saying. Replayed
    # against the room as it stood on the sixth, that is exactly what
    # happened: the small model said QUIET "nothing to connect to" and the
    # capable one was never asked.
    import inspect

    src = inspect.getsource(proactive.decide_moment)
    # The chain is (capable, cheap) now, so the first well-formed answer
    # decides - a QUIET from Super is final, and only an unusable answer
    # (decision is None) falls through to Bolt.
    check_true("the first well-formed answer decides, QUIET included",
               "MOMENT_MODELS[-1]" not in src
               and 'startswith("QUIET")' in src
               and "if not text:" in src)
    check_true("the chain has somewhere to fall to",
               len(proactive.MOMENT_MODELS) >= 2)

    # And the ordering is the measurement, not a preference. The cheap
    # model answered with malformed output twice on the room's own
    # contexts - `SPEAK 3 | ...` with the score where the kind belongs -
    # and it is also the slower of the two Nemotrons once the retry it
    # forces is counted. So the capable model decides and the cheap one
    # is the fallback for a failure.
    check("the capable model decides", proactive.MOMENT_MODELS[0],
          proactive.NVIDIA_MODEL)
    check("and the cheap one is the fallback", proactive.MOMENT_MODELS[-1],
          proactive.BOLT_MODEL)

    # Measured, so it does not have to be argued again:
    #
    #   bolt      2.4s  'SPEAK curious | initiating contact | ...'  malformed
    #   super-vl  0.4s  'QUIET The room is quiet and ...'           usable
    #   step-5   12.1s  ''                                          empty
    #
    # Step-5 is a reasoning model: at the 120-token budget this decision
    # runs at, it spends the whole budget reasoning and emits nothing.
    # It cannot be the decider, and it is not.
    check_true("the decision is not a reasoning model",
               "step" not in str(proactive.MOMENT_MODELS[0]).lower())



def test_the_floor_is_not_a_mute_switch():
    print()
    print("=" * 70)
    print("THE FLOOR IS NOT A MUTE SWITCH")
    print("=" * 70)

    # The score floor was 4 - the paper's "High" - because the room had said
    # "U YAPPING ALOT" at 89 unprompted lines in a day. The room then went
    # silent for days, because its register is affection and teasing and the
    # model scores a thought about "I lob u" as a 2: "only if there is a long
    # silence and nobody else seems to be taking the turn", which is a fair
    # description of the room the bot sits in. Every gate open, every
    # decision refused, and the log recording each one as "nothing worth
    # saying" so that nobody could see why.
    check("the floor is the paper's Neutral", proactive.MOMENT_MOTIVATION, 3)

    # And the reason is in the room's own record now, so a quiet room is
    # never invisible again.
    import inspect

    src = inspect.getsource(proactive.speak_once)
    check_true("the decision log says what the moment was scored",
               "was scored {score}" in src)
    check_true("and what the floor is", "the floor is" in src)
    check_true("and a decision that arrives with no score is still quiet",
               "nothing worth saying" in src)

    # The score rides with the decision rather than being thrown away at the
    # door, which is what made it unloggable before.
    import inspect as _i

    sig = _i.signature(proactive.decide_moment)
    check_true("the decision returns its score",
               "return kind, target, query, score, why"
               in inspect.getsource(proactive.decide_moment))



def test_the_example_check_measures_something():
    print()
    print("=" * 70)
    print("THE EXAMPLE CHECK MEASURES SOMETHING")
    print("=" * 70)

    # There used to be a second example check - "the subject swapped out" -
    # which refused a line sharing 60% of an example's words. Measured on
    # the room's own log it scored 83% for a line the bot wanted to say
    # ("ai labs pausing encryption research") and 83% for a genuine canned
    # echo of the same example. A metric that scores the thing it catches
    # and the thing it lets through at the same number has no signal in it.
    from prompts import proactive_examples

    # The examples are fragments now (see prompts.PROACTIVE_EXAMPLES), so
    # the historical 83%/83% measurement is against the old list. What
    # matters now: a real line in an old example's shape is said, and an
    # example echoed verbatim is still refused.
    example = proactive_examples("English")[0]
    real = "wait they actually told ai labs to pause encryption research? That's wild"

    ok, _ = proactive.check_line(real, [])
    check_true("the real line is said", ok)
    ok2, why = proactive.check_line(example, [])
    check_true("an example echoed back still is not", not ok2)
    check_true("and it is refused for the right reason",
               "word for word" in why)



def test_her_own_lines_have_one_shape_everywhere():
    print()
    print("=" * 70)
    print("HER OWN LINES HAVE ONE SHAPE EVERYWHERE")
    print("=" * 70)

    # The live room, on the eighth: `'tuple' object has no attribute
    # 'lower'` every other tick. `_said_before` returns (who, said) pairs -
    # which is what `repeats` reads - and the no-caller path produced bare
    # strings, which is what `_same_remark` reads. Both readers were right
    # and neither was served by guessing, so the pair reached a word-check
    # and the check died.
    import inspect

    once = inspect.getsource(proactive.speak_once)
    check_true("the caller's pairs are kept",
               "pairs.append((str(item[0]), str(item[1])))" in once)
    check_true("and so is a bare line",
               'pairs.append(("the bot", str(item)))' in once)
    check_true("her own lines are held separately for the self-check",
               "hers = [said for who, said in said_before" in once)

    # And the word-check takes either shape rather than dying on the one it
    # was not thinking of.
    pairs = [("the bot", "i said that already"), ("jade_m8", "hi")]
    plain = ["i said that already"]
    for label, given in (("pairs", pairs), ("bare lines", plain)):
        check_true(f"{label} do not crash the repeat check",
                   proactive.repeats("i said that already", given))

    # The repeat check still has to see the whole line - it was reading the
    # last forty of the bot's own lines, which is the fix that caught the
    # Khmer Rouge repeat.
    check("and the window spans conversations",
          proactive.SAME_REMARK_WINDOW, 40)


asyncio.run(main())


# Regression: the below-floor return in decide_moment yielded 7 values
# ("", "", "", score, why, 0, "") where every caller unpacks 5 - so every
# below-floor decision raised ValueError in speak_once and killed that tick
# (live in the logs since 2026-12-10, recorded as a tick error, recovered
# next minute, never noticed). This exercises that exact path.
async def _check_below_floor_return():
    import proactive as _p

    async def _fake_complete(model, messages, max_tokens=200, thinking=False):
        return "SPEAK join | a thought | - | 1 | dynamics"

    real = _p._complete
    _p._complete = _fake_complete
    try:
        out = await _p.decide_moment(
            bot_name="Lain", people="jade_m8, Lain", channel_name="model",
            lines=[("jade_m8", "hi lain")], now=1797400000.0,
            idle_minutes=30, subjects=[], stamps=[], reads=[])
    finally:
        _p._complete = real
    assert len(out) == 5, f"decide_moment returned {len(out)} values: {out!r}"
    assert out[0] == "" and out[3] == 1 and out[4] == "dynamics", out
    print("  ok   a below-floor decision returns 5 values with its score")


asyncio.run(_check_below_floor_return())

# A dated event that ended days ago must not be offered back to the
# model as a live subject. The room's log had "jade's exam tomorrow"
# repeated for days after the exam was over, because the context carried
# no time and rested subjects were offered back wholesale.
import time as _time

_now = _time.time()
_day = 86400
_old_lines = [
    ("jade_m8", "exam tomorrow, im nervous", _now - 5 * _day),
    ("the bot", "jade's exam tomorrow - good luck!", _now - 5 * _day + 60),
    ("jade_m8", "something new just happened", _now - 120),
]
_old_subs = ["jade's exam tomorrow - about: exams",
             "jade's exam tomorrow", "something new"]
_old_stamps = [_now - 5 * _day, _now - 5 * _day + 60, _now - 120]
_ctx = proactive._context_text(
    channel_name="model", people="Lain, jade_m8",
    lines=_old_lines, now=_now, idle_minutes=2,
    subjects=_old_subs, stamps=_old_stamps)
check_true("the context states the current local time",
           "Current local time:" in _ctx)
check_true("each line carries when it was said",
           "[5d ago]" in _ctx and "[2m ago]" in _ctx)
check_true("an ended event is not offered back as a subject",
           "jade's exam tomorrow - about: exams" not in _ctx
           and "may return to one of these" not in _ctx)
check_true("the current subject is still there",
           "something new" in _ctx)
check_true("a detector-facing timed line is tolerated by _balanced",
           len(proactive._balanced(_old_lines)) == 3)

# Context improvements: who is actually active now, and whether the
# bot's own unprompted lines have been ignored. Both are cheap facts the
# tick already knows; until now the model was never told either, so it
# opened new conversations into a room that had stopped answering and
# aimed lines at people who had not spoken in days.
_ctx_now = _time.time()
_ctx_lines = [
    ("jade_m8", "exam last week", _ctx_now - 5 * _day),
    ("Damian", "vợ t mới bị liệt rồi lain", _ctx_now - 180),
]
_ctx = proactive._context_text(
    channel_name="model", people="Lain, jade_m8",
    lines=_ctx_lines, now=_ctx_now, idle_minutes=3,
    ignored=2)
check_true("recent activity names only those who spoke recently",
           "Recently active (last 15 min): Damian." in _ctx
           and "jade_m8" not in _ctx.split("Recently active")[1].split(".")[0])
check_true("the model is told its unprompted lines went unanswered",
           "2 unprompted conversations in a row with no answer" in _ctx)
_ctx2 = proactive._context_text(
    channel_name="model", people="Lain, jade_m8",
    lines=_ctx_lines, now=_ctx_now, idle_minutes=3, ignored=0)
check_true("with no ignored lines there is no unanswered warning",
           "unprompted conversations" not in _ctx2)

# The line-writing prompt takes the same timed lines without crashing and
# states the current time.
from prompts import build_proactive_turn
_turn = build_proactive_turn(bot_name="Lain", lines=_ctx_lines)
check_true("the line-writing context carries the current time",
           "Current local time:" in _turn)
check_true("and the age of each room line", "[5d ago]" in _turn
           and "[3m ago]" in _turn)

# Topic-based context: related lines go together, and the answer focuses
# on the topic the message belongs to instead of a flat chronological wall.
import topics as _topics
from context import topic_context_block as _topic_block
from datetime import datetime, timezone as _tz

_t_now = _time.time()
_t_items = [
    ("Lain", "hows the market", _t_now - 600),
    ("the bot", "vn-index closed down 2.15% today", _t_now - 590),
    ("Lain", "hows the weather", _t_now - 400),
    ("the bot", "basically dry all day, 12% rain", _t_now - 390),
    ("Lain", "why is jade so cute", _t_now - 100),
]
_t_topics = _topics.cluster(_t_items)
check_true("related market lines cluster together",
           any("market" in t.label and len(t.messages) >= 2 for t in _t_topics))
check_true("the weather exchange is its own topic",
           any("weather" in t.label and len(t.messages) >= 2 for t in _t_topics))
check_true("focus picks the matching topic",
           "cute" in (_topics.focus("why is jade so cute", _t_topics).label or ""))

_t_hist = [
    {"role": "assistant" if _who == "the bot" else "user",
     "name": _who, "content": t,
     "created_at": datetime.fromtimestamp(w, tz=_tz.utc).isoformat()}
    for _who, t, w in _t_items
]
_blk = _topic_block(_t_hist, "hows the market")
check_true("the answer context names the related topic",
           "market" in _blk and "vn-index" in _blk)
check_true("and keeps other topics out of the focused lines",
           "12% rain" not in _blk)
check_true("and skips status lines", "Searching the web" not in _blk)
_ctx_topic = proactive._context_text(
    channel_name="model", people="Lain, jade_m8", lines=_t_items,
    now=_t_now, idle_minutes=2)
check_true("the moment context groups related lines into topics",
           "Topics in this room (related lines go together):" in _ctx_topic)

# Group-conversation cadence: learn the silence that ends a conversation
# from the room's own gaps, and carry its opening problem into the answer.
import cadence as _cadence

_t0 = _time.time()
_dialogue = [
    ("jade_m8", "can we use stochastic processes for the exam problem?",
     _t0 - 900),
    ("Lain", "wait which exam are we talking about", _t0 - 840),
    ("jade_m8", "the biostat one, how do we model the arrivals",
     _t0 - 780),
    ("Lain", "poisson process i think, let me check the rate", _t0 - 720),
    ("jade_m8", "ok good", _t0 - 660),
]
_gap, _ev = _cadence.learn_end_gap(_dialogue)
check_true("learn_end_gap returns a bounded positive span",
           0 < _gap <= _cadence.MAX_END_GAP)
check_true("and reports the evidence it used", "samples" in _ev)
_mid = _cadence.current(_dialogue, now=_dialogue[-1][2] + 60,
                        end_gap=_cadence.DEFAULT_END_GAP)
check("a group conversation is not ended while they are talking",
      _mid.ended, False)
check("and it knows more than one person is in it", _mid.humans, 2)
check_true("and it remembers the opening problem",
           "stochastic processes" in _mid.initial_problem)
_done = _cadence.current(_dialogue, now=_dialogue[-1][2] + _cadence.DEFAULT_END_GAP + 30,
                         end_gap=_cadence.DEFAULT_END_GAP)
check("the conversation ends after the learned silence", _done.ended, True)
check_true("with the same initial problem ready to solve",
           "stochastic processes" in _done.initial_problem)
_ctx_end = proactive._context_text(
    channel_name="model", people="Lain, jade_m8",
    lines=_dialogue[:3], now=_done.ended_at,
    initial_problem=_done.initial_problem)
check_true("the moment decision is told to solve the initial problem",
           "The conversation just finished. Its opening problem was:" in _ctx_end
           and "give a solution" in _ctx_end)

# The live deploy broke with "decide_moment() got an unexpected keyword
# argument 'initial_problem'" because the unit tests only called
# _context_text directly, never the real call chain. Exercise it here.
async def _check_decide_moment_initial_problem():
    import proactive as _p

    seen = []

    async def _fake_complete(model, messages, max_tokens=120, thinking=False):
        seen.append(messages[0]["content"])
        return "QUIET - nothing worth saying"

    real = _p._complete
    _p._complete = _fake_complete
    try:
        await _p.decide_moment(
            bot_name="Lain", people="Lain, jade_m8",
            channel_name="model", lines=[("Lain", "hi", _time.time())],
            now=_time.time(), initial_problem="how do we model the arrivals")
    finally:
        _p._complete = real
    check_true("decide_moment accepts initial_problem and passes it to the prompt",
               seen and "how do we model the arrivals" in seen[0])


asyncio.run(_check_decide_moment_initial_problem())

# Chat speed distinguishes a live group conversation from isolated lines.
_rate, _rev = _cadence.learn_active_rate(_dialogue)
check_true("learn_active_rate returns a bounded positive speed",
           0 < _rate <= 4.0)
check_true("and reports how many windows it measured", "samples" in _rev)
_fast = _cadence.current(_dialogue, now=_dialogue[-1][2] + 10,
                         end_gap=_cadence.DEFAULT_END_GAP,
                         active_rate=_cadence.DEFAULT_ACTIVE_RATE)
check_true("a fast multi-speaker exchange counts as a live conversation",
           _fast.group_active and _fast.speed["rate"] >= _cadence.DEFAULT_ACTIVE_RATE)
check_true("and it carries the opening problem to solve later",
           "stochastic processes" in _fast.initial_problem)
_sparse = _cadence.current(
    [("jade_m8", "hi", _t0 - 3600), ("Lain", "hello", _t0 - 1800)],
    now=_t0 - 1700, end_gap=_cadence.DEFAULT_END_GAP)
check("two sparse messages are not a conversation",
      _sparse.group_active, False)

# Who is speaking matters, not just how many speakers: one person firing
# off rapid messages (346 such windows in 38 days of #model) is as busy as
# a two-person exchange, and interjecting is the same mistake.
_who_now = _time.time()
_rapid = [
    ("Lain", "But statistically speaking...", _who_now - 240),
    ("Lain", "How about ovulation", _who_now - 180),
    ("Lain", "Hmm whats the affect of ovulation", _who_now - 120),
    ("Lain", "Search online to see do industry even value those two",
     _who_now - 60),
]
_c_rapid = _cadence.current(_rapid, now=_who_now)
check("one fast speaker counts as an active conversation",
      _c_rapid.group_active, True)
check("and the dominant speaker is recorded",
      _c_rapid.speed["dominant"], "Lain")
check("with their message count", _c_rapid.speed["dominant_msgs"], 4)
_c_other = _cadence.current(
    [("Lain", "<@1149116503006924850> hows the market", _who_now - 180),
     ("Lain", "<@1149116503006924850> gimme numbers", _who_now - 120)],
    now=_who_now)
check("talking to another bot also keeps the bot out",
      _c_other.group_active, True)
check_true("and the other-bot address is detected",
           _c_other.speed["to_other_bot"])

# Research-backed detector improvements:
#  * Full-Duplex-Bench (arXiv 2503.04721) "pause handling": a silent pause
#    while somebody is typing is NOT a transition-relevance place.
#  * When2Speak (arXiv 2605.05626): track FIR (false interruptions) and
#    MIR (missed interventions) separately on this room's own history.
#  * The live learner bug: load_state clears state.dirty, so learned
#    cadence fields must be marked dirty AFTER load_state, not before.
_typing_now = _time.time()
_typing_lines = [
    ("jade_m8", "can we use stochastic processes for the exam problem?",
     _typing_now - 900),
    ("Lain", "wait which exam are we talking about", _typing_now - 840),
    ("jade_m8", "the biostat one, how do we model the arrivals",
     _typing_now - 780),
]
_c_quiet = _cadence.current(
    _typing_lines, now=_typing_lines[-1][2] + _cadence.DEFAULT_END_GAP + 30,
    typing=0)
check("after the learned silence with nobody typing, the conversation ended",
      _c_quiet.ended, True)
_c_typing = _cadence.current(
    _typing_lines, now=_typing_lines[-1][2] + _cadence.DEFAULT_END_GAP + 30,
    typing=1)
check("a typing person keeps the turn open past the end gap",
      _c_typing.ended, False)
check("and the room stays active while they are typing",
      _c_typing.group_active, True)

_st_typing = proactive.state_for("test-typing-gate")
_st_typing.last_human = _typing_now - 1000
_st_typing.end_gap = _cadence.DEFAULT_END_GAP
_st_typing.last_proactive = 0.0
_st_typing.day = _time.strftime("%Y-%m-%d", _time.localtime(_typing_now))
_st_typing.today = 0
_st_typing.loaded = True
check("gate opens once the learned silence has passed",
      proactive.gate("test-typing-gate", now=_typing_now, typing=0)[0], True)
check("gate refuses a turn while somebody is typing",
      proactive.gate("test-typing-gate", now=_typing_now, typing=1)[0], False)

_scores = _cadence.detector_scores([
    ("Lain", "hello", _typing_now - 1000),
    ("the bot", "unprompted remark nobody answered", _typing_now - 900),
    ("Lain", "hey lain, what is 2+2", _typing_now - 250),
    ("the bot", "4", _typing_now - 230),
])
check("FIR counts an unanswered unprompted line as a false interruption",
      _scores["fir"], 1.0)
check("MIR counts an answered direct call as not missed",
      _scores["mir"], 0.0)
_scores_missed = _cadence.detector_scores([
    ("Lain", "hey lain, what is 2+2", _typing_now - 500),
])
check("MIR counts an unanswered direct call as a missed intervention",
      _scores_missed["mir"], 1.0)

# Learner order regression: state.dirty must survive load_state.
_old_get = storage.db_get_proactive_state
_old_set = storage.db_set_proactive_state
_written = {}
storage.db_get_proactive_state = lambda cid: {}
storage.db_set_proactive_state = lambda cid, fields: _written.update(fields)
try:
    _st_order = proactive.state_for("test-order-gate")
    _st_order.loaded = False
    asyncio.run(proactive.load_state("test-order-gate"))
    _st_order.end_gap = 330.0
    proactive._changed(_st_order, "end_gap")
    asyncio.run(proactive.save_state("test-order-gate"))
finally:
    storage.db_get_proactive_state = _old_get
    storage.db_set_proactive_state = _old_set
check("learned end_gap is persisted when marked dirty after load_state",
      _written.get("end_gap"), "330.0")

# DiscussLLM intervention taxonomy when solving an opening problem.
async def _check_discussllm_prompt():
    seen = []
    async def _fake(model, messages, max_tokens=120, thinking=False):
        seen.append(messages[0]["content"])
        return "QUIET - nothing worth saying"
    real = proactive._complete
    proactive._complete = _fake
    try:
        await proactive.decide_moment(
            bot_name="Lain", people="Lain, jade_m8", channel_name="model",
            lines=_typing_lines, now=_typing_now,
            initial_problem="how do we model the arrivals")
    finally:
        proactive._complete = real
    check_true("ended-conversation decision is narrowed to value-adding interventions",
               seen and "factual correction" in seen[0]
               and "Do NOT choose check_in" in seen[0])

asyncio.run(_check_discussllm_prompt())

print()
print("=" * 70)
print(f"{PASSED}/{PASSED + len(FAILED)} checks passed")
if FAILED:
    for f in FAILED:
        print(f"  FAILED: {f}")
    sys.exit(1)
print("ALL GREEN")
