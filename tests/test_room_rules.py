"""What the room asked for, and what the bot does about it.

The complaint this checks comes out of the room's own log.

  * The bot said something nobody asked for, again and again, and every
    restart started the flood over: the bot's memory of having spoken
    lived in memory only, and memory does not survive a deploy. Forty
    unprompted messages in two hours, all of them caused by restarts.

  * Somebody said "stop ur gibbering" and the bot kept talking. Somebody
    said "just talk in english" and the bot answered in English once and
    then went back to Vietnamese. Both are things people said in the
    room, and neither was in the code.

  * The bot called Jade "anh" - she is "em" - and one of its lines mixed
    the two: "e có sướng đấy chứ a".

  * Somebody asked what somebody in the room was mad about, and the bot
    searched the web for it. The answer was in the room.

So five things are checked here:

  * the bot's own record of a room survives a restart;
  * a room can only get so many unprompted lines in an hour, and the
    wait grows when nobody answers;
  * "stop" makes the bot quiet, and an explicit language request holds;
  * the kinship terms are checked - the wrong one, and two in one line;
  * and a question about the room is answered from the room.

Nothing here touches the network.

    python tests/test_room_rules.py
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

# A room of the test's own. Not the room the bot is really in: this file
# exercises the state the bot keeps about a room, and a test must never
# write over what the live bot is doing - the language somebody asked
# for, the count of lines nobody answered, the time of the last line.
# That happened once: the live record came back with a language from 1970
# and a counter of one, both of them a test's values.
#
# The number is not a Discord id - no id is that short - so a stray write
# cannot land in a real room either.
ROOM = "123456789"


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


def _fresh_room():
    """A room with no history at all, in memory and in the database."""
    proactive.STATE.pop(ROOM, None)
    return proactive.state_for(ROOM)


# ---------------------------------------------------------------------------
# The state that survives a restart
# ---------------------------------------------------------------------------

async def test_the_state_survives_a_restart():
    print()
    print("=" * 70)
    print("THE STATE THAT SURVIVES A RESTART")
    print("=" * 70)

    stored = {}

    async def fake_get(channel_id):
        return dict(stored.get(channel_id) or {})

    async def fake_set(channel_id, fields):
        stored[channel_id] = dict(fields)

    old_get = storage.db_get_proactive_state
    old_set = storage.db_set_proactive_state
    storage.db_get_proactive_state = fake_get
    storage.db_set_proactive_state = fake_set
    try:
        state = _fresh_room()
        state.last_proactive = 1700000000.0
        state.ignored = 2
        state.subjects = ["the anime thing", "the weather"]
        state.subject_stamps = [1699999000.0, 1700000000.0]
        state.silenced_until = 1700003600.0
        state.language = "English"
        state.language_until = 1700010000.0
        state.hour_stamps = [1700000000.0, 1700000100.0]
        state.last_decision = "said - the deadline slipped again"
        state.last_decision_at = 1700000200.0
        state.dirty = set(proactive._STATE_FIELDS)

        await proactive.save_state(ROOM)
        check_true("the state was written", ROOM in stored)

        # The restart: the memory is gone, the database is not.
        proactive.STATE.pop(ROOM, None)
        state = await proactive.load_state(ROOM)
        check("the last unprompted line survived", state.last_proactive,
              1700000000.0)
        check("the count of unanswered lines survived", state.ignored, 2)
        check("the subjects survived", state.subjects,
              ["the anime thing", "the weather"])
        check("and their ages came back with them",
              state.subject_stamps, [1699999000.0, 1700000000.0])
        check("the silence survived", state.silenced_until, 1700003600.0)
        check("the language survived", state.language, "English")
        check("the burst count survived", len(state.hour_stamps), 2)
        check("the last decision survived", state.last_decision,
              "said - the deadline slipped again")

        # And it is written back the same way it was read.
        stored.clear()
        state.dirty = set(proactive._STATE_FIELDS)
        await proactive.save_state(ROOM)
        check("the stored fields are plain values",
              stored[ROOM]["ignored"], "2")
        check("the subjects are stored as one string, each with its age",
              stored[ROOM]["subjects"],
              "the anime thing@1699999000 | the weather@1700000000")
        check("the decision is stored as a string",
              stored[ROOM]["last_decision"], "said - the deadline slipped again")

        # A row written before subjects carried their age: the subject
        # reads, and it is treated as old enough to say again - the
        # safer of the two, because the alternative is a subject that
        # can never be said.
        stored.clear()
        await storage.db_set_proactive_state(ROOM, {"subjects":
                                            "the old thing | the other"})
        proactive.STATE.pop(ROOM, None)
        state = await proactive.load_state(ROOM)
        check("a row from before the ages reads as subjects",
              state.subjects, ["the old thing", "the other"])
        check("and reads as old, so it can be said again",
              state.subject_stamps, [0.0, 0.0])

        # Only what changed is written, so a room that is behaving itself
        # does not make a request per field for every message.
        stored.clear()
        state.dirty = set()
        await proactive.save_state(ROOM)
        check("nothing changed, nothing is written", stored, {})
    finally:
        storage.db_get_proactive_state = old_get
        storage.db_set_proactive_state = old_set


async def test_there_is_no_cap_on_how_often_it_speaks():
    print()
    print("=" * 70)
    print("NO CAP ON HOW OFTEN IT SPEAKS")
    print("=" * 70)

    state = _fresh_room()
    state.last_human = 1.0
    state.last_proactive = 1.0
    now = 100000.0

    # Four unprompted lines in the last hour is not a reason to stop.
    # The bot is not a quota: the gap and the backoff decide, and the
    # room can ask it to stop.
    state.hour_stamps = [now - 600, now - 400, now - 200, now - 100]
    state.ignored = 0
    state.last_proactive = now - 11 * 60
    ok, why = proactive.gate(ROOM, now=now)
    check_true("four lines in an hour does not stop it", ok)

    # The gap still does.
    state.last_proactive = now - 5 * 60
    ok, why = proactive.gate(ROOM, now=now)
    check_true("but the gap still does", not ok)
    check_true("and the reason says so", "minutes since the last one" in why)


async def test_the_wait_grows_when_nobody_answers():
    print()
    print("=" * 70)
    print("THE WAIT GROWS WHEN NOBODY ANSWERS")
    print("=" * 70)

    state = _fresh_room()
    state.last_human = 1.0
    now = 100000.0

    # The bot says something nobody asked for.
    proactive.note_proactive(ROOM, now)
    check("it is waiting for an answer", state.awaiting_reply, now)

    # Somebody says something that was for somebody else. That is not an
    # answer, and the wait does not end.
    proactive.note_reply(ROOM, answered=False)
    check("a message that was not for the bot is not an answer",
          state.awaiting_reply, now)
    check("and it does not clear the count", state.ignored, 0)

    # The window runs out: the line was ignored, and the next attempt
    # waits twice as long.
    later = now + (proactive.PROACTIVE_REPLY_WINDOW_MINUTES * 60) + 1
    proactive.awaiting_reply(ROOM, later)
    check("the unanswered line is counted", state.ignored, 1)
    check("and the bot stops waiting", state.awaiting_reply, 0.0)

    state.last_proactive = later
    gap = proactive.PROACTIVE_MIN_GAP_MINUTES
    ok, why = proactive.gate(ROOM, now=later + gap * 60 - 60)
    check_true("the next attempt waits longer than the usual gap", not ok)
    check_true("and the reason says how long", str(gap * 2) in why)

    # A message that was for the bot does end the wait.
    proactive.note_reply(ROOM, answered=True)
    check("an answer clears the wait", state.awaiting_reply, 0.0)
    check("and the count", state.ignored, 0)


async def test_the_room_can_stop_the_bot():
    print()
    print("=" * 70)
    print("THE ROOM CAN STOP THE BOT")
    print("=" * 70)

    check_true("'shut up' is a stop request",
               proactive.stop_request("shut up"))
    check_true("'stop talking' is a stop request",
               proactive.stop_request("stop talking"))
    check_true("'stop ur gibbering' is a stop request",
               proactive.stop_request("stop ur gibbering"))
    check_true("'ngậm lại' is a stop request",
               proactive.stop_request("ngậm lại"))
    check_true("'đừng nói nữa' is a stop request",
               proactive.stop_request("đừng nói nữa"))
    check_true("a mention does not hide it",
               proactive.stop_request("<@123> stop talking"))

    check_true("an ordinary remark is not",
               not proactive.stop_request("mệt quá đi"))
    check_true("a question is not", not proactive.stop_request("what now?"))
    check_true("'stop the music' is not",
               not proactive.stop_request("stop the music"))

    state = _fresh_room()
    state.last_human = 1.0
    state.last_proactive = 1.0
    now = 100000.0

    until = proactive.silence(ROOM, now=now)
    check("the silence lasts an hour by default",
          int(until - now), proactive.PROACTIVE_SILENCE_MINUTES * 60)

    ok, why = proactive.gate(ROOM, now=now + 60)
    check_true("the bot does not speak while it is quiet", not ok)
    check_true("and the reason says so", "quiet" in why)

    ok, why = proactive.gate(ROOM, now=until + 60)
    check_true("and it speaks again when the window is over", ok)


async def test_the_room_can_ask_for_a_language():
    print()
    print("=" * 70)
    print("THE ROOM CAN ASK FOR A LANGUAGE")
    print("=" * 70)

    check("'just talk in english' asks for English",
          proactive.language_request("Just talk in english, ur so bad at "
                                     "vietnamese lain"), "English")
    check("'speak in English' asks for English",
          proactive.language_request("speak in English please"), "English")
    check("'nói tiếng anh đi' asks for English",
          proactive.language_request("nói tiếng anh đi"), "English")
    check("'nói tiếng việt' asks for Vietnamese",
          proactive.language_request("nói tiếng việt đi"), "Vietnamese")
    check("an ordinary message asks for nothing",
          proactive.language_request("mệt quá đi"), "")

    state = _fresh_room()
    now = 100000.0
    proactive.set_language(ROOM, "English", now=now)
    check("the request is remembered", proactive.current_language(ROOM, now),
          "English")
    check("it holds for a while",
          proactive.current_language(ROOM, now + 60 * 30), "English")
    check("and then it lets go",
          proactive.current_language(
              ROOM, now + proactive.PROACTIVE_LANGUAGE_MINUTES * 60 + 1), "")

    # The unprompted lines follow it too, not just the replies.
    lines = [("Jade", "mệt quá đi"), ("Damian", "ngủ đi")]
    check("the room's own language is Vietnamese",
          proactive._language(lines), "Vietnamese")
    check("but an explicit request wins",
          proactive._language(lines, "English"), "English")


async def test_the_kinship_terms_are_checked():
    print()
    print("=" * 70)
    print("THE KINSHIP TERMS ARE CHECKED")
    print("=" * 70)

    from guard import kinship_mix, kinship_problem, kinship_wrong_person

    # The lines from the room's log.
    check("calling Jade 'anh' is wrong",
          kinship_problem("jade m8 anh cười gì vậy", "em"), "'Anh'")
    check("mixing 'e' and 'a' is wrong",
          kinship_problem("e có sướng đấy chứ a", "em"),
          "'Em' and 'Anh'")
    check("and mixing them the other way round is wrong too",
          kinship_mix("lông đen xinh nhất a e ơi"), "'Anh' and 'Em'")
    check("calling Damian 'em' is wrong",
          kinship_problem("em ơi, kể mình nghe", "anh"), "'Em'")
    check("'chị' belongs to nobody",
          kinship_problem("chị ấy cứ ngồi nghỉ đi", "em"), "'Chị'")

    # And the lines that were right.
    check("the right term is left alone",
          kinship_problem("mình giúp em nhé", "em"), "")
    check("a third-person mention is left alone",
          kinship_problem("mình nghĩ anh ấy chỉ đang bận thôi", "em"), "")
    check("the English article is left alone",
          kinship_problem("mình đọc a study về cái này", "em"), "")

    # A line that names somebody and calls them the wrong thing.
    check("a line that names Jade and calls her 'anh' is wrong",
          kinship_wrong_person("jade m8 anh cười gì vậy",
                               [("jade_m8", "em")]),
          "it calls jade_m8 the wrong thing - they are 'em'")
    check("a line that names Jade and calls her 'em' is right",
          kinship_wrong_person("jade_m8 em cười gì vậy",
                               [("jade_m8", "em")]), "")


async def test_a_follow_up_in_a_thread_the_bot_is_in():
    print()
    print("=" * 70)
    print("A FOLLOW-UP IN A THREAD THE BOT IS IN")
    print("=" * 70)

    # Jade's complaint: she has to call "lainnnn" to get an answer.
    # Measured over the whole room: 122 questions were asked without
    # naming the bot, and 75 of them were never answered. Among them
    # "How about convex functions" - asked right after the bot had
    # explained stochastic processes at length.
    #
    # This is not a judgement, so it is not the model's.
    import presence

    roster = [{"id": "909453181916938301", "name": "jade_m8",
               "plain": "jade_m8"},
              {"id": "1499211380052721684", "name": "Lain", "plain": "Lain"}]
    jade = "909453181916938301"

    class M:
        def __init__(self, text):
            self.content = text
            self.id = f"fu-{abs(hash(text)) % 99999}"
            self.author = type("A", (), {"bot": False, "id": jade,
                                         "name": "jade_m8",
                                         "display_name": "jade_m8"})()
            self.reference = None

    recent = [("jade_m8", "Applications of stochastic process"),
              ("the bot", "Applications of stochastic processes are used in..."),
              ("jade_m8", "How about extremal events")]

    async def go(text, spoke):
        return await presence.decide(
            M(text), is_dm=False, shared=True,
            bot_user_id="1569644550899630112", bot_names=("lain", "lain2"),
            bot_message_ids=set(), chat_on=True, roster=roster,
            author_name="jade_m8", roster_line="jade_m8, Lain",
            bot_name="Lain", recent=recent, reply_to="",
            bot_spoke_seconds=spoke, awaiting_reply_seconds=None,
            final=True, cache_extra=f"fu:{abs(hash(text)) % 9999}")

    # The thread continues, the bot just spoke, and the next message is a
    # question with an answer in it: it is for the bot.
    for text in ("How about convex functions",
                 "What is cathode and anode, whats the difference between them?",
                 "Why trump got a good negotiation but the market is down",
                 "What happened to the bank and the KHR?"):
        decision = await go(text, 60)
        check_true(f"{text[:38]!r} is answered when the bot just spoke",
                   decision.reply)
        check_true("and it is a question, not a deep job",
                   decision.shape == "question")

    # The question word goes at the front, or the message carries a
    # question mark. Measured on the labelled set: allowing it anywhere
    # caught "v la h chi can cho them nguoi approve" - Jade talking to
    # Damian about an approval - because "can" is an English modal
    # inside a Vietnamese sentence.
    decision = await go("v la h chi can cho them nguoi approve", 60)
    check_true("a question word in the middle of a Vietnamese sentence "
               "is not a shape",
               not decision.reply)
    # And the gate and the front-word test are both needed: the gate
    # alone lets the "can" through, and the front word alone lets
    # "=))))???" through on its question mark.
    check_true("the gate is what refuses a message with no letters",
               not presence.question_shaped("=))))???"))

    # And the reactions, with the same setting - which is the whole
    # difference between this and "stop ur gibbering". The gate stands in
    # front of them: no letters, or nothing asked.
    for text in ("=))))???", "Lol", "=)))))))))))))", "ukm",
                 "Im yappin alot", "Thats the point", "ok", "yes"):
        decision = await go(text, 60)
        check_true(f"{text[:34]!r} is still left alone",
                   not decision.reply)

    # After an hour it is a new conversation, not a continuation.
    decision = await go("How about convex functions", 3600)
    check_true("an hour later it is not a follow-up",
               not decision.reply
               or "goes on what" not in (decision.reason or ""))

    # And the window is a setting, so the room can have a different one.
    check("the window is twenty-five minutes",
          int(presence.FOLLOW_UP_SECONDS), 1500)


async def test_the_room_is_read_before_the_web():
    print()
    print("=" * 70)
    print("THE ROOM IS READ BEFORE THE WEB")
    print("=" * 70)

    from prompts import turn_note

    note = turn_note()
    check_true("the rule is in the note", "do not search for it" in note)
    check_true("and it says where the answer is",
               "answered from the conversation above" in note)

    # And the language the room asked for is in the note too.
    note = turn_note(language="English")
    check_true("the language request is in the note",
               "asked for English" in note)


# The eleven lines the bot said in a row on the 29th of November. Every
# one of them was a different sentence about the same remark.
STREAM = [
    "mấy bài về AI 2024 đọc xong thấy hù hù quá đấy, toàn nói chung chung mà không có",
    "mấy bài về AI âm nhạc cũng vậy, toàn nói lớn mà không có gì mới =))))",
    "chứ bài nào cũng nói lớn mà không có gì mới hết =))",
    "mấy nghệ thuật số mấy giờ cũng thế, toàn nền tảng blockchain rối mà không biết c",
    "mấy công cụ video sinh lại cũng thế, nói lớn lắm mà xong chỉ có vài giây mà khôn",
    "mấy video dài giờ lại viral hơn clip ngắn, lạ thật =))",
    "cái leaderboard AI hôm nay thấy nó xìng xìng lắm sao =))))))))))))",
    "mấy đứa làm nhạc bằng AI nghe có vẻ dễ quá, mà sao nghe vẫn lạ vậy =))",
    "cái nhạc AI nghe như thiếu cái linh hồn gì đó, lạ thật =))",
    "mấy đứa vẽ tranh bằng AI thế nào, nó cũng có vẻ thiếu cái gì đó vậy =))",
    "clip AI cũng thế, nhìn vài giây là thấy lạ lạ =))",
]


def test_the_same_remark_is_caught():
    print()
    print("=" * 70)
    print("THE SAME REMARK, IN A NEW SENTENCE")
    print("=" * 70)

    from proactive import same_story, topic_words

    # The words of a line are the ones that name what it is about.
    check_true("the furniture is left out",
               "mấy" not in topic_words("mấy bài về AI"))
    check_true("and the subject is kept",
               "ai" in topic_words("mấy bài về AI"))
    check_true("and so is the Vietnamese",
               "nhạc" in topic_words("cái nhạc AI nghe lạ thật"))

    # Two lines about the same thing.
    check_true("the same story is caught",
               same_story(STREAM[1], STREAM[0]))
    check_true("and another one",
               same_story(STREAM[8], STREAM[7]))
    check_true("even with different words",
               same_story("mấy bài về AI phim ảnh cũng thế, toàn nói lớn mà "
                          "không có gì mới", STREAM[1]))

    # A line about something else is not caught.
    check_true("a different story is left alone",
               not same_story("cái deadline nó lùi hoài vậy, lạ thật",
                              STREAM[0]))
    check_true("and another",
               not same_story("mình thấy con mèo nhà e ngủ suốt",
                              STREAM[8]))

    # And the check is used on the bot's own recent lines.
    from proactive import repeats

    room = [("Jade", "mệt quá đi"),
            ("the bot", "mấy bài về AI 2024 đọc xong thấy hù hù quá đấy"),
            ("the bot", "mấy bài về AI âm nhạc cũng vậy, toàn nói lớn mà không có gì mới"),
            ("the bot", "cái nhạc AI nghe như thiếu cái linh hồn gì đó, lạ thật")]
    check_true("a line that says the same thing again is dropped",
               repeats("mấy bài về AI âm nhạc cũng vậy, toàn nói lớn mà không "
                       "có gì mới", room))
    check_true("and the same story in other words",
               repeats("mấy bài về AI phim ảnh cũng vậy, toàn nói lớn mà không "
                       "có gì mới", room))
    check_true("a line about something else is fine",
               not repeats("cái deadline nó lùi hoài vậy, lạ thật", room))


def test_the_subject_is_what_the_line_was_about():
    print()
    print("=" * 70)
    print("THE SUBJECT IS WHAT THE LINE WAS ABOUT")
    print("=" * 70)

    from proactive import _same_subject

    # The bot called its line "recent tech developments" and the line
    # was about AI music. The subject that is stored has to be the one
    # the line was about, or the next decision picks the same thing.
    used = []
    for line in STREAM:
        used.append("recent tech developments - about: "
                    + " ".join(sorted(proactive.topic_words(line))))

    check_true("the same subject is caught",
               _same_subject("AI art platforms", used[-3:]))
    check_true("and another one",
               _same_subject("AI music tools", used[-3:]))
    check_true("a different subject is not",
               not _same_subject("Jade's exam on Friday", used[-3:]))
    check_true("and neither is a general one that names nothing",
               not _same_subject("the deadline for the project", used[-3:]))


def test_the_language_of_the_room():
    print()
    print("=" * 70)
    print("THE LANGUAGE OF THE ROOM")
    print("=" * 70)

    from proactive import line_language

    # Half the room writes Vietnamese without accents.
    check("an unaccented Vietnamese line is Vietnamese",
          line_language("U con cua a day"), "Vietnamese")
    check("and another",
          line_language("oke luon em nhe"), "Vietnamese")
    check("and another",
          line_language("Uk nhat vl ba noi oi"), "Vietnamese")
    check("and another",
          line_language("em noi v a buon that day :>"), "Vietnamese")
    check("an accented one is Vietnamese",
          line_language("mình search rồi mà không có entry"), "Vietnamese")

    check("an English line is English",
          line_language("Ya so ur irreliable lain"), "English")
    check("and another",
          line_language("but anw i feel so deja vu"), "English")

    # And the room's language is the one the people are using.
    lines = [("Jade", "em noi v a buon that day :>"),
             ("Jade", "E thich a ma"),
             ("Jade", "S M HOC CACH TEXT KHONG DAU ROI")]
    check("the room's language is Vietnamese",
          proactive._language(lines), "Vietnamese")

    lines = [("Jade", "Ya so ur irreliable lain"),
             ("Jade", "no its bout other stuff"),
             ("Jade", "but anw i feel so deja vu")]
    check("and English when they are speaking English",
          proactive._language(lines), "English")


def test_a_reply_is_in_the_language_it_was_asked_in():
    print()
    print("=" * 70)
    print("A REPLY IN THE LANGUAGE IT WAS ASKED IN")
    print("=" * 70)

    from proactive import line_language

    # Nobody has asked for a language, so the reply should be in the
    # language the message is in. Measured on the real room, the two do
    # not always agree: "😭😭 im fkin crine" was answered in Vietnamese
    # and "chỉ có 7.4% dc tra" in English. A room that gets the language
    # of the question wrong is being answered in the wrong language.
    #
    # The detector only speaks when it is sure, so a Vietnamese line
    # without accents - which is half the room - scores nothing and
    # leaves the decision exactly where it was.
    for text, want in (
            ("😭😭 im fkin crine", "English"),
            ("Whos ur creator", "English"),
            ("What is the capital of France", "English"),
            ("chỉ có 7.4% dc tra", "Vietnamese"),
            ("a tính giúp em cái này", "Vietnamese"),
            ("mình search rồi mà không có entry", "Vietnamese")):
        check(f"{text[:40]!r} is {want}",
              line_language(text), want)

    # A line the detector cannot place says nothing, and then the model
    # decides exactly as it did before - the rule adds no instruction
    # rather than a wrong one.
    for text in ("=)))))))", "Cuoi chet", "Vl :))))", "ukm",
                 ":)))?", ":>>>>>>", "Ulatr lao that"):
        check_true(f"{text[:32]!r} is left to the model",
                   not line_language(text))

    # And the room's own kinship lines are Vietnamese, so they get a
    # Vietnamese answer too - which is what they always got, and this
    # changes nothing about them.
    check("a kinship line is Vietnamese",
          line_language("A tên j"), "Vietnamese")

    # And the rule is that a message's own language is the answer's.
    # An explicit request from the room still wins over it: that is
    # what `current_language` is for and it is checked first, so this
    # test is only about the case where nobody has asked.
    import inspect

    import main
    source = inspect.getsource(main.on_message)
    check_true("an explicit request is still checked first",
               source.index("current_language(channel_id)")
               < source.index("line_language(content)"))
    check_true("and the message's own language is the fallback",
               "room_language = line_language(content)" in source)

    # One word is not enough to override the model. "ok" and "yes" are
    # English words, and twenty per cent of the room's messages are a
    # single word - so the rule says nothing for them and the model
    # decides exactly as it did before.
    check_true("one word is not enough signal",
               "len(content.split()) > 1" in source)

    # The rule as it stands, on the lines that got the language wrong.
    from tests_helpers import reply_language

    for text, want in (("😭😭 im fkin crine", "English"),
                       ("chỉ có 7.4% dc tra", "Vietnamese"),
                       ("A prompt no lao voi a a", "Vietnamese"),
                       ("could i use the ouija board cause the admin",
                        "English"),
                       ("ok", ""),
                       ("yes", ""),
                       (":))))))", ""),
                       ("Cuoi chet", "")):
        check(f"{text[:38]!r} is answered in {want or 'whatever the model picks'}",
              reply_language(text), want)


async def test_the_same_point_is_caught_even_in_another_language():
    print()
    print("=" * 70)
    print("THE SAME POINT, IN ANOTHER LANGUAGE")
    print("=" * 70)

    # The real pair from the room. The second line is the first one in
    # Vietnamese: "it just sounds so smooth but means absolutely nothing"
    # and "học text mà mượt như vậy mà ý nghĩa chẳng có gì cả". Not one
    # word in common, and the same point - so the word check cannot see
    # it, and a model can.
    before = ["ai writing all the content now feels kinda weird lol",
              "it just sounds so smooth but means absolutely nothing lol"]
    line = "học text mà mượt như vậy mà ý nghĩa chẳng có gì cả lol"

    check_true("the word check cannot see it",
               not proactive.repeats(line, [("the bot", s) for s in before]))

    async def fake_same(model, messages, max_tokens=200, thinking=False):
        prompt = messages[0]["content"]
        check_true("the check shows the line", "mượt" in prompt)
        check_true("and the lines before it",
                   "smooth but means" in prompt)
        return "SAME | smooth but meaningless content"

    old = proactive._complete
    proactive._complete = fake_same
    try:
        got = await proactive._same_remark(line, before)
    finally:
        proactive._complete = old
    check("the check names what to say instead",
          got, "smooth but meaningless content")

    async def fake_new(model, messages, max_tokens=200, thinking=False):
        return "NEW |"

    old = proactive._complete
    proactive._complete = fake_new
    try:
        got = await proactive._same_remark(line, before)
    finally:
        proactive._complete = old
    check("a new line is not stopped", got, "")

    # A check that cannot be run does not silence the bot.
    async def fake_broken(model, messages, max_tokens=200, thinking=False):
        return ""

    old = proactive._complete
    proactive._complete = fake_broken
    try:
        got = await proactive._same_remark(line, before)
    finally:
        proactive._complete = old
    check("a filter that fails does not stop the line", got, "")


async def test_the_line_is_written_again_when_it_is_the_same_remark():
    print()
    print("=" * 70)
    print("THE LINE IS WRITTEN AGAIN, NOT THROWN AWAY")
    print("=" * 70)

    import discord_utils
    import proactive as proactive_module

    first = "học text mà mượt như vậy mà ý nghĩa chẳng có gì cả lol"
    second = "cái deadline nộp cuối tuần này lùi hoài, hơi ghê"

    written = []
    checks = []
    decided = []

    async def fake_decide(**kwargs):
        decided.append(kwargs)
        if len(decided) == 1:
            return "join", "text learning", "", 4, "relevance"
        return "join", "the deadline for the project", "", 4, "relevance"

    async def fake_write(**kwargs):
        written.append(kwargs)
        return first if len(written) == 1 else second

    async def fake_same_remark(line, said_before, bot_name="Lain"):
        checks.append(line)
        return "the deadline for the project" if len(checks) == 1 else ""

    async def fake_gather(query, **kwargs):
        return ""

    sent = []

    async def fake_send(channel, text, **kwargs):
        sent.append(text)
        return True

    async def fake_remember(channel_id, line):
        return None

    async def fake_save(channel_id):
        return None

    old = (proactive_module.decide_moment, proactive_module.write_line,
           proactive_module._same_remark, proactive_module.gather,
           proactive_module.remember_said, proactive_module.save_state,
           discord_utils.send_long)
    (proactive_module.decide_moment, proactive_module.write_line,
     proactive_module._same_remark, proactive_module.gather,
     proactive_module.remember_said, proactive_module.save_state,
     discord_utils.send_long) = (fake_decide, fake_write, fake_same_remark,
                                 fake_gather, fake_remember, fake_save,
                                 fake_send)
    try:
        line = await proactive_module.speak_once(
            channel_id=ROOM, channel=object(), bot=object(),
            bot_name="Lain", roster=[], lines=[("Jade", "its learning")],
            people="Jade", channel_name="model", now=1700000000.0)
    finally:
        (proactive_module.decide_moment, proactive_module.write_line,
         proactive_module._same_remark, proactive_module.gather,
         proactive_module.remember_said, proactive_module.save_state,
         discord_utils.send_long) = old

    check("the decision was asked twice", len(decided), 2)
    check_true("the second one was shown the line to avoid",
               decided[1].get("avoid") == first)
    check_true("and the subject she had used",
               "text learning" in decided[1].get("subjects", []))
    check("the line was written twice", len(written), 2)
    check_true("the second one was told what to avoid",
               written[1].get("avoid") == first)
    check("and was given something else to talk about",
          written[1].get("target"), "the deadline for the project")
    check("the second line is the one that was sent", sent, [second])
    check("and it is what came back", line, second)

    # And when the second line is the same remark too, nothing is sent.
    written.clear()
    checks.clear()
    sent.clear()
    decided.clear()

    async def fake_same_always(line, said_before, bot_name="Lain"):
        checks.append(line)
        return "the deadline for the project"

    old = (proactive_module.decide_moment, proactive_module.write_line,
           proactive_module._same_remark, proactive_module.save_state,
           discord_utils.send_long)
    (proactive_module.decide_moment, proactive_module.write_line,
     proactive_module._same_remark, proactive_module.save_state,
     discord_utils.send_long) = (fake_decide, fake_write, fake_same_always,
                                 fake_save, fake_send)
    try:
        line = await proactive_module.speak_once(
            channel_id=ROOM, channel=object(), bot=object(),
            bot_name="Lain", roster=[], lines=[("Jade", "its learning")],
            people="Jade", channel_name="model", now=1700000000.0)
    finally:
        (proactive_module.decide_moment, proactive_module.write_line,
         proactive_module._same_remark, proactive_module.save_state,
         discord_utils.send_long) = old

    check("the check ran on both lines", len(checks), 2)
    check("nothing was sent", sent, [])
    check("and nothing came back", line, "")


def test_the_room_keeps_who_said_what():
    print()
    print("=" * 70)
    print("THE ROOM KEEPS WHO SAID WHAT")
    print("=" * 70)

    import context

    rows = [
        {"role": "user", "content": "e noi vai cai a nghe toi cung hang nhip",
         "name": "jade_m8"},
        {"role": "assistant", "content": "anh nghe roi", "name": None},
        {"role": "user", "content": "Ddcmmmm", "name": "Lain"},
    ]

    in_room = context.history_to_messages(rows, show_names=True)
    check("the speaker is in front of what she said",
          in_room[0]["content"], "jade_m8: e noi vai cai a nghe toi cung hang nhip")
    check("the bot's own lines stay unmarked",
          in_room[1]["content"], "anh nghe roi")
    check("and the other person's line is marked too",
          in_room[2]["content"], "Lain: Ddcmmmm")

    private = context.history_to_messages(rows, show_names=False)
    check("in a private chat the name is left off",
          private[0]["content"], "e noi vai cai a nghe toi cung hang nhip")

    # And the name is not written twice.
    twice = context.history_to_messages(
        [{"role": "user", "content": "jade_m8: hello", "name": "jade_m8"}],
        show_names=True)
    check("a name that is already there is not repeated",
          twice[0]["content"], "jade_m8: hello")


def test_the_deciding_model_is_told_who_the_message_is_for():
    print()
    print("=" * 70)
    print("THE DECIDING MODEL IS TOLD WHO THE MESSAGE IS FOR")
    print("=" * 70)

    import prompts

    # Discord knows exactly who a message replies to. The model was not
    # being told, so it had to guess from the words - and measured over
    # the real room it guessed wrong often enough to matter.
    to_you = prompts.turn_note(True, "", reply="you")
    check_true("a reply to the bot is said to be a reply to the bot",
               "reply to one of YOUR OWN messages" in to_you)
    check_true("and that it is addressed to the bot",
               "addressed to you" in to_you)

    to_other = prompts.turn_note(True, "", reply="somebody else")
    check_true("a reply to somebody else is said to be one",
               "reply to SOMEBODY ELSE" in to_other)
    check_true("and that it is not for the bot",
               "not addressed to you" in to_other)
    check_true("and that the answer is silence",
               "NO_REPLY" in to_other)

    mentioned = prompts.turn_note(True, "", reply="somebody else mentioned")
    check_true("a mention of somebody else is said to be one",
               "mentions SOMEBODY ELSE" in mentioned)

    you_mentioned = prompts.turn_note(True, "", reply="you mentioned")
    check_true("a mention of the bot is said to be one",
               "mentions YOU" in you_mentioned)

    # With no reply target the note is the plain one: the model has to
    # read the room and decide for itself.
    plain = prompts.turn_note(True, "", reply="")
    check_true("with no reply target there is no fact to give",
               "Discord says exactly that" not in plain)
    check_true("but the decision is still asked for",
               "is the LAST message in the conversation for Lain" in plain)

    # And the fact is a fact, not an instruction to answer: the note
    # still says the decision is the model's.
    check_true("the model still decides",
               "Before you write anything, decide this" in to_other)


def test_the_room_writes_its_questions_in_contractions():
    print()
    print("=" * 70)
    print("THE ROOM WRITES ITS QUESTIONS IN CONTRACTIONS")
    print("=" * 70)

    # "wdym" is "what do you mean", and it is a question. The gate
    # refused it, the room got nothing, and it was one of the three
    # errors in the confirming run.
    from presence import question_shaped

    for text in ("wdym", "wyd", "hbu", "wru", "whatchu", "whyd"):
        check_true(f"{text!r} is a question", question_shaped(text))

    # And the statements that are not questions stay refused - "idk" is
    # "i don't know", which is an answer, and a gate that lets it
    # through answers every shrug in the room.
    for text in ("idk", "idc", "Lol", "ukm", "ok", "yes", "=))))???",
                 "Thats the point"):
        check_true(f"{text!r} is not a question", not question_shaped(text))


def test_the_gate_in_front_of_the_deciding_model():
    print()
    print("=" * 70)
    print("THE GATE IN FRONT OF THE DECIDING MODEL")
    print("=" * 70)

    import presence

    # The deciding model is asked about the messages the cheap scanner
    # was not sure about. It is not asked about all of them: measured
    # over the real room it answered ":)))???", "Lol" and "=))))))))))" -
    # the exact thing the room complained about ("stop ur gibbering").
    # So a message that is neither a question nor a request never
    # reaches it, and the test is settled in the code.
    for text in ("Did u read all my message", "tell me pls",
                 "whats that smirking", "can you look up the Nvidia earnings",
                 "Search again pls", "lain, what does she mad about",
                 "Whats hochiminh city temperature"):
        check_true(f"a question reaches the model: {text[:34]!r}",
                   presence.question_shaped(text))

    for text in (":)))???", "=))))))))))", "Lol", "Its hot af",
                 "Nothing serious", "ok", "Con hư tại cha", "a^x",
                 "=))) a thich bai nao k", "newlife crisis", "Im yappin alot",
                 "On 28/11", "No be4 that =)))", "ukm", "E nho anh vai"):
        check_true(f"a remark does not: {text[:34]!r}",
                   not presence.question_shaped(text))

    # A message with no letters in it is a face, a laugh or a keyboard
    # mash - never a question, even when it ends in a question mark.
    check_true("a row of brackets is not a question",
               not presence.question_shaped(":)))???"))
    check_true("and neither is a row of question marks",
               not presence.question_shaped("???"))

    # The gate has to be the same answer every time. It is a test, not a
    # model call, so there is nothing to be uncertain about.
    check_true("the same message gives the same answer",
               presence.question_shaped("Did u read all my message")
               == presence.question_shaped("Did u read all my message"))


def test_the_deciding_model_is_asked_about_the_right_messages():
    print()
    print("=" * 70)
    print("THE DECIDING MODEL IS ASKED ABOUT THE RIGHT MESSAGES")
    print("=" * 70)

    import prompts

    # The note used to be written entirely in terms of the bot's NAME,
    # and the room's complaint was the opposite failure: Jade asked
    # "Did u read all my message" and the bot said nothing, and then
    # stayed quiet for fifteen minutes while she asked again.
    note = prompts.turn_note(True, "")
    check_true("a question about what the bot has seen is for the bot",
               "A question about what Lain has seen is a question for Lain"
               in note)
    check_true("even without the bot's name",
               "even when it does not use Lain's name" in note)
    check_true("and a message that goes on what the bot was saying",
               "goes on something Lain was talking about" in note)

    # And the other side is still there: the room's history is full of
    # the bot answering Jade's personal messages.
    check_true("the other people talking to each other is still silence",
               "the other people in the room are talking to each other" in note)
    check_true("and the refusal is still a single word",
               "single word NO_REPLY" in note)


async def test_an_id_mention_settles_who_the_message_is_for():
    print()
    print("=" * 70)
    print("AN ID MENTION SETTLES WHO THE MESSAGE IS FOR")
    print("=" * 70)

    import presence
    from people import mentioned_others

    class M:
        def __init__(self, text, author_id="1499211380052721684"):
            self.content = text
            self.id = str(abs(hash(text)) % 999999)
            self.author = type("A", (), {"bot": False, "id": author_id,
                                         "name": "Lain",
                                         "display_name": "Lain"})()
            self.reference = None

    # The helper: somebody else's id means the words are addressed to them.
    check("no mentions at all",
          mentioned_others(M("hello there"), "1569644550899630112"), [])
    check("a mention of somebody else is somebody else",
          mentioned_others(M("<@1149116503006924850> how is the market"),
                           "1569644550899630112"),
          ["1149116503006924850"])
    check("a mention of us is not somebody else",
          mentioned_others(M("<@1569644550899630112> hi"),
                           "1569644550899630112"), [])
    check("a bang-mention of us is not somebody else",
          mentioned_others(M("<@!1569644550899630112> hi"),
                           "1569644550899630112"), [])
    check("ours and theirs together: theirs is still reported",
          mentioned_others(M("<@1149116503006924850> and <@1569644550899630112>"),
                           "1569644550899630112"),
          ["1149116503006924850"])
    check("a role mention is a group, not a person",
          mentioned_others(M("<@&123456789> team"), "1569644550899630112"), [])

    # Integration: the gate refuses before the model is asked - the
    # room has another bot in it (NeoChatty), and questions asked of it
    # were being answered by this one.
    roster = [{"id": "909453181916938301", "name": "jade_m8", "plain": "jade_m8"},
              {"id": "1499211380052721684", "name": "Lain", "plain": "Lain"}]

    async def go(text):
        return await presence.decide(
            M(text), is_dm=False, shared=True,
            bot_user_id="1569644550899630112", bot_names=("lain", "lain2"),
            bot_message_ids=set(), chat_on=True, roster=roster,
            author_name="Lain", roster_line="jade_m8, Lain",
            bot_name="Lain", recent=[], reply_to="",
            bot_spoke_seconds=None, awaiting_reply_seconds=None,
            final=True, cache_extra=f"men:{abs(hash(text)) % 9999}")

    for text in ("<@1149116503006924850> how is the market",
                 "<@1149116503006924850> why are math people like this",
                 "hey <@1149116503006924850> summarize the thread"):
        decision = await go(text)
        check_true(f"{text[:44]!r} is refused by the gate",
                   not decision.reply and not decision.wait)
        check_true("and the reason names the other addressee",
                   "someone else" in decision.reason)
    # and a message mentioning our bot still reaches the answer path
    decision = await go("<@1569644550899630112> hi")
    check_true("mentioning us is still answerable",
               decision.reply)


def test_a_kinship_term_settles_who_the_message_is_for():
    print()
    print("=" * 70)
    print("A KINSHIP TERM SETTLES WHO THE MESSAGE IS FOR")
    print("=" * 70)

    import presence
    from config import KINSHIP_TERMS
    from people import kinship_address

    roster = [{"id": "909453181916938301", "name": "jade_m8", "plain": "jade_m8"},
              {"id": "1499211380052721684", "name": "Lain", "plain": "Lain"}]
    jade = "909453181916938301"
    damian = "1499211380052721684"
    bot = "1569644550899630112"

    # 'A tên j' is "what is your name, A" - Jade asking Damian, and
    # nothing at all to do with the bot. It was answered, because the
    # room has two people called Lain and the scanner read the person's
    # lines as the bot talking. Now the room's own kinship terms settle
    # it, in code, before a model is asked.
    who = kinship_address("A tên j", roster, KINSHIP_TERMS,
                          ("lain", "lain2"), bot, jade)
    check("a message that opens with a person's kinship word is theirs",
          who, (damian, "Lain"))

    # The other person's term, said by them.
    who = kinship_address("E ơi ngủ đi", roster, KINSHIP_TERMS,
                          ("lain", "lain2"), bot, damian)
    check("and the short spelling counts as much as the term",
          who, (jade, "jade_m8"))

    # "em" is the word for Jade and the word Jade calls herself. A
    # message that opens with a word belonging to whoever just spoke is
    # a pronoun, not an address - measured, the rule fired on one of
    # these and settled a message that had to be answered.
    for text in ("E k quantam thk kia nx", "E oi e gui anh 0:00s",
                 "e noi di em", "E dang bat nhac loa ngoai"):
        check_true(f"{text[:28]!r} is her talking about herself",
                   not kinship_address(text, roster, KINSHIP_TERMS,
                                       ("lain", "lain2"), bot, jade)[0])

    # A message that names the bot is left to the scanner: "a ơi lain
    # trả lời đi" opens with a person and is about the bot.
    check_true("a message that also names the bot is left to the scanner",
               not kinship_address("a ơi lain trả lời đi", roster,
                                   KINSHIP_TERMS, ("lain", "lain2"), bot,
                                   jade)[0])

    # What it says nothing about.
    for text in ("Whats hochiminh city temperature", "Plot me a random walk",
                 "tell me pls", "Did u read all your message",
                 "lain, what does she mad about", "whats that smirking",
                 "Search again pls", "Lain", ":)))???"):
        check_true(f"{text[:32]!r} is not settled by this",
                   not kinship_address(text, roster, KINSHIP_TERMS,
                                       ("lain", "lain2"), bot, jade)[0])

    # A word that merely starts with a kinship letter is not one.
    check_true("a partial word is not a term",
               not kinship_address("ainm ờ", roster, KINSHIP_TERMS,
                                   ("lain", "lain2"), bot, jade)[0])

    # A room with no terms says nothing.
    check("no terms, no verdict",
          kinship_address("A tên j", [{"id": jade, "plain": "jade_m8"}],
                          {}, ("lain", "lain2"), bot, jade), ("", ""))

    # And the bot's own id is never the person addressed.
    check_true("the bot is not one of the people addressed",
               not kinship_address("A tên j", roster, KINSHIP_TERMS,
                                   ("lain", "lain2"), jade, damian)[0])



def test_a_reaction_is_not_a_turn_for_the_bot():
    print()
    print("=" * 70)
    print("A REACTION IS NOT A TURN FOR THE BOT")
    print("=" * 70)

    # Stage 1 of the algorithm. A consultant waits for a question; a
    # daughter does not answer `:>` as if she had been asked something.
    # The typed detector scored `yes` at P=0.81 and the bot answered a room
    # where nobody had asked it anything.
    import algorithm

    for text in ("yes", "no", "ok", "lol", "=)))", ":>", "😭", "vâng",
                 "dạ", "ừ", "nice", "same", "agreed"):
        check_true(f"{text!r} is a reaction", algorithm.is_reaction(text))
    for text in ("What is markov inequality", "cho lain vào thì sao",
                 "can you check on the plots?", "how can jade is so so cute",
                 "what happened to the bank and the KHR?"):
        check_true(f"{text!r} is not", not algorithm.is_reaction(text))
    # A face carrying question marks is still a face, not a question:
    # the old "?" escape let "=))))???" through to the model.
    check_true("'=))))???' is still a reaction",
               algorithm.is_reaction("=))))???"))

    # And it is wired into the answering path before the scanner.
    import inspect

    import presence

    src = inspect.getsource(presence.decide)
    check_true("the gate runs before the model sees the message",
               "algorithm.is_reaction(text)" in src
               and src.index("algorithm.is_reaction") < src.index(
                   "cached = await classify_reply"))



def test_the_typing_indicator_is_used():
    print()
    print("=" * 70)
    print("THE TYPING INDICATOR IS USED")
    print("=" * 70)

    # Discord's best signal for turn-taking, and the detector had none: the
    # log has "min e^(k(abs(X)-lambda))" sent while the sender was still
    # typing, and the bot answered it.
    import time as _time

    import main as bot_main
    import presence

    cid = "typing-test-room"
    other = "909453181916938301"

    check("nobody typing means it says so", bot_main.typing_in(cid), None)
    check("and the room is empty", bot_main.typing_authors(cid), [])

    bot_main.TYPING_NOW[cid] = {other: _time.monotonic()}
    check_true("somebody typing means it says so recently",
               (bot_main.typing_in(cid) or 99) < 5.0)
    check("and they are listed", bot_main.typing_authors(cid), [other])
    check_true("the author's own typing is answered by id",
               bot_main.typing_in(cid, author_id=other) is not None)
    check_true("and somebody else's is not the author's",
               bot_main.typing_in(cid, author_id="999") is None)

    # A stale entry ages out.
    bot_main.TYPING_NOW[cid] = {other: _time.monotonic() - 999}
    check("a stale typing is gone", bot_main.typing_in(cid), None)

    # And it reaches the prompt, which is where it does the work.
    prompt = presence._classifier_prompt(
        "min e^(k(abs(X)-lambda))",
        author_name="jade_m8", roster_line="jade_m8, Lain", bot_name="Lain",
        chat_on=True, recent=[], reply_to="", bot_spoke_seconds=None,
        awaiting_reply_seconds=None, final=False,
        typing_room=6.0)
    check_true("the prompt says somebody is mid-message",
               "typing in the last" in prompt)
    check_true("and what to do about it", "still a whole thought" in prompt)

    # On the final look the wait is over and no typing note is left.
    final_prompt = presence._classifier_prompt(
        "min e^(k(abs(X)-lambda))",
        author_name="jade_m8", roster_line="jade_m8, Lain", bot_name="Lain",
        chat_on=True, recent=[], reply_to="", bot_spoke_seconds=None,
        awaiting_reply_seconds=None, final=True,
        typing_room=6.0)
    check_true("and the final look drops the waiting hint",
               "stopped typing and this is the whole message" in final_prompt)


async def run_tests():
    await test_the_state_survives_a_restart()
    await test_there_is_no_cap_on_how_often_it_speaks()
    await test_the_wait_grows_when_nobody_answers()
    await test_the_room_can_stop_the_bot()
    await test_the_room_can_ask_for_a_language()
    test_a_reaction_is_not_a_turn_for_the_bot()
    test_the_typing_indicator_is_used()
    await test_a_follow_up_in_a_thread_the_bot_is_in()
    await test_the_kinship_terms_are_checked()
    await test_the_room_is_read_before_the_web()
    test_the_same_remark_is_caught()
    test_the_subject_is_what_the_line_was_about()
    test_the_language_of_the_room()
    test_a_reply_is_in_the_language_it_was_asked_in()
    await test_the_same_point_is_caught_even_in_another_language()
    await test_the_line_is_written_again_when_it_is_the_same_remark()
    test_the_room_keeps_who_said_what()
    test_the_deciding_model_is_told_who_the_message_is_for()
    test_the_room_writes_its_questions_in_contractions()
    test_the_gate_in_front_of_the_deciding_model()
    test_the_deciding_model_is_asked_about_the_right_messages()
    await test_an_id_mention_settles_who_the_message_is_for()
    test_a_kinship_term_settles_who_the_message_is_for()

    print()
    print("=" * 70)
    print(f"{PASSED} passed, {len(FAILED)} failed")
    print("=" * 70)
    if FAILED:
        for name in FAILED:
            print(f"  FAILED: {name}")
        sys.exit(1)


asyncio.run(run_tests())
