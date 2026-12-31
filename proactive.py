"""Speaking first.

The bot's job until now has been to answer. This is the other half:
saying something when nobody asked, once in a while, the way a person in
a room does - and, far more often, not saying anything.

Three things decide whether this works, and none of them is the writing.

WHEN. A bot that talks when it is spoken to is a tool; a bot that talks
when nobody asked is a pest. The difference is not the words, it is the
timing, and timing is mostly about saying nothing. The gate below
rejects almost every tick before a single token is generated, and the
model is then asked for a reason to speak rather than for a line.

WHAT. "Say something" is the worst instruction there is: a model given
it produces a generic opener, which is worse than silence. The thing to
say has to come out of the room - out of what was actually said there,
and what the people there are actually doing.

HOW MUCH. One line, easy to ignore, because sometimes it should be
ignored.

The research behind those choices, and what each one changed here:

- Jarvis (arXiv 2610.07506) intervenes when a group misses a fact and
  does not correct itself, and it stays silent 97% of the time. The
  silence rate is the number that matters, so the gate is strict and the
  model has to justify speaking before anything is written.

- "How to start a conversation proactively?" (arXiv 2611.09906) found
  that LLMs asked to open a conversation produce generic, monotonous
  openers even when the context is there, and that the fix is explicit
  context structuring. So the moment-decision is given a schema - what
  was said, who said it, how long ago, what kind of thing is going on -
  rather than a transcript and a wish.

- ProactiveEval (arXiv 2508.20973) splits proactivity into target
  planning and dialogue guidance. So there are two steps here: what the
  bot would be talking about (a small model, one of a fixed set of
  kinds), and then the sentence itself (the real model, in the room's
  voice).

- Inner Thoughts (arXiv 2501.00383) argues that a proactive agent
  forms its own thought and then decides whether it is worth expressing,
  modelling its own wish to express it. That is the shape of the small
  call here: does the bot have something it wants to say?

- "Comparing Perceptions of Static and Adaptive Proactive Speech
  Agents" (arXiv 2405.07528) found, against the authors' hypothesis,
  that an agent whose interruptions adapt to urgency and task difficulty
  was judged a WORSE conversational partner than a static one - less
  socially appropriate, less consistent. People liked the predictable
  one. So the proactive style here is fixed and plain rather than
  clever: one line, no emoji, no enthusiasm that is not warranted.

- "Towards Human-centered Proactive Conversational Agents" (arXiv
  2404.12670) makes Civility the point: without it, a proactive system
  reads as intrusive. So the line is short, asks for nothing, and can
  be ignored.

- The survey (arXiv 2305.02750) notes that proactivity raises the
  factuality risk, because the system contributes more of its own
  information. So a proactive line never states a fact: it does not
  claim to have read, done, seen or found anything, and it never invents
  a fact about the person.
"""

import asyncio
import os
import re
import time

from config import (
    BOLT_MODEL,
    NVIDIA_MODEL,
    PROACTIVE_ENABLED,
    PROACTIVE_LANGUAGE_MINUTES,
    PROACTIVE_MAX_IDLE_MINUTES,
    PROACTIVE_MAX_LINE_CHARS,
    PROACTIVE_MAX_PER_DAY,
    PROACTIVE_MIN_GAP_MINUTES,
    PROACTIVE_MIN_IDLE_SECONDS,
    PROACTIVE_QUIET_HOURS,
    PROACTIVE_REPLY_WINDOW_MINUTES,
    PROACTIVE_SILENCE_MINUTES,
    is_detached,
    nvidia_client,
)
import modelcall


async def remember_said(channel_id: str, line: str) -> None:
    """Keep what the bot said on its own in the room's own record.

    The bot used to speak and forget. The line was posted in the room and
    nowhere else, so the room's history - the only thing the bot reads
    when it is asked about the room - had no trace of it at all. The next
    time somebody asked "what did you just say?", there was nothing to
    find, and the bot could not recognise its own words.

    So the line goes into the room's scope as an assistant row, exactly
    where a reply would have gone. The bot's own words, in the order they
    were said, are part of the room.

    A failure to record the line is not a failure to say it: the line is
    already posted by then, and a database that is briefly unhappy is not
    worth taking the message back over.
    """
    if not channel_id or not (line or "").strip():
        return
    try:
        from presence import channel_scope
        from storage import db_add_message

        await db_add_message(channel_scope(channel_id), "assistant", line)
    except Exception as exc:
        print(f"proactive: could not record the line in {channel_id}: {exc}")


# The kinds of thing worth saying, and only these. A fixed set is what
# makes the bot's unprompted voice predictable - people judged a static
# proactive agent a better conversational partner than an adaptive one,
# because the adaptive one was harder to read.
# A fourth kind of moment: an action taken without saying anything. Neuro-sama
# has this as the `silent` flag on an actions/force - she picks an action and
# nothing is said out loud. For a text bot it is the same thing: the bot does
# something with the room and posts no line.
#
# The one worth having here is reading something up and keeping it. The bot
# looks things up to have something to say, and what it read used to vanish
# the moment the line was written - so it read the same story again an hour
# later, and "what did you just read?" was unanswerable. A silent action is
# the turn that reads and keeps and says nothing.
SILENT_ACTION = "silent_read"

KINDS = ("follow_up", "check_in", "join",
         SILENT_ACTION)


# The model that decides whether there is a moment.
#
# This used to be (BOLT_MODEL, NVIDIA_MODEL) - cheap first, on the theory
# that the judgement is simple. Measured on the room's own contexts, that
# theory was wrong in the way that matters: the cheap model answered with
# malformed output twice (`SPEAK 3 | ...` with the score where the kind
# belongs, `SPEAK dynamics | ...` with a motivation word as the kind), and
# the parser rejected both - so every tick paid for a call that could not
# be used, and on the days the room was busiest the question of whether
# there was anything to say was being settled by whichever model happened
# to emit something parseable.
#
# The measurement, at the budget the decision actually runs at:
#
#     bolt       0.8s  'SPEAK curious | initiating contact | ... | 3 | ...'  malformed
#     super-vl   0.4s  'QUIET The room is quiet and I am not answering...'   usable
#     step-5    12.1s  ''                                                   empty
#
# Super-VL is the faster of the two Nemotrons and the only one of the two
# that reliably emits the form. So it decides, and Bolt stays in the chain
# as the fallback for a failure rather than as the first opinion.
#
# Both are NVIDIA's, like the presence scanner. A decision about whether
# to speak in a room is a scan of that room, and a scan that quietly fell
# through to another provider would be another model's opinion rather
# than a fallback for a failed one.
MOMENT_MODELS = (NVIDIA_MODEL, BOLT_MODEL)


# ---------------------------------------------------------------------------
# When not to speak
# ---------------------------------------------------------------------------

def quiet_hours(spec: str = PROACTIVE_QUIET_HOURS) -> list[tuple[int, int]]:
    """The hours of the day when the bot does not start anything.

    "0-7" is from midnight to seven. "22-3" wraps around midnight.
    """
    out: list[tuple[int, int]] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, _, high = part.partition("-")
        else:
            low = high = part
        try:
            start = int(low) % 24
            end = int(high) % 24
        except ValueError:
            continue
        if start != end:
            out.append((start, end))
    return out


def in_quiet_hours(when=None, spec: str = PROACTIVE_QUIET_HOURS) -> bool:
    """Is it the small hours?"""
    stamp = when if when is not None else time.localtime()
    hour = stamp.tm_hour
    for start, end in quiet_hours(spec):
        if start < end:
            if start <= hour < end:
                return True
        elif hour >= start or hour < end:
            return True
    return False


class ChannelState:
    """What the bot knows about its own behaviour in one channel."""

    __slots__ = ("last_human", "last_bot", "last_proactive",
                 "day", "today", "awaiting_reply", "ignored", "subjects",
                 "hour_stamps", "silenced_until", "language",
                 "language_until", "dirty", "loaded", "last_decision",
                 "last_decision_at", "reads", "subject_stamps", "people",
                 "end_gap", "end_gap_evidence", "solved_end",
                 "active_rate", "decision_log", "calibration")

    def __init__(self):
        # The people in this room, as "name|term" pairs. The state knows
        # its own room's people because a subject is written with them:
        # Jade is "jade_m8" on Discord and "em" here, and a subject that
        # carries the username is a subject every line about it fails.
        self.people: list[str] = []
        # The silence span that ends a conversation in THIS room,
        # learned from its own history; the moment a group is done.
        self.end_gap = 0.0
        self.end_gap_evidence = ""
        # The last conversation end point an answer was given for, so
        # one ended conversation is solved once, not every minute.
        self.solved_end = 0.0
        # The chat speed that counts as a live group conversation here.
        self.active_rate = 0.0
        # The detector's own reasons for speaking or staying silent,
        # newest last. Persisted so the room can audit them on /proactive.
        self.decision_log = ""
        # Online logprob calibration from this room's verification outcomes.
        self.calibration = ""
        self.last_human = 0.0
        self.last_bot = 0.0
        self.last_proactive = 0.0
        self.day = ""
        self.today = 0
        self.awaiting_reply = 0.0
        # How many unprompted messages in this channel went unanswered.
        self.ignored = 0
        # The subjects she has already brought up. Not the sentences - the
        # sentences change and the subject does not, and it is the subject
        # she keeps coming back to.
        self.subjects: list[str] = []
        # When the unprompted lines of the last hour were said. The cap
        # is on the burst, not on the day.
        self.hour_stamps: list[float] = []
        # Until when the room told the bot to be quiet.
        self.silenced_until = 0.0
        # The language somebody asked for, and until when it holds.
        self.language = ""
        self.language_until = 0.0
        # Whether the state has changed since it was last stored, and
        # which parts of it.
        self.dirty: set[str] = set()
        # Whether the stored state has been read into this one yet.
        self.loaded = False
        # What the bot last decided in this room, and when. A bot that
        # says nothing gives no reason, so the reason is kept - otherwise
        # every silence is a mystery and the only way to find out is to
        # read the logs, which nobody can do.
        self.last_decision: str = ""
        self.last_decision_at: float = 0.0
        # What she has read in this room and kept, most recent last. The
        # lookup itself is stored in the room's record as a tool row;
        # this is the short list so the moment decision is not sent back
        # to the same story an hour later.
        self.reads: list[str] = []
        # When each of the subjects was last brought up. A subject is
        # retired for a while, not for ever: a room that has been quiet
        # for hours has run out of new things, and a bot that has said
        # everything once is not a bot that should say nothing for ever.
        self.subject_stamps: list[float] = []


STATE: dict[str, ChannelState] = {}


def state_for(channel_id: str) -> ChannelState:
    key = str(channel_id)
    state = STATE.get(key)
    if state is None:
        state = ChannelState()
        STATE[key] = state
    return state


# ---------------------------------------------------------------------------
# The state, stored
# ---------------------------------------------------------------------------
#
# The bot's own behaviour in a room used to live in memory only, and
# memory does not survive a deploy. And the bot is deployed whenever it
# is changed - so every deploy wiped the bot's memory of having spoken,
# and it spoke again, and again, every ten minutes, for as long as the
# room stayed quiet. The log showed forty unprompted messages in two
# hours, all of them caused by restarts rather than by anything the bot
# had decided.
#
# So the state is stored, the way the schedules and the room's model are:
# in the facts table, under a scope of its own, in the settings namespace.
# It is a setting, not a memory - it is never read into a prompt, so it
# cannot become something the model knows about the people.

_STATE_FIELDS = ("last_proactive", "ignored", "subjects", "subject_stamps",
                 "hour_stamps", "silenced_until", "language", "language_until",
                 "day", "today", "awaiting_reply", "last_decision",
                 "last_decision_at", "end_gap", "end_gap_evidence",
                 "solved_end", "active_rate", "decision_log", "calibration")


def _state_fields(state: ChannelState) -> dict:
    """The state as the plain values the database can hold."""
    return {
        "last_proactive": str(state.last_proactive or 0.0),
        "last_human": str(state.last_human or 0.0),
        "ignored": str(state.ignored),
        "subjects": " | ".join(
            f"{s}@{t:.0f}" for s, t in
            zip(state.subjects, state.subject_stamps)),
        # A semicolon between the pairs, because the pair itself is
        # written with a bar in it - and a bar used twice would split a
        # pair into two people the way it nearly did.
        "people": ";".join(state.people),
        "hour_stamps": " ".join(str(int(t)) for t in state.hour_stamps),
        # What she has read up in this room. It was kept in memory only, so
        # a deploy wiped it and she read the same story again an hour later
        # - six `proactive_read` rows of the same subject in the room's own
        # record. The list existed and the prompt now asks for it; what was
        # missing was anywhere for it to survive.
        "reads": "\n".join(state.reads),
        "silenced_until": str(state.silenced_until or 0.0),
        "language": state.language or "",
        "language_until": str(state.language_until or 0.0),
        "day": state.day or "",
        "today": str(state.today),
        "awaiting_reply": str(state.awaiting_reply or 0.0),
        "last_decision": state.last_decision or "",
        "last_decision_at": str(state.last_decision_at or 0.0),
        "end_gap": str(state.end_gap or 0.0),
        "end_gap_evidence": state.end_gap_evidence or "",
        "solved_end": str(state.solved_end or 0.0),
        "active_rate": str(state.active_rate or 0.0),
        "decision_log": state.decision_log or "",
        "calibration": (state.calibration or "")[:4000],
    }


def _changed(state: ChannelState, *fields: str) -> None:
    """Remember that these fields have changed, so they get written."""
    state.dirty.update(fields)


def _apply_state(state: ChannelState, fields: dict) -> None:
    """Put a stored state back into memory."""
    if not fields:
        return

    def _number(key, default=0.0):
        try:
            return float(fields.get(key) or default)
        except (TypeError, ValueError):
            return default

    state.last_proactive = _number("last_proactive")
    state.last_human = _number("last_human")
    state.ignored = int(_number("ignored"))
    state.silenced_until = _number("silenced_until")
    state.language_until = _number("language_until")
    state.language = (fields.get("language") or "").strip()
    state.day = (fields.get("day") or "").strip()
    state.today = int(_number("today"))
    state.last_decision = (fields.get("last_decision") or "").strip()
    state.last_decision_at = _number("last_decision_at")
    state.end_gap = _number("end_gap")
    state.end_gap_evidence = (fields.get("end_gap_evidence") or "").strip()
    state.solved_end = _number("solved_end")
    state.active_rate = _number("active_rate")
    state.decision_log = (fields.get("decision_log") or "").strip()
    state.calibration = (fields.get("calibration") or "").strip()

    entries = [s.strip() for s in (fields.get("subjects") or "").split("|")]
    # An entry written before the stamps is a subject with no known age,
    # which is treated as old enough to say again.
    subjects, stamps = [], []
    for entry in entries:
        if not entry:
            continue
        subject, _, stamp = entry.rpartition("@")
        if subject and stamp:
            try:
                stamps.append(float(stamp))
                subjects.append(subject)
                continue
            except ValueError:
                pass
        subjects.append(entry)
        stamps.append(0.0)
    # And the subjects are read back the way they should have been
    # written. A subject stored before the room's people were known by
    # their term rather than by their handle is repaired on the way in:
    # the live room had two of them, they were the two it kept asking
    # about, and every line it wrote about them was refused.
    state.people = [p for p in (fields.get("people") or "").split(";")
                    if p.strip()]
    state.subjects = [clean_subject(s, _people_pairs(state)) or s
                      for s in subjects][-SUBJECT_MEMORY:]
    state.subject_stamps = stamps[-SUBJECT_MEMORY:]

    stamps = []
    for part in (fields.get("hour_stamps") or "").split():
        try:
            stamps.append(float(part))
        except ValueError:
            continue
    state.hour_stamps = stamps[-20:]

    # And the reads. They are stored newline-joined rather than
    # space-joined, because a search query has spaces in it and a space
    # would split one query into several words.
    state.reads = [r.strip() for r in (fields.get("reads") or "").split("\n")
                   if r.strip()][-READ_MEMORY:]


async def load_state(channel_id: str, force: bool = False) -> ChannelState:
    """The bot's own record of this room, from the database.

    A room that has never been spoken in returns an empty state, and a
    database that cannot be read returns one too - the bot then behaves
    as if it had never spoken, which is the safe direction: it will talk
    a little sooner rather than pretend it has already said everything.

    The stored state is read once per room per process. Reading it again
    on every tick would throw away whatever happened in this run and
    could not be written back, because the write happens after the tick.
    """
    state = state_for(channel_id)
    if state.loaded and not force:
        return state
    try:
        from storage import db_get_proactive_state

        fields = await db_get_proactive_state(channel_id)
    except Exception as exc:
        print(f"proactive: could not read the state of {channel_id}: {exc}")
        state.loaded = True
        return state
    _apply_state(state, fields)
    state.loaded = True
    state.dirty.clear()
    return state


async def save_state(channel_id: str) -> None:
    """Put the bot's own record of this room back into the database.

    Only the fields that changed are written. The state changes every
    time somebody says something to the bot, and writing the whole thing
    every time would be a request per field for a room that is behaving
    itself perfectly well.
    """
    state = state_for(channel_id)
    if not state.dirty:
        return
    fields = _state_fields(state)
    changed = {name: fields[name] for name in state.dirty
               if name in fields}
    state.dirty.clear()
    try:
        from storage import db_set_proactive_state

        await db_set_proactive_state(channel_id, changed)
    except Exception as exc:
        # The state stays dirty, so the next save tries again.
        state.dirty.update(changed)
        print(f"proactive: could not store the state of {channel_id}: {exc}")


def note_human(channel_id: str, when: float | None = None) -> None:
    """Somebody said something in this channel.

    Marked dirty so it is persisted: the tick used to fetch the channel
    history from Discord every minute just to learn this, because the one
    place it was kept was memory that a deploy wiped.
    """
    state = state_for(channel_id)
    state.last_human = when if when is not None else time.time()
    _changed(state, "last_human")


def note_bot(channel_id: str, when: float | None = None) -> None:
    """The bot said something, whether or not it was asked to."""
    state_for(channel_id).last_bot = when if when is not None else time.time()


def remember_read(channel_id: str, query: str) -> None:
    """Remember that she read something in this room, and what.

    The lookup is stored in the room's own record as a tool row by
    `gather`; this is the short memory on top of it - the query, the
    time - so the moment decision can be told what she has already read
    today and is not sent back to the same story.
    """
    state = state_for(channel_id)
    entry = f"{query.strip()}"
    if not entry:
        return
    state.reads = [r for r in getattr(state, "reads", [])
                   if r.lower() != entry.lower()]
    state.reads.append(entry)
    del state.reads[:-READ_MEMORY]
    _changed(state, "reads")


def _people_pairs(state) -> list:
    """The people of this room, as (name, term) pairs.

    The state carries them, so a subject read back from the database can
    be repaired even in a process that has never seen the room - and the
    repair used to depend on `people.SEEN`, which is only full after the
    bot has read the room from Discord. A process that starts from the
    database alone would have repaired nothing.
    """
    out = []
    for pair in (getattr(state, "people", None) or []):
        name, _, term = str(pair).partition("|")
        if name and term:
            out.append((name, term))
    return out


def clean_subject(subject: str, people) -> str:
    """A subject with no handle in it.

    The moment-decision names its subject from the room's roster, and
    the roster is Discord: Jade is "jade_m8". Left alone, the subject
    becomes "jade_m8's silence", the next decision is told to avoid a
    list containing it, the model writes the line about "jade_m8", and
    the register check refuses it - which is what the live room got on
    the 5th of December: `dropped - it calls jade_m8 by their handle`
    as its last decision, forever, because every subject it had left
    was named after a person's username.

    `people` is a list of (name, term) pairs - the room's people and the
    term each of them goes by, the way `_roster_terms` gives them.

    So the subject is written the way the room writes the person:
    "jade_m8" becomes "em". Measured on the live record, that turns a
    subject that can only be said wrong into one that can be said.
    """
    text = (subject or "").strip()
    if not text:
        return ""
    for name, term in (people or []):
        handle = str(name or "").lower()
        if "_" not in handle and not any(ch.isdigit() for ch in handle):
            continue
        for written in (handle, handle.replace("_", " ")):
            text = re.sub(rf"(?<![\w]){re.escape(written)}(?![\w])", term,
                          text, flags=re.IGNORECASE)
    return text.strip(" -")


def note_subject(channel_id: str, subject: str, roster=None) -> None:
    """The subject she has just brought up in this room.

    The sentences change and the subject does not. A bot that brings up
    "AI and reality perception" three evenings running is not having a
    conversation, it is rereading its own notes - so the subject is
    remembered separately from the line, and the next decision is told
    to pick a different one.
    """
    subject = clean_subject(subject, _roster_terms(roster))
    if not subject:
        return
    state = state_for(channel_id)
    # A subject said again is not a second subject: it moves to the front
    # with a new stamp, which also retires it again.
    keep = [i for i, s in enumerate(state.subjects)
            if s.lower() != subject.lower()]
    state.subjects = [state.subjects[i] for i in keep]
    state.subject_stamps = [state.subject_stamps[i] for i in keep]
    state.subjects.append(subject)
    state.subject_stamps.append(time.time())
    del state.subjects[:-SUBJECT_MEMORY]
    del state.subject_stamps[:-SUBJECT_MEMORY]
    _changed(state, "subjects")
    _changed(state, "subject_stamps")


def note_proactive(channel_id: str, when: float | None = None) -> None:
    """The bot said something nobody asked for."""
    state = state_for(channel_id)
    now = when if when is not None else time.time()
    state.last_proactive = now
    state.last_bot = now
    state.awaiting_reply = now
    day = time.strftime("%Y-%m-%d", time.localtime(now))
    if state.day != day:
        state.day = day
        state.today = 0
    state.today += 1
    state.hour_stamps = [t for t in state.hour_stamps if now - t < 3600]
    state.hour_stamps.append(now)
    _changed(state, "last_proactive", "day", "today", "hour_stamps",
             "awaiting_reply")


def note_decision(channel_id: str, what: str,
                  when: float | None = None) -> None:
    """What the bot decided in this room, and why it did what it did.

    A bot that says nothing gives no reason, so the reason is kept. The
    tick is the quietest part of the bot: when it stops, nothing happens
    and there is nothing to look at. Without this, every silence is a
    mystery and the only way to find out is the logs.
    """
    state = state_for(channel_id)
    state.last_decision = str(what or "")[:240]
    state.last_decision_at = when if when is not None else time.time()
    _changed(state, "last_decision", "last_decision_at")


def note_reply(channel_id: str, when: float | None = None,
               answered: bool = True) -> None:
    """Somebody answered something the bot said without being asked.

    `answered` says whether the message was actually for the bot. A
    message in the room that was for somebody else does not count: the
    bot's line is still unanswered, and the next one has to wait longer.
    That distinction is the whole point - the log had a bot talking every
    ten minutes into a room where nobody was talking to it, because every
    message in the room counted as an answer.
    """
    if not answered:
        return
    state = state_for(channel_id)
    state.awaiting_reply = 0.0
    state.ignored = 0
    _changed(state, "ignored", "awaiting_reply")


def note_ignored(channel_id: str) -> None:
    """Nobody answered. The next unprompted message waits longer."""
    state = state_for(channel_id)
    state.awaiting_reply = 0.0
    state.ignored += 1
    _changed(state, "ignored", "awaiting_reply")


def awaiting_reply(channel_id: str, now: float | None = None) -> float | None:
    """How long ago the bot said something it is still waiting for."""
    state = state_for(channel_id)
    if not state.awaiting_reply:
        return None
    now = now if now is not None else time.time()
    if now - state.awaiting_reply > PROACTIVE_REPLY_WINDOW_MINUTES * 60:
        # Nobody answered within the window. The bot has stopped waiting,
        # and the room gets a longer silence before the next attempt.
        note_ignored(channel_id)
        return None
    return now - state.awaiting_reply


# ---------------------------------------------------------------------------
# What the room asked for
# ---------------------------------------------------------------------------

# Somebody telling the bot to stop. The room's log had "stop ur
# gibbering" and the bot kept talking for another two hours, because
# nothing in the code looked at what anybody had said.
_STOP_WORDS = (
    "shut up", "shutup", "stop talking", "stop speaking", "stop chatting",
    "stop spamming", "stop spamming", "stop bot", "stop being",
    "be quiet", "quiet down", "silence", "ngậm lại", "ngậm miệng",
    "im lặng", "im đi", "đừng nói", "đừng nói nữa", "thôi đừng nói",
    "dừng lại", "ngừng lại", "nói nhiều quá", "spam quá", "làm ồn",
    "im đi mày", "thôi im đi",
)

# "stop" on its own, and the words that go with it.
_STOP_HEADS = ("stop", "shut", "quiet")

# A "stop" that is about something else entirely.
_STOP_EXCEPT = ("the music", "the video", "the game", "the car", "the show",
                "the video", "the timer", "the video call")


def _normalise(text: str) -> str:
    """The message as a plain lowercase sentence."""
    import re as _re

    cleaned = _re.sub(r"<@!?\d+>", " ", text or "")
    cleaned = _re.sub(r"[^\w\sàáảãạăằắặâầấậẩẫẫéèẻẽẹêềếệễìíỉĩịòóỏõọôồộổỗơờớợỡùúủũụưừừửữựỳýỷỹđÀÁẢÃẠĂẰẮẶÂẦẤẬẨẪẪÉÈẺẼẸÊỀẾỆỄÌÍỈĨỊÒÓỎÕỌÔỒỘỔỖƠỜỚỢỠÙÚỦŨỤƯỪỬỮỰỲÝỶỸĐ]+",
                      " ", cleaned)
    return " ".join(cleaned.lower().split())


def stop_request(text: str) -> bool:
    """Did somebody tell the bot to stop talking?

    Short and direct, because "stop" in the middle of a sentence about
    something else - "stop the music" - is not a request to the bot.
    """
    clean = _normalise(text)
    if not clean or len(clean) > 60:
        return False
    if any(phrase in clean for phrase in _STOP_EXCEPT):
        return False
    if clean in _STOP_WORDS:
        return True
    for word in _STOP_HEADS:
        if clean.startswith(word + " ") and len(clean) <= 40:
            return True
    return False


# Somebody asking for a language.
_LANGUAGE_REQUESTS = (
    ("English", ("speak in english", "talk in english", "reply in english",
                 "answer in english", "respond in english", "speak english",
                 "talk english", "use english", "in english please",
                 "nói tiếng anh", "nói bằng tiếng anh", "trả lời bằng tiếng anh",
                 "tiếng anh đi", "nói tiếng anh đi")),
    ("Vietnamese", ("speak in vietnamese", "talk in vietnamese",
                    "reply in vietnamese", "speak vietnamese",
                    "nói tiếng việt", "nói bằng tiếng việt",
                    "trả lời bằng tiếng việt", "tiếng việt đi")),
)


def language_request(text: str) -> str:
    """The language somebody asked for, or "" if they did not ask."""
    clean = _normalise(text)
    if not clean:
        return ""
    for language, phrases in _LANGUAGE_REQUESTS:
        for phrase in phrases:
            if phrase in clean:
                return language
    return ""


def set_language(channel_id: str, language: str,
                 now: float | None = None) -> None:
    """Somebody asked for a language; it holds for a while."""
    language = (language or "").strip()
    if not language:
        return
    now = now if now is not None else time.time()
    state = state_for(channel_id)
    state.language = language
    state.language_until = now + PROACTIVE_LANGUAGE_MINUTES * 60
    _changed(state, "language", "language_until")


def current_language(channel_id: str, now: float | None = None) -> str:
    """The language the room asked for, if it still holds."""
    state = state_for(channel_id)
    if not state.language:
        return ""
    now = now if now is not None else time.time()
    if state.language_until and now > state.language_until:
        return ""
    return state.language


def silence(channel_id: str, minutes: int = PROACTIVE_SILENCE_MINUTES,
            now: float | None = None) -> float:
    """Somebody told the bot to stop. It stops for a while.

    The window is longer than the gap between unprompted lines, because
    the flood does not stop the moment the complaint is made - the bot
    has to be quiet long enough for the complaint to be the last thing
    anybody remembers about it.
    """
    now = now if now is not None else time.time()
    state = state_for(channel_id)
    state.silenced_until = max(state.silenced_until,
                                now + max(0, minutes) * 60)
    _changed(state, "silenced_until")
    return state.silenced_until


def is_silenced(channel_id: str, now: float | None = None) -> bool:
    """Has the room told the bot to be quiet, and is it still quiet?"""
    state = state_for(channel_id)
    if not state.silenced_until:
        return False
    now = now if now is not None else time.time()
    return now < state.silenced_until


def gate(channel_id: str, *, now: float | None = None, chat_on: bool = True,
         shared: bool = True, typing: int = 0) -> tuple[bool, str]:
    """Should this channel even be considered right now?

    Returns (yes, reason). The reason is printed either way, because a
    bot that says nothing should at least be able to say why.
    """
    now = now if now is not None else time.time()
    state = state_for(channel_id)

    if not PROACTIVE_ENABLED:
        return False, "proactive talking is switched off"
    if not chat_on:
        return False, "chat mode is off in this channel"
    if is_detached(channel_id):
        return False, "a detached room is not for talking"
    if in_quiet_hours(time.localtime(now)):
        return False, "it is the small hours"

    # Somebody told the bot to stop. It stops - not for one message, but
    # for the length of the window, because the complaint is about the
    # flood and not about the message it happened to arrive with.
    if is_silenced(channel_id, now):
        left = int((state.silenced_until - now) / 60)
        return False, f"the room told the bot to be quiet ({left} minutes left)"

    day = time.strftime("%Y-%m-%d", time.localtime(now))
    if state.day != day:
        state.day = day
        state.today = 0
    if PROACTIVE_MAX_PER_DAY and state.today >= PROACTIVE_MAX_PER_DAY:
        return False, f"already said something {state.today} times today"

    # The gap grows when nobody answered last time. Each ignored message
    # doubles the wait, up to sixteen times the base gap.
    gap = PROACTIVE_MIN_GAP_MINUTES * (2 ** min(state.ignored, 4))
    if state.last_proactive:
        since = (now - state.last_proactive) / 60
        if since < gap:
            return False, (f"only {int(since)} minutes since the last one "
                           f"(needs {gap})")

    if not state.last_human:
        return False, "nobody has spoken in this channel"

    idle = (now - state.last_human) / 60
    idle_minutes = max(0, int(idle // 60))
    # The learned conversation-end silence replaces the old fixed two
    # minutes once this room has enough history to measure it.
    end_gap = (state.end_gap if state.end_gap > 0
               else PROACTIVE_MIN_IDLE_SECONDS)
    if (now - state.last_human) < end_gap:
        return False, (f"the conversation is still going "
                       f"({idle_minutes}m quiet, needs {int(end_gap // 60)}m)")
    if PROACTIVE_MAX_IDLE_MINUTES and idle > PROACTIVE_MAX_IDLE_MINUTES:
        return False, f"the room has been quiet for {int(idle // 60)} hours"

    if state.last_bot and (now - state.last_bot) < 60:
        return False, "the bot just spoke"

    # A transition-relevance place is not reached while somebody is still
    # typing: the silence is a pause inside their turn, not the end of it.
    if typing:
        return False, "somebody is still typing (turn is open)"

    return True, "ok"


# ---------------------------------------------------------------------------
# The moment
# ---------------------------------------------------------------------------

_VIETNAMESE = re.compile(
    r"[ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]"
)

# The room writes Vietnamese without accents as often as with them:
# "U con cua a day", "oke luon em nhe", "Uk nhat vl ba noi oi". The test
# used to look for the accents, so half the room read as English, and
# the language of the bot's own line flipped with the accents - which
# is how a Vietnamese room got an English answer and then a Vietnamese
# one.
#
# So the language is read off the words, and the accents are only a
# strong hint that the line is Vietnamese at all.
_VI_WORDS = {
    "khong", "khum", "roi", "gi", "voi", "anh", "em", "ma", "vai", "that",
    "dc", "ko", "nhieu", "buon", "thich", "giong", "thay", "xam", "minh",
    "toi", "nguoi", "khac", "nay", "vao", "den", "tinh", "hoc", "dau",
    "cua", "mot", "noi", "nhu", "neu", "thi", "de", "se", "bi", "duoc",
    "con", "va", "biết", "sao", "nao", "oi", "nha", "nhe", "ngay", "dem",
    "sang", "lo", "ke", "ve", "ra", "co", "xin", "chao", "ban", "me", "ba",
    "ay", "day", "het", "cung", "dan", "j", "r", "wa", "m8", "nguoi",
    "gi", "oi", "ui", "ah", "ua", "ay", "wa", "j", "r", "e", "a",
}

_EN_WORDS = {
    "the", "is", "are", "was", "were", "be", "been", "being", "you", "your",
    "yours", "i", "im", "ive", "it", "its", "he", "she", "they", "we", "them",
    "so", "lol", "ok", "okay", "what", "ur", "and", "of", "in", "on", "for",
    "not", "but", "with", "have", "has", "do", "did", "can", "will", "would",
    "just", "still", "trust", "like", "made", "up", "people", "things", "feel",
    "feels", "weird", "content", "digital", "learn", "learning", "text",
    "meaning", "penguin", "lie", "everyone", "anything", "everything", "my",
    "me", "him", "her", "us", "no", "yes", "yeah", "hey", "hello", "why",
    "how", "when", "where", "who", "there", "here", "that", "this", "these",
    "those", "am", "get", "got", "go", "going", "want", "need", "know",
    "think", "say", "said", "tell", "told", "make", "makes", "well", "too",
    "very", "much", "more", "most", "some", "any", "all", "one", "two",
    "lets", "thats", "dont", "doesnt", "isnt", "wont", "cant", "aint",
    "bout", "cuz", "wanna", "gonna", "kinda", "tho", "chatgpt", "llm",
    "model", "models", "prompt", "bot", "study", "work", "time", "day",
    "year", "world", "life", "money", "food", "water", "city", "home",
    "house", "room", "book", "music", "movie", "game", "phone", "computer",
    "system", "data", "code", "server", "cloud", "man", "woman", "child",
    "school", "air", "video", "clip", "song", "album", "stream", "channel",
    "follow", "post", "comment", "reply", "sorry", "yeah", "nah", "gonna",
    "wanna", "dunno", "tho", "im", "aint", "sup", "yo", "nah",
}

_WORD = re.compile(
    r"[a-zàáảãạăằắặâầấậẩẫéèẻẽẹêềếệễìíỉĩịòóỏõọôồộổỗơờớợỡùúủũụ"
    r"ưừừửữựỳýỷỹđ]+", re.IGNORECASE)


def line_language(text: str) -> str:
    """The language of one line: Vietnamese, English, or neither."""
    text = text or ""
    if not text.strip():
        return ""
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return ""
    vi = sum(1 for w in words if w in _VI_WORDS)
    en = sum(1 for w in words if w in _EN_WORDS)
    if _VIETNAMESE.search(text):
        vi += 3
    if vi > en:
        return "Vietnamese"
    if en > vi:
        return "English"
    return ""


def _language(lines, override: str = "") -> str:
    """The language the room is in, from what was said in it.

    Only the people count. The bot's own replies are in its voice and
    would otherwise decide the language by themselves.

    `override` is what somebody asked for. The room asked for English
    and got English for one message and then Vietnamese again, because
    the language was read off the last few lines of chat rather than off
    what somebody had actually asked for. An explicit request wins over
    what the room is doing at the moment.
    """
    if override:
        return override
    people = [pair[1] for pair in (lines or []) if pair[0] != "the bot"]
    votes: dict[str, int] = {}
    for said in people[-8:]:
        verdict = line_language(said)
        if verdict:
            votes[verdict] = votes.get(verdict, 0) + 1
    if votes:
        return max(votes.items(), key=lambda item: item[1])[0]
    # Nothing to go on: the old test, on whatever there is.
    text = " ".join(people[-6:]) if people else " ".join(
        pair[1] for pair in (lines or []))
    return "Vietnamese" if _VIETNAMESE.search(text) else "English"


def context_packet(*, channel_name: str, people: str, lines, now: float) -> str:
    """The room, as a schema rather than a transcript.

    The paper on proactive initiation found that a model asked to open a
    conversation produces generic openers unless the context is
    structured explicitly. So this is not a wall of chat: it is the few
    facts a decision actually needs.
    """
    return _context_text(channel_name=channel_name, people=people,
                         lines=lines, now=now)


MOMENT_PROMPT = """You are {bot_name}, in a chat room with {people}. You are not answering anybody. You are deciding whether to start something yourself.

The room as it is right now:
{context}

There are four kinds of moment:
- follow_up: pick up something they said earlier that is worth coming back to.
- check_in: ask how one of them is doing, when there is something to ask about.
- join: say something about the thing they were actually talking about - the person, the game, the song, the exam, the thing that went wrong. The news is the last resort, not the first one, and it has to connect to something one of them is dealing with.
- silent_read: say NOTHING, and just read something up so you know it later. Choose this when there is something worth knowing and nothing worth saying right now - when the line you could write would be the same remark again, or when you have already said something and nobody answered. It is a turn that reads and keeps and says nothing. The search query matters more than usual here: that is the whole point of it.

This is the way a streamer talks to a chat that has gone quiet. If the room has been quiet for a minute, there is usually something to say - a thought about what they were talking about, a question, a reaction, something from today's news that connects. You are not interrupting anybody: nobody is talking.

Decide whether there is something here worth one line, right now.

Say QUIET only when the moment is genuinely wrong - the room is busy, somebody is mid-sentence, or there is nothing to connect to. A room that has been quiet for a while is exactly the room you are here for.

If there is news in the context above, it is news the room may not have talked about. It is the LAST resort, not the first: say something about it only when it connects to what one of them is dealing with or said earlier - and then the line is about THEM and the thing, not the headline. Do not summarise the news back to them - they can read it, and they read it faster than you can say it. A reaction with an opinion, a tease or a question is worth saying; "X happened, that's wild" is not a remark, it is a caption. If the news does not connect to anybody in the room, leave it alone.

If you want to say something about a specific fact, a number, a name or anything current, put it in the last part as a search query - it gets looked up before you speak, so you can talk about something real. Do not put a link or a headline in the thing you want to say.

The lines under "What you already said" are yours. If nobody answered them, do not repeat them and do not pick the same subject again - move on to something about one of THEM: what they are doing, what they said earlier, something odd you want to ask them. A different remark about the same thing is still the same remark. News is not the escape hatch: it is where the bot ends up when it cannot think of anything to say to a person, and a room that hears the same headline three times mutes you.

The list under "Subjects you have already brought up" is the same thing one level up: those are the topics you have already had your say about, and the words after "about:" are the words you used. Do not pick one of them again - even from a different angle, even with different words. Pick something else, or say nothing.

Do not ask the same kind of question twice in a row either. If you already asked how somebody is doing, do not ask again - bring up something from today's news, or something else they were talking about. A room where every line is the same question gets muted, and then you are talking to nobody.

And this is the one that matters most: a general remark about the same broad thing - technology, AI, the internet, how everything nowadays is overhyped, how people trust things they should not - has already been made in this room, and nobody answered it. It is the same remark in a new sentence every time, and a room that hears it three times stops hearing anything else you say. If the only thing you could say is that general remark, say QUIET.

But that is about the general remark, not about the room. If the room is talking about AI, that does not make the room a subject - the subject is the specific thing in it: what somebody said about it, what they are dealing with, what went wrong, what they are waiting for. "its learning" and "the AI cannot learn text properly" are subjects; "AI content" is not. Say the specific thing, or say nothing - but do not go quiet just because the room happens to be talking about something broad.

Answer on one line, in exactly this form:
SPEAK <kind> | <the subject, in a few words> | <what to look up> | <1-5> | <which motivation>
QUIET <why not>

The two extra parts are how strongly you want to say this, and which of the
eight motivations it is:

  5 - you would interrupt to say it
  4 - you want the turn as soon as it comes round
  3 - you are fine either way
  2 - only if nobody else has spoken for a long time
  1 - you would not say it even if asked directly

The motivations, weighted by what people actually report before they speak:
relevance (does this connect to what they said, or to what I know?),
information gap (is something missing, or wrong, or unanswered?),
balance (is somebody being left out, or is the room all me?),
coherence (does this build on the last thing said?),
dynamics (would this refill a silence that is going flat?),
expected impact (would this change what the conversation is?),
urgency (does this need saying now or it is too late?),
originality (has this been said already, here or anywhere?).

Score it honestly. A 2 or a 3 is not a failure - it is the difference
between a room that talks to you and a room that mutes you. This room has
already told you it talks too much, so the floor is 4.

The middle part is the subject, not the sentence - the line itself is written afterwards, and it will not be a version of what you write here. Name the thing in as few words as you can, and it has to be ONE specific thing: "the new OpenAI video model", "Jade's exam on Friday", "that song from last night". "recent tech developments", "AI stuff", "the news" and "technology" are not subjects - they are the whole shelf, and a line about the whole shelf is the same line every time.

The last part is what will be searched for before the line is written. Put a short search query there - the subject you want to know more about, so that what you say is about something real and current rather than about nothing. If the subject needs no looking up, put a dash.
"""


# How strongly a thought has to be wanted before it is said. The five
# levels come from Liu et al. (2024), "Proactive Conversational Agents
# with Inner Thoughts", which measured what people actually do before
# they speak: relevance (77 mentions), information gap (33), balance
# (33), coherence (30), dynamics (30), expected impact (23), urgency
# (14), originality (16). Their subjects were asked how strongly they
# wanted to say each thought, and the levels are their words:
#
#   Very Low  - would not say it even with a long pause or an invitation
#   Low       - only if there is a long silence and nobody else takes it
#   Neutral   - fine either way
#   High      - strong desire to take the turn as soon as it comes round
#   Very High - would interrupt to say it
#
# This project's problem is the other end: the room said "U YAPPIN ALOT"
# at 89 unprompted lines in a day. The paper's "High" is the honest
# floor for a bot that has already been told it talks too much, so that
# is the default - and it is a setting, because a room that wants a
# quieter bot or a chattier one is a different room.
# This project's problem is the other end - the room said "U YAPPING ALOT"
# at 89 unprompted lines in a day - and the paper's "High" was the honest
# floor for a bot that had already been told it talks too much. So it was 4.
#
# And it was wrong. The room went quiet after that, because its register is
# affection and teasing, and the model scores a thought about "I lob u" as a
# 2 - "only if there is a long silence and nobody else seems to be taking the
# turn", which is a fair description of the room the bot sits in. Days of
# silence with every gate open and every decision refused, and the decision
# log recording each one as "nothing worth saying" so that nobody could see
# why.
#
# So the floor is 3 - the paper's "Neutral", fine either way - and the flood
# is held back by the checks that actually caught it, all of which are
# deterministic and measured: the subject rest, the repeat window across
# conversations, and the reads list. A floor that silently wins every
# argument is not a floor, it is a mute switch.
MOMENT_MOTIVATION = int(os.getenv("MOMENT_MOTIVATION", "3"))

# Which of the eight motivations the model may name, so a score arrives
# with a reason and not on its own.
MOTIVATIONS = (
    "relevance", "information gap", "balance", "coherence", "dynamics",
    "expected impact", "urgency", "originality",
)


def _parse_moment(text: str) -> tuple[str, str, str]:
    """Read the moment-decision.

    Returns (kind, target, query); kind is "" for quiet. The query is
    what the bot looks up before it writes the line, so the line can be
    about something real.
    """
    kind, target, query, _score, _why = _parse_moment_full(text)
    return kind, target, query


def _parse_moment_full(text: str) -> tuple[str, str, str, int, str]:
    """Read the moment-decision, with its motivation.

    Returns (kind, target, query, score, why). The score is how strongly
    the bot wants to say this, 1-5, and `why` is which of the eight
    motivations it was. A decision written without them - the old
    two-part form - still reads, with a neutral score and no reason: a
    form that stopped working would be worse than one that lost its
    reason.
    """
    if not text:
        return "", "", "", 0, ""
    line = text.strip().splitlines()[0].strip()
    if not line.upper().startswith("SPEAK"):
        return "", "", "", 0, ""
    body = line[5:].strip()
    kind, _, rest = body.partition("|")
    kind = kind.strip().lower().replace(" ", "_")
    if kind not in KINDS:
        return "", "", "", 0, ""
    target, _, rest = rest.partition("|")
    target = target.strip()
    if not target:
        return "", "", "", 0, ""
    query, _, tail = rest.partition("|")
    query = query.strip().strip("-").strip()
    if query.lower() in ("none", "nothing", "no"):
        query = ""

    # The motivation, when it was written: a number and a reason, in
    # either order. A number alone is a score with no reason, which is
    # still more than there was before.
    score, why = 0, ""
    for part in tail.split("|"):
        part = part.strip()
        if not part:
            continue
        digits = re.findall(r"\b[1-5]\b", part)
        word = re.sub(r"\b[1-5]\b", "", part).strip(".'\"").lower()
        for name in MOTIVATIONS:
            if word.startswith(name):
                why = name
                break
        # The number and the reason can arrive in either order, and a
        # reason with its number still attached is a score - a form
        # that quietly lost its number would sail past the floor.
        if digits and not score:
            score = int(digits[0])
    return kind, target, query, score, why


async def gather(query: str, *, timeout: float = 25.0, limit: int = 4000,
                 ephemeral: bool = False, channel_id: str = "") -> str:
    """Look something up, so the line is about something real.

    A streamer who has not read anything has nothing to say that is
    worth hearing. So the bot is allowed to look things up before it
    speaks - once, with a short query, and only when the moment
    decision asked for it.

    If the search fails or takes too long, the line is written without
    it. A slow bot is worse than a quiet one.

    `ephemeral` is Neuro-sama's `ephemeral_context`, and it decides the
    one thing about a lookup that was never decided at all: whether the
    bot remembers having read it. It did not. What it read vanished the
    moment the line was written, so it read the same story again an hour
    later, and "what did you just read?" was a question with no answer.

    So a lookup is kept by default, as a tool row in the room's own
    record with the query on it - the same machinery that stores her
    replies, so it survives a deploy and is in the room where she said
    it. `ephemeral=True` is the escape for a lookup that should stay
    between the bot and this one turn.
    """
    query = (query or "").strip()
    if not query:
        return ""

    try:
        from tools import web_search

        result = await asyncio.wait_for(web_search(query, count=4), timeout)
    except asyncio.TimeoutError:
        print(f"proactive: the search for {query!r} took too long")
        return ""
    except Exception as exc:
        print(f"proactive: the search for {query!r} failed: {str(exc)[:100]}")
        return ""

    if not result or result.startswith("Error") or result == "No results found.":
        return ""
    found = result[:limit]

    if not ephemeral and channel_id:
        try:
            from presence import channel_scope
            from storage import db_add_message

            await db_add_message(channel_scope(channel_id), "tool", found,
                                 name="proactive_read")
        except Exception as exc:
            # A lookup that cannot be kept is still a lookup: the line is
            # written either way.
            print(f"proactive: could not keep what she read: {str(exc)[:100]}")
    return found


async def _complete(model: str, messages, max_tokens: int = 200,
                    thinking: bool = False) -> str:
    """One completion from one NVIDIA model, or nothing."""
    try:
        return await modelcall.complete(
            nvidia_client, model, messages, provider="NVIDIA",
            thinking=thinking, temperature=0.4, max_tokens=max_tokens)
    except Exception as exc:
        print(f"proactive: {model} failed: {str(exc)[:120]}")
        return ""


# The words that are in every subject: the kind of thing, rather than
# the thing. "news about the breach" and "the breach" are the same
# subject, and "the latest news" is not a subject at all.
# How many subjects the bot remembers having brought up in a room. Three
# was not enough: the room told Warren Buffett died at 96 three times in
# three hours, because by the third time two newer subjects had pushed it
# out of the window. A room that speaks every few minutes needs a longer
# memory than that.
SUBJECT_MEMORY = 6

# How many of the things she has read are remembered. Same reason as
# the subjects: a room that speaks every few minutes needs a longer
# memory than three.
READ_MEMORY = 6

# How long a subject is retired before she may say it again.
#
# Two hours, and the number comes from the room rather than from
# taste. The Warren Buffett lines were 109 and 72 minutes apart, so
# a two-hour floor blocks both - which is what the cap was for.
# And the live room was idle for 171 minutes with a full window and
# nothing to say, so six hours would have kept it mute for another
# three: a subject that may be said again after two hours does not
# come back "before lunch" in a room that talks in the evening.
#
# The clock is the nudge; the repetition is caught by the self-check
# and the word check, which read the actual lines. So the floor can
# be short without the bot repeating itself.
SUBJECT_REST_SECONDS = 2 * 3600

# How many of the bot's own lines the repeat checks look back over.
#
# Five was too few, and the room proved it: measured on the live room on
# the 4th of December, the bot said the same five news stories 49 times
# in a day and a half, and Jade's "U YAPPIN ALOT" is in the log with
# it. The reason is arithmetic. The bot works through about six topics
# at roughly twenty-minute intervals, so the same story comes round
# every six to eight lines - and the check compared the new line with
# the last five, so the line it was compared with was always the wrong
# one. The window was smaller than the rotation.
#
# Sixteen covered about two rotations of the busiest the room gets, and
# it was raised to forty when the room showed a different shape: the
# bot re-opened two stories today that it had answered yesterday. The
# Khmer Rouge answer was 24 of its own lines back - outside sixteen,
# and inside forty. The room had gone quiet for a day and then had a
# whole conversation in between, so the window has to span
# conversations rather than rotations.
SAME_REMARK_WINDOW = 40

_SUBJECT_STOP = {
    "news", "story", "thing", "things", "talk", "update", "article",
    "report", "latest", "today", "connection", "asset", "stuff",
    "people", "time", "day", "way", "part", "case", "issue", "rumor",
    "rumour", "claim", "claims", "allegation", "about", "over", "with",
    "from", "that", "this",
}


def _subject_words(text: str) -> set:
    """The words of a subject that name something.

    The same words the line-check uses, so that a subject the decision
    named and the subject the line was actually about are measured the
    same way. A decision that called its line "recent tech developments"
    while the line was about AI music has to be caught by the words of
    the line, not by the words it used to describe itself.
    """
    return topic_words(text)


def _rested_subjects(subjects, stamps, now: float) -> set:
    """Which of these subjects have been quiet long enough to say again.

    A subject is retired for a while, not for ever. Six subjects and a
    room that has stopped talking is a bot with nothing to say, and the
    live room sat on "nothing worth saying" every minute for two hours
    with a full window and nothing new in the feed - which is the cap
    doing the wrong job.

    `subjects` and `stamps` are parallel: the subject at one index was
    said at the stamp at the same index. A subject with no stamp was
    stored before this existed and is treated as old enough.
    """
    if len(stamps) != len(subjects):
        return set(subjects)
    rested = set()
    for subject, stamp in zip(subjects, stamps):
        if stamp is None:
            # Stored before stamps existed: old enough to return to.
            rested.add(subject)
            continue
        try:
            if now - float(stamp) >= SUBJECT_REST_SECONDS:
                rested.add(subject)
        except (TypeError, ValueError):
            rested.add(subject)
    return rested


def _same_read(query: str, reads) -> bool:
    """Is this something she has already read up in this room?

    The decision is told what it has already read, and a small model told
    that sometimes reads the same thing anyway - so this checks rather
    than trusts, exactly as `_same_subject` does for subjects. The live
    room on the eighth: the prompt named the previous read at it, the
    reads list held it, and the model read the same page four more times
    inside a quarter of an hour.

    Two lookups are the same when they name the same thing. The room's
    own spellings drift - "cailonma meaning", "cailon meaning", "what
    does cailon mean" - so a shared word is enough when the query is
    short, and half the new query's words being already read is enough
    when it is long.
    """
    new_words = _subject_words(query)
    if not new_words:
        return False
    for old in (reads or []):
        old_words = _subject_words(str(old))
        if not old_words:
            continue
        # Spelling drift counts. The room's own queries went "cailonma
        # meaning" and then "what does cailon mean" - not one letter in
        # common, and the same page read four more times. So a word
        # matches when one is the start of the other, which is what a
        # typo is: long enough to be a real prefix and not an accident
        # of short words.
        shared = {a for a in new_words if any(
            (a.startswith(b) or b.startswith(a)) and min(len(a), len(b)) >= 4
            for b in old_words)}
        if not shared:
            continue
        if len(new_words) <= 3 or len(old_words) <= 3:
            return True
        if len(shared) / len(new_words) >= 0.5:
            return True
    return False


def _same_subject(new: str, used) -> bool:
    """Is this the subject she has already brought up?

    The decision is asked not to repeat a subject, and a small model
    asked a question like that does sometimes answer with the same
    thing anyway - so the answer is checked here rather than trusted.
    Two subjects are the same when they name the same thing: "MSS
    asset connection" and "MSS asset Kang Wei" are one story, however
    they are worded.
    """
    new_words = _subject_words(new)
    if not new_words:
        return False
    for old in (used or []):
        old_words = _subject_words(str(old))
        if not old_words:
            continue
        shared = new_words & old_words
        if not shared:
            continue
        # One shared name is enough when the subject is short - a short
        # subject is mostly the name of the thing, and that is what
        # makes two short subjects the same story.
        if len(new_words) <= 3 or len(old_words) <= 3:
            return True
        if len(shared) / len(new_words) >= 0.5:
            return True
    return False


# ---------------------------------------------------------------------------
# The self-check
# ---------------------------------------------------------------------------

# The line is checked after it is written, by a model that reads the line
# and the lines before it.
#
# The word check catches a line that repeats itself in the same words. It
# cannot catch the same remark in another language or in another sentence -
# and the room's log had exactly that: "it just sounds so smooth but means
# absolutely nothing" at 12:43, then "học text mà mượt như vậy mà ý nghĩa
# chẳng có gì cả" at 13:09. Same point, no shared words, and the room was
# told the same thing twice.
#
# This is the second pass the open-source recreation of Neuro-sama has: the
# finished line is judged by a model, and the filter can change the line
# rather than only throw it away. When it is the same remark, what comes
# back is what to say instead.
SELF_CHECK_PROMPT = """You are {bot_name}, in a chat room. You are about to say this, on your own, nobody asked you anything:

"{line}"

These are the lines you already said in this room:
{before}

Is the new line the same remark as one of them - the same point, the same opinion about the same thing, the same joke - even if it is worded differently, in a different language, or from a different angle?

A new observation about a different thing is NEW. Only when the point is genuinely the same one is it SAME. If you are not sure, answer NEW.

Answer in exactly two lines:
SAME | <one specific thing to talk about instead, in a few words>
NEW | <nothing>

The second line is a DIFFERENT subject she can talk about now - not a description of the remark she repeated, and not the same subject in other words. If you cannot name a different subject, answer NEW.
"""


async def _same_remark(line: str, said_before, bot_name: str = "Lain") -> str:
    """Is this the same remark she has already made?

    Returns "" when the line is new, and a subject when it is not - the
    subject to talk about instead. A check that cannot be run returns ""
    as well: a bot that is silent because a filter failed is worse than
    a bot that says one line too many.
    """
    before = [str(s).strip() for s in (said_before or []) if str(s).strip()][-SAME_REMARK_WINDOW:]
    if not before:
        return ""
    listing = "\n".join(f"- {s[:200]}" for s in before)
    prompt = SELF_CHECK_PROMPT.format(bot_name=bot_name,
                                      line=(line or "")[:300],
                                      before=listing)
    for model in MOMENT_MODELS:
        text = await _complete(model, [{"role": "user", "content": prompt}],
                               max_tokens=100, thinking=False)
        if not text:
            continue
        first = text.strip().splitlines()[0].strip()
        if first.upper().startswith("NEW"):
            return ""
        if first.upper().startswith("SAME"):
            _, _, rest = first.partition("|")
            return rest.strip()
    return ""


async def decide_moment(*, bot_name: str, people: str, channel_name: str,
                        lines, now: float, news=None,
                        idle_minutes=None, subjects=(), avoid: str = "",
                        reads=(),
                        stamps=(), ignored: int = 0,
                        initial_problem: str = "") -> tuple[str, str, str, int, str]:
    """Does the bot have something it wants to say?

    The small model reads the room and answers with one of the three
    kinds, or with QUIET. The answer is not the message - it is the
    reason to write one, and the reason includes what to look up.

    `subjects` are the subjects she has already brought up in this
    room. The prompt says not to repeat them and the answer is checked
    afterwards, because a small model asked a question like that
    sometimes answers with the same thing anyway. A repeated subject is
    asked about once more, with the subject named at it; if it comes
    back the same, she says nothing.

    `avoid` is a line she has just written and been told is the same
    remark the room has already heard. The decision is asked again with
    that line in front of it, and with the subject she used added to the
    ones she has already had - so the second decision cannot land on the
    same story either.
    """
    context = _context_text(channel_name=channel_name, people=people,
                             lines=lines, now=now, news=news,
                             idle_minutes=idle_minutes,
                             subjects=subjects,
                             stamps=stamps, ignored=ignored,
                             initial_problem=initial_problem)
    prompt = MOMENT_PROMPT.format(bot_name=bot_name, people=people,
                                   context=context)
    if initial_problem:
        # DiscussLLM (Patel et al., arXiv 2508.18167) splits proactive
        # contributions into five value-adding intervention types; the
        # room's own rule for an ended conversation is narrower still -
        # solve the opening problem, do not fill the silence. The default
        # moment prompt is written for a streamer keeping a chat alive
        # (check_in, join, dynamics), which drives false interruptions:
        # 73.1% of unprompted lines in this room got no reply. So when
        # there is an opening problem to solve, narrow the decision to a
        # genuine contribution and never a check-in.
        prompt += (
            "\nA conversation just ended with an opening problem (see "
            "above). Your ONLY reason to choose SPEAK is a value-adding "
            "intervention that solves that problem: a factual correction, "
            "a concept definition, a concrete piece of data, a source that "
            "answers it, or a synthesis that resolves it. Do NOT choose "
            "check_in or join, do NOT ask how anybody is doing, do NOT "
            "comment on the silence itself, and do NOT pick a motivation "
            "of dynamics. If you cannot actually answer or advance the "
            "opening problem, say QUIET.\n"
        )
    # Only the subjects that are still fresh count as "already brought
    # up". A subject that has rested is offered back by the context and
    # may be picked - and the repeat check then forbidding it was the
    # bug: the prompt offered six subjects and the check refused every
    # one, so the room stayed mute with a list of things it was allowed
    # to say and a rule saying it could not say them.
    all_subjects = [str(s).strip() for s in (subjects or []) if str(s).strip()]
    rested = _rested_subjects(all_subjects, stamps, now)
    used = [s for s in all_subjects if s not in rested]

    for attempt in range(2):
        ask = prompt
        if attempt and used:
            ask += (
                "\nYou have already brought up these subjects in this room: "
                + ", ".join(used[-SUBJECT_MEMORY:])
                + ". Do not pick one of them, and do not pick another angle "
                "on the same story. Pick something else entirely, or say "
                "QUIET.\n"
            )
        if reads:
            # What she has already read up in this room. The list was kept
            # for exactly this and was never handed over, so she read the
            # same thing six times in fifteen minutes - clear in the
            # room's own record, six `proactive_read` rows one after
            # another, all of them the same subject. It is handed over
            # now, and it is also checked below, because being told and
            # doing it anyway is the same failure the register rules had.
            #
            # And the instruction must not say QUIET. The first version
            # did - "if the only thing left to read is something you have
            # already read, say QUIET" - and the room's own record shows
            # what that cost: three days of a talking room and an unprompted-
            # silent bot, because a rule about not reading the same page
            # twice was being read as a rule about not speaking at all.
            # Already knowing something is not a reason for silence; it is
            # a reason to say it without looking it up again.
            ask += (
                "\nYou have already read these up in this room, so you "
                "already know them: "
                + ", ".join(str(r) for r in reads[-READ_MEMORY:])
                + ". Do not look any of them up again - you already know "
                "them, so talk about them from what you read, or read "
                "something new, or talk about one of THEM instead.\n"
            )
        if avoid:
            ask += (
                "\nYou were about to say this: " + avoid + "\n"
                "The room has already heard that point. Do not say it again "
                "- not in other words, not in another language, not from "
                "another angle. Pick a different subject entirely, or say "
                "QUIET.\n"
            )
        repeated = False
        for model in MOMENT_MODELS:
            text = await _complete(model, [{"role": "user", "content": ask}],
                                   max_tokens=120, thinking=False)
            if not text:
                continue
            kind, target, query, score, why = _parse_moment_full(text)
            if kind:
                if used and _same_subject(target, used):
                    # The same story again. Ask once more, more plainly.
                    repeated = True
                    continue
                if reads and _same_read(query, reads):
                    # The same lookup again. The prompt says not to and the
                    # model reads it anyway - so the answer is checked here
                    # as well, and a lookup already in the list is asked
                    # about once more with the list named at it.
                    print(f"proactive: {query!r} was already read here - "
                          f"looking for something else")
                    repeated = True
                    continue
                # And how strongly it was wanted. A decision that arrives
                # without a score was written in the old two-part form and
                # is taken at its word; one that was scored below the floor
                # is not, and saying nothing is the right answer to it.
                if score and score < MOMENT_MOTIVATION:
                    print(f"proactive: the moment was scored {score} "
                          f"({why or 'no reason given'}), and the floor is "
                          f"{MOMENT_MOTIVATION} - keeping quiet")
                    return "", "", "", score, why
                return kind, target, query, score, why
            # The first model that answers decides. A clean QUIET is an
            # answer, not a failure, and it ends the decision - which is
            # what the order is for now: the capable model is first, so the
            # first well-formed QUIET is the capable model's.
            #
            # What falls through is a model that could not answer at all:
            # nothing came back, or what came back is not the form. Bolt
            # does that - measured twice on the room's own contexts it
            # wrote `SPEAK 3 | ...` with the score where the kind belongs,
            # and `SPEAK dynamics | ...` with a motivation word as the
            # kind. That is a failed call, not an opinion, and treating it
            # as one is how the room ended up with whichever model happened
            # to emit something parseable.
            if text.strip().upper().startswith("QUIET"):
                return "", "", "", 0, ""
        if not repeated:
            break
    return "", "", "", 0, ""


def _balanced(lines, humans: int = 8, own: int = 2):
    """The room as it should be read: the people, and a little of her.

    In a room that has gone quiet, the last dozen messages are the
    bot's own - it was talking to itself. A transcript like that tells
    the model the room is discussing whatever it has been saying, which
    is how a bot ends up having a conversation with itself. So the
    people come first, and only a couple of her own lines are kept, to
    remind her what she already said.
    """
    items = list(lines or [])
    people = [(i, pair) for i, pair in enumerate(items) if pair[0] != "the bot"]
    hers = [(i, pair) for i, pair in enumerate(items) if pair[0] == "the bot"]
    picked = people[-humans:] + hers[-own:] if own else people[-humans:]
    picked.sort(key=lambda item: item[0])
    return [pair for _i, pair in picked]


def _age_label(when, now: float) -> str:
    """A short age for one line or subject, e.g. '3m ago' or '5d ago'."""
    try:
        age = now - float(when)
    except (TypeError, ValueError):
        return ""
    if age < 0 or age > 365 * 86400:
        return ""
    if age < 90:
        return "just now"
    if age < 3600:
        return f"{int(age // 60)}m ago"
    if age < 86400:
        return f"{int(age // 3600)}h ago"
    return f"{int(age // 86400)}d ago"


# Words that make a subject an event with a deadline, not an ongoing
# fact. "jade's exam tomorrow" is a live topic on the night before and a
# finished event three days later; without this the bot kept asking
# about it days after it was over.
_ENDED_EVENT = re.compile(
    r"\b(?:exam|test|tomorrow|tonight|today|deadline|interview|flight|"
    r"surgery|appointment|match|game|concert|trip|party|meeting|"
    r"next week|this week|weekend|assignment|submission|result)\b",
    re.IGNORECASE,
)
_ENDED_EVENT_AGE = float(os.getenv("PROACTIVE_ENDED_EVENT_AGE", "36")) * 3600


def _ended_subject(subject: str, when, now: float) -> bool:
    """Has a time-bound event in this subject already passed?"""
    if not _ENDED_EVENT.search(subject or ""):
        return False
    try:
        return now - float(when) >= _ENDED_EVENT_AGE
    except (TypeError, ValueError):
        return False


def _context_text(*, channel_name: str, people: str, lines, now: float,
                  news=None, idle_minutes=None, subjects=(),
                  stamps=(), ignored: int = 0,
                  initial_problem: str = "") -> str:
    """The structured context the moment-decision reads.

    Every line carries when it was said, so a remark from five days ago
    cannot be mistaken for one from two minutes ago, and a subject that
    was a deadline ("jade's exam tomorrow") is retired once it is over
    instead of being offered back to the model as something to talk about.
    """
    import time as _time
    from datetime import datetime

    recent = _balanced(lines)
    local = datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M (%a)")
    body = [
        f"Channel: {channel_name}",
        f"People here: {people or 'unknown'}",
        f"Current local time: {local}",
        f"Language: {_language(recent)}",
        "Time rule: anything said days ago is in the past. A dated event "
        "(an exam, a flight, a deadline, 'tomorrow', 'tonight') that is "
        "older than a day is OVER - never bring it up or ask how it went "
        "unless the room has mentioned it again just now.",
    ]
    if idle_minutes is not None:
        body.append(f"The room has been quiet for {int(idle_minutes)} minutes.")
    if initial_problem:
        body.append(
            "The conversation just finished. Its opening problem was: "
            f'"{initial_problem[:240]}"\n'
            "The room did not call you directly, so you stayed out while "
            "they worked it out. Now that they are done, give a solution "
            "to THAT problem - what the answer is, or what they should do "
            "next - not a check-in, not a question, not a remark about "
            "something else."
        )

    # Who is actually here now, versus who spoke days ago. A room where
    # Jade last spoke five days ago is not a room where Jade is present,
    # and an unprompted line aimed at her reads as a ghost.
    active = []
    for pair in recent:
        if pair[0] == "the bot" or len(pair) < 3 or not pair[2]:
            continue
        if now - float(pair[2]) <= 900 and pair[0] not in active:
            active.append(pair[0])
    if active:
        body.append(f"Recently active (last 15 min): {', '.join(active)}.")
    elif recent:
        body.append("Nobody in the room has spoken in the last 15 minutes.")

    # The bot's own unprompted lines that nobody answered. The tick uses
    # this to back off; the model has to be told too, or it keeps opening
    # new conversations into a room that has already declined to talk.
    if ignored and int(ignored) >= 1:
        body.append(
            f"You have started {int(ignored)} unprompted conversation"
            f"{'s' if int(ignored) != 1 else ''} in a row with no answer. "
            "Say QUIET unless something genuinely new has happened in the "
            "room since your last line."
        )
    if recent:
        last = recent[-1]
        age = _age_label(last[2], now) if len(last) > 2 else ""
        tag = f" [{age}]" if age else ""
        body.append(f"The last thing said{tag}: \"{last[1][:180]}\"")

    # What the bot has already said in this room. It is listed apart from
    # the rest, because the rule is simple: if nobody answered it, say
    # something else. A bot that keeps returning to the same remark every
    # two minutes is not a person, it is a stuck record.
    said_before = [pair for pair in recent if pair[0] == "the bot"]
    if said_before:
        body.append("")
        body.append("What you already said in this room (do not say it again):")
        for pair in said_before[-3:]:
            age = _age_label(pair[2], now) if len(pair) > 2 else ""
            tag = f" [{age}]" if age else ""
            body.append(f"-{tag} {pair[1][:180]}")

    # The subjects she has already brought up. Not the sentences - the
    # sentences change and the subject does not, and it is the subject
    # she keeps coming back to, night after night. Saying it again in
    # different words is still the same remark. Time-bound events whose
    # date has passed are dropped entirely, not rested and offered back.
    used = [str(s).strip() for s in (subjects or []) if str(s).strip()]
    stamp_of = {s: st for s, st in zip(used, stamps or [])}
    used = [s for s in used if not _ended_subject(s, stamp_of.get(s), now)]
    rested_set = _rested_subjects(used, [stamp_of.get(s) for s in used], now)
    fresh = [s for s in used if s not in rested_set]
    rested = [s for s in used if s in rested_set]
    if fresh:
        body.append("")
        body.append("Subjects you have already brought up in this room "
                    "(pick a different one - a new angle on the same "
                    "subject is still the same subject):")
        for subject in fresh[-SUBJECT_MEMORY:]:
            body.append(f"- {subject[:120]}")
    if rested:
        # The subjects she said a while ago are hers again. A room that
        # has been quiet for hours has run out of new things, and a bot
        # that has said everything once is not a bot that should be
        # silent for ever - that is how the live room ended up with the
        # decision "nothing worth saying" every minute for two hours,
        # with a full window and nothing new in the feed.
        body.append("")
        body.append("Subjects you have not brought up for a while - you "
                    "may return to one of these if there is nothing new "
                    "to say:")
        for subject in rested[-SUBJECT_MEMORY:]:
            body.append(f"- {subject[:120]}")

    body.append("What has been said, oldest first (time of each message):")
    for pair in recent:
        age = _age_label(pair[2], now) if len(pair) > 2 else ""
        tag = f" [{age}]" if age else ""
        body.append(f"-{tag} {pair[0]}: {pair[1][:180]}")

    # Related lines belong together, not scattered through a flat wall.
    # This is how the bot sees that "Các công thức trick", "Thêm 10 cái
    # nữa" and "lợi dụng các trick ma trận" are one thread, and that a
    # market question and a weather question are two different ones.
    if any(len(pair) > 2 and pair[2] for pair in recent):
        import topics as topic_mod

        grouped = topic_mod.cluster(recent)
        if grouped:
            body.append("")
            body.append("Topics in this room (related lines go together):")
            for t in grouped:
                span = _age_label(t.last_at, now)
                ended = " [OVER - do not bring up]" if t.ended(now) else ""
                body.append(f"- {t.label} [{span} ago]{ended}: "
                            + " / ".join(p[1][:70] for p in t.messages[-3:]))

    # The news the room's other channel has been given. This is not a
    # subject on its own - it is what Lain knows about today. A person
    # in a room has read some of this; the question is whether it has
    # anything to do with what the room is talking about.
    if news:
        from newsfeed import brief

        body.append("")
        body.append("News from another channel in this server today "
                    "(you have read this; the room has not necessarily "
                    "discussed it):")
        for item in news[:4]:
            text = brief(item)
            if text:
                body.append(f"- {text}")

    return "\n".join(body)


# ---------------------------------------------------------------------------
# The line
# ---------------------------------------------------------------------------

async def write_line(*, kind: str, target: str, bot_name: str,
                     bot_aliases=(), roster=None, speaker=None,
                     user_facts: dict | None = None, voice_lines=(),
                     history=(), news=None, found="", language="",
                     said_before=(), lines=(), avoid: str = "",
                     model: str = "") -> str:
    """The sentence itself, in the room's voice.

    This is Neuro-sama's shape: one prompt - the character, what she
    knows, the room, and then her name - and the model continues as
    her. There is no instruction telling it what to say, because that
    is what produced the caption voice: handed a sentence to
    paraphrase, a model writes a caption.

    `model` is the model this room chose with !model. It is put first
    in the chain, with the rest kept behind it as fallbacks - the same
    choice that decides who answers a message decides who writes the
    unprompted ones.
    """
    from prompts import build_proactive_prompt, build_proactive_turn

    system = build_proactive_prompt(
        user_facts or {},
        shared=True,
        roster=roster,
        bot_name=bot_name,
        bot_aliases=bot_aliases,
        voice_lines=voice_lines,
        kind=kind,
        target=target,
        news=news,
        found=found,
        language=language,
        said_before=list(said_before or [])[-3:],
    )
    turn = build_proactive_turn(
        bot_name=bot_name,
        news=news,
        found=found,
        target=target,
        lines=lines,
        avoid=avoid,
    )
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": turn}]

    from config import chain_with_model, provider_chain

    chain = chain_with_model(model) if model else provider_chain()

    for _name, client, chosen in chain:
        try:
            text = await modelcall.complete(
                client, chosen, messages, provider=_name, thinking=False,
                temperature=0.8, max_tokens=300)
        except Exception as exc:
            print(f"proactive: {chosen} failed: {str(exc)[:120]}")
            continue
        text = _clean_generated(text, bot_name)
        if text:
            return text
    return ""


def _clean_generated(text: str, bot_name: str = "Lain") -> str:
    """The first line of what came back, without the name on the front.

    The model is continuing from "Lain:", so sometimes it writes the
    name again, and sometimes it writes a line and then a thought about
    the line. Only the first line is the line.
    """
    text = (text or "").strip()
    if not text:
        return ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        prefix = f"{bot_name}:"
        if line.lower().startswith(prefix.lower()):
            line = line[len(prefix):].strip()
        if line:
            return line
    return ""


# ---------------------------------------------------------------------------
# The line, checked
# ---------------------------------------------------------------------------

_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
)

# Things a proactive line must not do. The factuality one is from the
# survey on proactive dialogue: the system contributes more of its own
# information when it speaks first, so it has to be more careful about
# what that information is.
_NOT_ALLOWED = (
    ("i looked up", "claims to have looked something up"),
    ("i searched", "claims to have searched"),
    ("i found", "claims to have found something"),
    ("i read", "claims to have read something"),
    ("i checked", "claims to have checked something"),
    ("i just saw", "claims to have seen something"),
    ("i'm an ai", "talks about itself being an ai"),
    ("as an ai", "talks about itself being an ai"),
    ("let me know if", "ends with a service sign-off"),
    ("hope this helps", "ends with a service sign-off"),
    ("feel free to", "ends with a service sign-off"),
)


def check_line(text: str, roster=None) -> tuple[bool, str]:
    """Is this a line the bot may say unprompted?

    Returns (yes, why-not).
    """
    from guard import (dig_problem, handle_problem, kinship_mix,
                       kinship_wrong_person, partner_problem, register_problem,
                       sanitize_reply)
    from prompts import proactive_examples

    text = (text or "").strip()
    if not text:
        return False, "it is empty"
    if len(text) > PROACTIVE_MAX_LINE_CHARS:
        return False, f"it is {len(text)} characters long"
    if "\n" in text.strip():
        return False, "it is more than one line"
    if "**" in text or text.startswith("#"):
        return False, "it is decorated"
    if _EMOJI.search(text):
        return False, "it has an emoji"
    low = text.lower()
    for phrase, why in _NOT_ALLOWED:
        if phrase in low:
            return False, why

    # One line, one way of calling somebody. "e có sướng đấy chứ a" calls
    # the same person two different things in the same breath, and the
    # room's log had several of them.
    mixed = kinship_mix(text)
    if mixed:
        return False, f"it mixes two kinship terms ({mixed})"

    # And the person named in the line has to be called by their own
    # term: Jade is "em", Damian is "anh". A line that names somebody
    # and then calls them by the other one is wrong.
    people = _roster_terms(roster)
    wrong = kinship_wrong_person(text, people)
    if wrong:
        return False, wrong

    # Never by the handle. Jade is "jade_m8" on Discord and "em" here;
    # a line that says "jade_m8" is the bot using its mother's username.
    # It happened twice in one afternoon and the room complained about
    # the register, so it stopped being the prompt's job.
    handle = handle_problem(text, people)
    if handle:
        return False, handle

    # And the two things the daughter-register rule in the prompt could
    # not hold on its own: the partner register ("is that the girlfriend
    # act") and the put-down ("silence is her whole brand"). Both were
    # said live, on the same afternoon, after the prompt had banned them.
    partner = partner_problem(text)
    if partner:
        return False, f"it is in the partner register ({partner})"
    dig = dig_problem(text)
    if dig:
        return False, f"it reduces somebody in the room to a type ({dig})"

    # The examples in the prompt are there for the tone. A model asked to
    # continue a transcript will sometimes continue it with one of them
    # instead of with its own words, and a bot that says the same three
    # sentences on rotation is worse than one that says nothing.
    #
    # Only the word-for-word case is checked. There used to be a second
    # check - "the subject swapped out" - which fired when a line shared 60%
    # of an example's words, and it measured the words rather than the
    # subject. It was meant to catch a model reaching for an example and
    # changing the noun in it. What it actually did was refuse the sentence
    # shape, because the shared words were the furniture: measured on the
    # room's own log, a line about AI labs pausing encryption research
    # shared 5 of 6 words (83%) with "wait, they actually shipped that?
    # that's wild" - and so did a genuine canned echo of that same example.
    #
    # 83% and 83%. A metric that scores the thing it is meant to catch and
    # the thing it is meant to let through at exactly the same number has no
    # signal in it, and a check with no signal can only ever refuse a good
    # line - which is how the room's unprompted lines were being lost after
    # every gate had already said yes.
    #
    # So the overlap check is gone. The word-for-word one stays, because it
    # is exact and cannot be fooled by shape.
    words = _words(text)
    for example in proactive_examples("") + proactive_examples("English"):
        example_words = _words(example)
        if not words or not example_words:
            continue
        if words == example_words:
            return False, "it is one of the example lines, word for word"

    problem = register_problem(text)
    if problem:
        return False, f"it is in the wrong register ({problem})"
    cleaned = sanitize_reply(text)
    if not cleaned.strip():
        return False, "it is nothing but scaffolding"
    return True, "ok"


def _roster_terms(roster) -> list[tuple[str, str]]:
    """The people in the room, and the term each of them goes by.

    The names are the room's own, read from the roster, so this is a
    list of (name, term) pairs and the guard can check a line that names
    somebody against the term that belongs to them.
    """
    try:
        from config import kinship_for
        from people import plain_name
    except Exception:
        return []

    out: list[tuple[str, str]] = []
    for entry in roster or []:
        if not isinstance(entry, dict):
            continue
        term = kinship_for(entry.get("id"))
        if not term:
            continue
        name = plain_name(entry.get("plain") or entry.get("name") or "")
        if name:
            out.append((name.lower(), term[0]))
    return out


def clean_line(text: str) -> str:
    """The line as it should be posted."""
    from guard import sanitize_reply

    return sanitize_reply(text or "").strip()


def _words(text: str) -> set:
    """The words of a line, for comparing one line with another.

    The short ones are left out. "có", "là", "và" and "of" are in half
    the sentences ever written, so a line that shares one of them with
    another line has not really said the same thing.
    """
    return {w for w in re.findall(r"\w+", (text or "").lower())
            if len(w) > 2}


# The words that are only the furniture of a sentence: articles,
# pronouns, auxiliaries, prepositions, conjunctions, and the handful of
# Vietnamese ones that are in every other word. They are in half the
# lines ever written, so a line that shares one of them with another
# line has not really said the same thing - and a check that counted
# them would call every Vietnamese line the same as every other one.
_TOPIC_STOP = {
    # English
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "am", "and", "or", "but", "of", "in", "on", "at", "for", "to", "with",
    "that", "this", "these", "those", "it", "its", "i", "you", "your",
    "they", "we", "he", "she", "them", "him", "her", "me", "my", "us",
    "not", "no", "yes", "so", "just", "still", "very", "really", "too",
    "also", "there", "here", "what", "when", "where", "who", "why", "how",
    "do", "does", "did", "can", "could", "will", "would", "should", "if",
    "than", "then", "because", "as", "by", "from", "up", "down", "out",
    "into", "over", "about", "after", "before", "all", "any", "some",
    "more", "most", "much", "many", "one", "two", "get", "got", "like",
    "lol", "ok", "okay", "ur", "ima", "dont", "doesnt", "isnt", "wont",
    "cant", "aint", "lets", "thats", "tho", "cuz", "wanna", "gonna",
    "kinda", "yo", "sup", "nah", "hmm", "huh", "wow", "omg", "yep",
    # Vietnamese, written both ways: the room writes them with accents
    # and without them, and the check has to see both.
    "và", "va", "mà", "ma", "nhưng", "nhung", "rồi", "roi", "đây", "day",
    "đó", "do", "này", "nay", "thế", "the", "vậy", "vay", "luôn", "luon",
    "vẫn", "van", "cũng", "cung", "đều", "deu", "ra", "lên", "len",
    "xuống", "xuong", "về", "ve", "từ", "tu", "bằng", "bang", "cho",
    "với", "voi", "của", "cua", "là", "la", "có", "co", "không", "khong",
    "được", "duoc", "thì", "thi", "mày", "may", "tao", "mình", "minh",
    "anh", "em", "tui", "tớ", "to", "nó", "no", "ta", "chứ", "chu",
    "hả", "ha", "nhỉ", "nhi", "nhé", "nhe", "ạ", "a", "à", "ơi", "oi",
    "haha", "mấy", "may", "cái", "cai", "con", "nào", "nao", "gì", "gi",
    "v", "l", "r", "e", "i", "j", "m8", "y", "u", "w", "k",
    # The frame of an opinion. "lạ thật", "nghe", "thấy" and "nói" are
    # in every remark anybody makes, so two remarks about entirely
    # different things share them - and a check that counted them would
    # call the deadline and the music the same story.
    "lạ", "thật", "quá", "nghe", "thấy", "nói", "noi", "giống", "như",
}

_TOPIC_WORD = re.compile(
    r"[\w\u00e0-\u1ef9\u0111]+", re.UNICODE)


def topic_words(text: str) -> set:
    """The words of a line that name what it is about.

    The furniture is left out, so two lines about the same thing look
    like two lines about the same thing even when they share none of
    the small words.
    """
    words = [w.lower() for w in _TOPIC_WORD.findall(text or "")]
    return {w for w in words if len(w) > 1 and w not in _TOPIC_STOP}


def same_story(new: str, old: str, threshold: float = 0.35) -> bool:
    """Are these two lines about the same thing?

    The bot said fourteen lines in a row about AI content being
    mediocre - "mấy bài về AI 2024 đọc xong thấy hù hù quá đấy", "mấy
    bài về AI âm nhạc cũng vậy", "cái nhạc AI nghe như thiếu cái linh
    hồn" - and every one of them was a different sentence about the
    same remark. A word-for-word check does not see that: the sentences
    share almost no words.

    What they share is the subject. So the words that name the subject
    are counted, and when a third of the new line's words are already
    in an old one, it is the same remark again.
    """
    new_words = topic_words(new)
    old_words = topic_words(old)
    if not new_words or not old_words:
        return False
    shared = new_words & old_words
    if len(shared) / len(new_words) >= threshold:
        return True
    # A short new line that is entirely inside an old one is the same
    # remark, whatever the words are.
    if len(new_words) <= 4 and new_words <= old_words:
        return True
    return False


def repeats(text: str, lines, threshold: float = 0.8) -> bool:
    """Is this line the same thing as one the bot already said?

    The rule is the Neuro one: if nobody answered what you said, move
    on and change the subject. A bot that says the same sentence every
    two minutes is not talking, it is stuck - and it reads worse than
    saying nothing at all.

    Only the last few of the bot's own lines count. A subject the bot
    came back to a week later is not a repetition; a subject it is
    still on is.
    """
    new = _words(text)
    if not new:
        return False
    # Either shape: (who, said) pairs from the room's record, or her own
    # lines alone. A caller that guessed wrong used to put a pair where a
    # string was wanted and the whole check died.
    said_before = []
    for item in lines or ():
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            if str(item[0]) == "the bot":
                said_before.append(str(item[1]))
        else:
            said_before.append(str(item))
    for said in said_before[-SAME_REMARK_WINDOW:]:
        old = _words(said)
        if not old:
            continue
        # How much of the new line was already in the old one. Containment
        # rather than overlap: a longer old line that contains the new
        # one is still the same remark.
        if len(new & old) / len(new) >= threshold:
            return True
    # And the same remark in different words.
    for said in said_before[-SAME_REMARK_WINDOW:]:
        if same_story(text, said):
            return True
    return False


# ---------------------------------------------------------------------------
# The whole thing
# ---------------------------------------------------------------------------

async def speak_once(*, channel_id: str, channel, bot, bot_name: str,
                     bot_aliases=(), roster=None, lines=(),
                     said_before=None,
                     people: str = "", channel_name: str = "",
                     now: float | None = None, news=None,
                     model: str = "", initial_problem: str = "") -> str:
    """Try to say one unprompted thing in this channel.

    Returns the message that was sent, or "" if nothing was. Every step
    of it can end in silence, and that is the normal outcome.

    `said_before` is the bot's own recent lines, at full length, from the
    room's record - what the repeat check compares a new line against.
    The classifier's window is thirty messages cut to three hundred
    characters each, and a long answer loses the words that would have
    named it as the same subject again.

    `model` is the model this room chose with !model. The decision
    about whether to speak stays on NVIDIA - it is a scan of the room,
    and a scan that quietly fell through to another provider would be
    another model's opinion rather than a fallback for a failed one.
    """
    now = now if now is not None else time.time()

    state = await load_state(channel_id)
    # This room's people are part of the state now. A subject is written
    # with them - Jade is "jade_m8" on Discord and "em" here - and the
    # line the model writes about a subject named after a username is
    # refused by the register check, which is how the room got a bot that
    # stopped talking. The roster is the only place the term is known,
    # so it is carried into the state rather than left in a process that
    # may not have read the room from Discord.
    if roster:
        pairs = _roster_terms(roster)
        if pairs and list(state.people) != [f"{n}|{t}" for n, t in pairs]:
            state.people = [f"{n}|{t}" for n, t in pairs]
            _changed(state, "people")
    idle_minutes = ((now - state.last_human) / 60) if state.last_human else None

    kind, target, query, score, why_name = await decide_moment(
        bot_name=bot_name,
        people=people,
        channel_name=channel_name or f"channel {channel_id}",
        lines=lines,
        now=now,
        news=news,
        idle_minutes=idle_minutes,
        subjects=[clean_subject(s, _roster_terms(roster))
                      for s in state.subjects],
        stamps=state.subject_stamps,
        reads=state.reads,
        ignored=state.ignored,
        initial_problem=initial_problem,
    )
    if not kind:
        # Why it is quiet, in the room's own record. The first version of
        # the scored decision logged every refusal as "nothing worth
        # saying", and a room that went silent for days could not be told
        # apart from a room with nothing to say - which is how the
        # motivation floor stayed wrong for as long as it did.
        why = (f"the moment was scored {score} "
               f"({why_name or 'no reason given'}), and the floor is "
               f"{MOMENT_MOTIVATION}" if score else "nothing worth saying")
        print(f"proactive: staying quiet in {channel_id} - {why}")
        note_decision(channel_id, f"QUIET - {why}", now)
        await save_state(channel_id)
        return ""

    # A silent action: she does something and says nothing. The one worth
    # having is reading something up and keeping it, so a later question
    # is answered from what she already read instead of a fresh search.
    # `query` is the moment-decision asking for a lookup; the point is
    # that no line gets written.
    if kind == SILENT_ACTION and query:
        print(f"proactive: silently reading {query!r} in {channel_id}")
        found = await gather(query, channel_id=channel_id)
        note_decision(channel_id,
                      f"silent read - {query}", now)
        remember_read(channel_id, query)
        await save_state(channel_id)
        return ""

    # Look something up, so the line is about something real. The
    # moment-decision asked for it; this is where it happens.
    found = ""
    if query:
        print(f"proactive: looking up {query!r}")
        found = await gather(query, channel_id=channel_id)
        # And remember having read it, whichever path the lookup came down.
        # It used to be remembered only on the silent-read branch, which is
        # where the idea was born - and the live room showed the cost: on
        # the eighth, fifteen `proactive_read` rows of the same subject
        # inside a quarter of an hour, all of them this branch, because a
        # lookup that comes with a line is still a lookup and the next
        # decision still has to know about it.
        if found:
            remember_read(channel_id, query)

    from prompts import voice_examples

    # The voice anchor is the people, not the bot: the bot's own replies
    # are in its voice already, and learning them from itself is how a
    # bot ends up quoting itself.
    human = [{"role": "user", "content": pair[1]}
             for pair in (lines or []) if pair[0] != "the bot"]
    voice_lines = voice_examples(human, limit=3)
    # The bot's own lines, at full length, from the room's record. The
    # thirty-message window is cut to three hundred characters a line
    # and a long answer loses the words that would name it as the same
    # subject again - which is how the rabies answer came back as a new
    # subject eight of its own lines later. The room's record is fall
    # back on when the caller did not read it.
    # One shape, whatever the caller hands in. `_said_before` gives
    # (who, said) pairs and the no-caller path gives her own lines alone,
    # so `said_before` could be either - and the live room showed the cost:
    # `'tuple' object has no attribute 'lower'`, every other tick, because a
    # pair reached a word-check that wanted a string. Both readers want a
    # different thing, so neither is served by guessing.
    if said_before is None:
        said_before = [(pair[0], pair[1]) for pair in (lines or [])
                       if pair[0] == "the bot"]
    pairs = []
    for item in said_before or []:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            pairs.append((str(item[0]), str(item[1])))
        else:
            pairs.append(("the bot", str(item)))
    said_before = pairs
    hers = [said for who, said in said_before if who == "the bot"]
    # What somebody asked for wins over what the room happens to be
    # saying now. The room asked for English, and the bot answered in
    # English and then went back to Vietnamese on the next line.
    language = current_language(channel_id, now) or _language(lines)

    async def _write(subject: str, avoid: str = "", found_text: str = "") -> str:
        """One line, written for this subject."""
        return await write_line(
            kind=kind,
            target=subject,
            bot_name=bot_name,
            bot_aliases=bot_aliases,
            roster=roster,
            voice_lines=voice_lines,
            news=news,
            found=found_text,
            language=language,
            said_before=said_before,
            lines=lines,
            avoid=avoid,
            model=model,
        )

    async def _why_not(text: str) -> str:
        """Why this line may not be said, or "" if it may.

        Three things stand in the way, and they are checked in the order
        of how cheap they are: the register and the shape, then the words
        already said, then the model's own reading of the line against
        the ones before it.
        """
        ok, why = check_line(text, roster)
        if not ok:
            return why
        if repeats(text, said_before):
            return "it repeats what was already said"
        return ""

    # The room is told a moment is being written, in the shape that
    # cannot abort it - see discord_utils.typing_while.
    from discord_utils import typing_while

    async with typing_while(channel):
        text = await _write(target, found_text=found)
    if not text:
        print(f"proactive: no line came back in {channel_id}")
        note_decision(channel_id, f"dropped - no line came back "
                                  f"(about {target})", now)
        await save_state(channel_id)
        return ""

    refused = await _why_not(text)

    # And the self-check: the same point in other words, or in another
    # language, is the same remark. The word check cannot see that, so a
    # model reads the line and the lines before it.
    if not refused:
        refused = await _same_remark(text, hers, bot_name=bot_name)

    # A refused line is not thrown away: it is written again, about
    # something else. A filter that can only throw lines away makes the
    # bot quiet, and the room found that out the hard way - on the 5th of
    # December the bot's own record of its last decision in the room was
    # `dropped - it calls jade_m8 by their handle - they are 'em'`, and
    # after that it said nothing for the rest of the day, because every
    # subject it had left was named after somebody's username and every
    # line it could write about them was refused. The refusal has to be
    # a reason to look for something else, not a reason to stop.
    first_line = text
    if refused:
        print(f"proactive: the line {text!r} was refused ({refused}) - "
              f"looking for something else in {channel_id}")
        kind2, target2, query2, _score2, _why2 = await decide_moment(
            bot_name=bot_name,
            people=people,
            channel_name=channel_name or f"channel {channel_id}",
            lines=lines,
            now=now,
            news=news,
            idle_minutes=idle_minutes,
            subjects=[clean_subject(s, _roster_terms(roster))
                      for s in list(state.subjects) + [target]],
            avoid=text,
            stamps=list(state.subject_stamps) + [time.time()],
            reads=state.reads,
        )
        if not kind2:
            print(f"proactive: nothing else worth saying in {channel_id} - "
                  f"staying quiet")
            note_decision(channel_id,
                          f"dropped - {text!r} was refused ({refused}), and "
                          f"there was nothing else",
                          now)
            await save_state(channel_id)
            return ""
        found2 = await gather(query2) if query2 else ""
        target, found = target2, found2
        text = await _write(target, avoid=text, found_text=found2)
        if not text:
            print(f"proactive: no second line came back in {channel_id}")
            note_decision(channel_id,
                          "dropped - no second line came back after the first "
                          "was refused", now)
            await save_state(channel_id)
            return ""
        refused = await _why_not(text)
        if not refused:
            refused = await _same_remark(text,
                                         hers + [first_line],
                                         bot_name=bot_name)
        if refused:
            print(f"proactive: the second line was refused too ({refused})")
            note_decision(channel_id,
                          f"dropped - {text!r} was refused ({refused})",
                          now)
            await save_state(channel_id)
            return ""
        rewritten = True
    else:
        rewritten = False

    line = clean_line(text)
    if not line:
        return ""

    # The same rules as every other message the bot sends: a tag that
    # is an address pings, a tag that is somebody being talked about is
    # written out as their name, and the server-wide pings never get
    # through.
    from discord_utils import send_long

    sent = await send_long(channel, line, render_math=False)
    if not sent:
        note_decision(channel_id, "dropped - the line could not be sent", now)
        await save_state(channel_id)
        return ""
    # It was said, so it is part of the room now. The bot has to be able
    # to find its own words when somebody asks about them later.
    await remember_said(channel_id, line)
    note_proactive(channel_id, now)
    # Remember the subject, not just the sentence. The sentences change
    # and the subject does not - it is what she keeps coming back to.
    #
    # And the subject is the one the line is actually about, not the one
    # the decision claimed. The decision called it "recent tech
    # developments" and the line was about AI music; the words of the
    # line are what the next decision has to avoid.
    note_subject(channel_id,
                 f"{target} - about: {' '.join(sorted(topic_words(line)))}",
                 roster)
    # And keep the whole state, so a deploy does not wipe the memory of
    # having spoken and start the flood over.
    #
    # A line that was written again is said as one, but the record says
    # what happened: the filter changed the line rather than only
    # throwing it away, and that is worth being able to see.
    if rewritten:
        note_decision(channel_id,
                      f"rewritten - {first_line!r} was refused, so she said "
                      f"something else: {line}",
                      now)
    else:
        note_decision(channel_id, f"said - {line}", now)
    await save_state(channel_id)
    print(f"proactive: said something in {channel_id}: {line}")
    return line
