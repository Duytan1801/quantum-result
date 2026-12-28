"""When has this room finished talking, and what was the initial problem?

The room's rule: in a group conversation, stay out of it unless somebody
calls Lain directly. When the people are done, give a solution to the
problem they started with. That needs two things the old detector did not
have:

  * a learned "conversation ended" silence span, calculated from this
    room's own history rather than a guessed constant;
  * the first problem of the conversation that just ended, carried into
    the moment the bot finally speaks.

Measured on 2,333 human messages across 38 days of #model, the silence
that separates conversations is not a sharp cliff: after 1 minute 13.7%
of gaps still continue the topic, after 5 minutes 10%, after 8 minutes
8.5%, after an hour 7%. So `learn_end_gap` picks the *shortest* span
whose continuation rate falls below a target, with a minimum sample so
one quiet afternoon cannot set it to an hour.
"""

import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field

import topics

DEFAULT_END_GAP = 300.0       # 5 minutes, before a room has history
MIN_END_GAP = 90.0            # never cut across a lively exchange
MAX_END_GAP = 1800.0          # 30 minutes: past this the room is dead
TARGET_CONTINUATION = 0.10    # shortest gap with <=10% topic continuation
MIN_SAMPLES = 25

DEFAULT_ACTIVE_RATE = 0.6       # msgs/min, before a room has history
ACTIVE_SPEAKER_TARGET = 0.80    # rate at which >=80% of windows are multi-person
ACTIVE_WINDOW = 300.0           # 5 minutes
SINGLE_BURST_MIN = 3            # 3+ messages from one person = they are
                                # working through something, stay out
OTHER_BOT = re.compile(r"<@!?(\d+)>")



def continuation_rate(items, gap_seconds: float) -> tuple[float, int]:
    """Of gaps >= gap_seconds, what fraction still continue the same topic?

    A continuation means the messages across the gap share at least two
    content words with the topic just before it, using the same lexical
    test topics.cluster uses.
    """
    docs = [topics.tokenize(x[1]) for x in (items or [])]
    idf = topics._idf(docs)
    total = 0
    continued = 0
    for i in range(1, len(items)):
        span = float(items[i][2] or 0) - float(items[i - 1][2] or 0)
        if span < gap_seconds or span > 7 * 86400 or span <= 0:
            continue
        prev = set()
        for j in range(max(0, i - 6), i):
            prev |= docs[j]
        total += 1
        if topics.similarity(docs[i], prev, idf, min_shared=2) > 0:
            continued += 1
    return (continued / total if total else 0.0), total


def learn_end_gap(items) -> tuple[float, dict]:
    """The shortest silence span that marks a conversation as finished.

    Returns (seconds, evidence) where evidence is what the calculation
    saw, for the status page and the changelog.
    """
    items = sorted([x for x in (items or []) if len(x) >= 3 and x[2]],
                   key=lambda x: x[2])
    if len(items) < MIN_SAMPLES + 1:
        return DEFAULT_END_GAP, {"samples": len(items),
                                 "reason": "not enough history yet"}

    # Candidate spans from 1.5 min to 30 min, in 30-second steps. Pick the
    # first whose measured continuation rate is at or below the target
    # with a decent number of gaps behind it.
    best = None
    table = []
    gap = MIN_END_GAP
    while gap <= MAX_END_GAP:
        rate, n = continuation_rate(items, gap)
        if n >= MIN_SAMPLES:
            table.append((gap, round(rate, 3), n))
            if rate <= TARGET_CONTINUATION:
                best = (gap, rate, n)
                break
        gap += 30.0

    if best is None:
        # No span reaches the target: use the longest measured one.
        if table:
            gap, rate, n = table[-1]
            return gap, {"samples": n, "continuation": rate,
                         "reason": "longest measured span"}
        return DEFAULT_END_GAP, {"samples": 0,
                                 "reason": "no qualifying gaps"}

    return best[0], {"samples": best[2], "continuation": round(best[1], 3),
                     "target": TARGET_CONTINUATION,
                     "reason": "shortest span at target continuation"}


@dataclass
class Conversation:
    """One group conversation, with its opening problem and end point."""

    messages: list = field(default_factory=list)
    initial_problem: str = ""
    end_gap: float = DEFAULT_END_GAP
    last_human: float = 0.0
    ended_at: float = 0.0
    ended: bool = False
    humans: int = 0
    speed: dict = field(default_factory=dict)
    active_rate: float = DEFAULT_ACTIVE_RATE
    typing: int = 0

    @property
    def group_active(self) -> bool:
        """Is somebody actively working through something right now?

        It is not just the number of speakers. One person firing off five
        messages in two minutes - thinking out loud, asking a series of
        questions, or talking to another bot - is as busy as a room with
        two speakers, and interjecting is the same mistake. Two isolated
        messages an hour apart are not, because the rate is low.
        """
        if self.ended:
            return False
        # Full-Duplex-Bench (Lin et al., 2025) calls this *pause handling*:
        # a silent pause while the other party still holds the floor is not
        # a transition-relevance place. On Discord, the typing event tells
        # us hands are still on the keyboard, so the turn is open even if
        # the learned end-gap has already elapsed.
        if self.typing:
            return True
        # Somebody talking to a different bot in the room is not our turn,
        # at any rate while the exchange is still live.
        if self.speed.get("to_other_bot") and self.speed.get("msgs"):
            return True
        if self.speed.get("rate", 0) < self.active_rate:
            return False
        if self.humans >= 2:
            return True
        return self.speed.get("dominant_msgs", 0) >= SINGLE_BURST_MIN

    @property
    def labels(self) -> list[str]:
        return [t.label for t in topics.cluster(self.messages)]


def current(items, *, now: float, end_gap: float = DEFAULT_END_GAP,
            max_span: float = 6 * 3600,
            active_rate: float = DEFAULT_ACTIVE_RATE,
            typing: int = 0) -> Conversation:
    """The conversation the room is in, and whether it has ended.

    The opening problem is the first substantive human line of the
    current topic run - not the last message, which is often just "ok"
    or "thêm". That is what gets solved once the room goes quiet.
    """
    rows = sorted([x for x in (items or []) if len(x) >= 3],
                  key=lambda x: x[2] or 0)
    human = [r for r in rows if r[0] != "the bot" and (r[1] or "").strip()]
    if not human:
        return Conversation(end_gap=end_gap)

    # Walk backwards through the human lines until a silence longer than
    # end_gap, or a topic break, or max_span. Everything after that is
    # one conversation.
    start = len(human) - 1
    prev_words = topics.tokenize(human[-1][1])
    for i in range(len(human) - 2, -1, -1):
        gap = (human[i + 1][2] or 0) - (human[i][2] or 0)
        if gap > end_gap or gap > max_span:
            break
        words = topics.tokenize(human[i][1])
        if topics.similarity(words, prev_words, {}, min_shared=2) == 0 and gap > 120:
            # Different topic and more than two minutes apart: boundary.
            break
        start = i
        prev_words |= words

    group = human[start:]
    last = float(group[-1][2] or 0)
    ended = bool(last) and (now - last) >= end_gap and not typing
    speakers = {p[0] for p in group}

    # The initial problem: first substantive human line of the group,
    # skipping bare mentions and very short acknowledgements.
    opening = ""
    for who, text, _when in group:
        clean = topics._NOISE.sub(" ", text).strip()
        if len(clean) >= 12 or len(topics.tokenize(clean)) >= 3:
            opening = clean[:240]
            break
    if not opening and group:
        opening = group[0][1][:240]

    speed = chat_speed(rows, now=now, window=max(end_gap, ACTIVE_WINDOW))
    return Conversation(
        messages=rows[start:],
        initial_problem=opening,
        end_gap=end_gap,
        last_human=last,
        ended_at=last + end_gap if ended else 0.0,
        ended=ended,
        humans=len(speakers),
        speed=speed,
        active_rate=active_rate,
        typing=int(typing or 0),
    )

# A live group conversation has a *rate*: people answering each other
# within seconds, not one message every ten minutes. Measured over 2,333
# human messages in #model: below 0.6 msg/min only 11% of 5-minute
# windows had 2+ speakers, at 1-2 msg/min 78%, above 2 msg/min 98-100%,
# and the median gap between messages is ~22 seconds.

def chat_speed(items, *, now: float | None = None,
               window: float = ACTIVE_WINDOW) -> dict:
    """How fast the room is talking right now.

    Returns msgs/min, distinct human speakers, message count, and the
    mean gap between them. Speed is the signal that separates a live
    conversation from two isolated messages that happen to be near each
    other in time.
    """
    rows = sorted([x for x in (items or []) if len(x) >= 3 and x[2]],
                  key=lambda x: x[2])
    end = now if now is not None else (rows[-1][2] if rows else 0.0)
    lo = end - window
    recent = [r for r in rows if lo <= r[2] <= end and r[0] != "the bot"
              and (r[1] or "").strip()]
    n = len(recent)
    rate = n / (window / 60.0)
    speakers = {r[0] for r in recent}
    counts = Counter(r[0] for r in recent)
    dominant, dominant_msgs = (counts.most_common(1)[0] if counts
                               else ("", 0))
    # Is this person firing messages at another bot in the room? Even a
    # single rapid speaker talking to NeoChatty is not our turn.
    to_other_bot = any(OTHER_BOT.search(r[1]) for r in recent)
    gaps = [recent[i][2] - recent[i - 1][2] for i in range(1, n)]
    return {
        "rate": round(rate, 2),
        "msgs": n,
        "speakers": len(speakers),
        "who": sorted(speakers),
        "dominant": dominant,
        "dominant_msgs": dominant_msgs,
        "to_other_bot": to_other_bot,
        "mean_gap": round(statistics.mean(gaps), 1) if gaps else 0.0,
    }


def learn_active_rate(items, *, window: float = ACTIVE_WINDOW) -> tuple[float, dict]:
    """The slowest chat speed that still means a real group conversation.

    Walks candidate rates from 0.2 to 4 msg/min and picks the first at
    which at least ACTIVE_SPEAKER_TARGET of the room's windows have 2+
    human speakers. Learned from this room so a quiet room and a noisy
    one do not share a threshold.
    """
    rows = sorted([x for x in (items or []) if len(x) >= 3 and x[2]],
                  key=lambda x: x[2])
    windows = []
    for i, m in enumerate(rows):
        if m[0] == "the bot":
            continue
        lo = m[2] - window
        group = [x for x in rows[max(0, i - 40):i + 1]
                 if lo <= x[2] <= m[2] and x[0] != "the bot"]
        rate = len(group) / (window / 60.0)
        speakers = {x[0] for x in group}
        windows.append((rate, len(speakers)))
    if len(windows) < 30:
        return DEFAULT_ACTIVE_RATE, {"samples": len(windows),
                                     "reason": "not enough history yet"}
    rate = 0.2
    while rate <= 4.0:
        sub = [w for w in windows if w[0] >= rate]
        if len(sub) >= 20:
            share = sum(1 for w in sub if w[1] >= 2) / len(sub)
            if share >= ACTIVE_SPEAKER_TARGET:
                return round(rate, 2), {
                    "samples": len(sub),
                    "multi_speaker_share": round(share, 3),
                    "target": ACTIVE_SPEAKER_TARGET,
                    "reason": "slowest rate that is a group conversation",
                }
        rate += 0.2
    return 2.0, {"samples": len(windows),
                 "reason": "fallback: only fast windows are multi-person"}

# When2Speak (Nama et al., arXiv 2605.05626) evaluates intervention timing
# with two distinct error rates instead of one accuracy number:
#   FIR = False Interruption Rate (spoke when silence was right)
#   MIR = Missed Intervention Rate (stayed silent when speaking was right)
# On this room's own history we can measure both with behavioural proxies:
# an unprompted bot line nobody answered within 10 minutes is a false
# interruption; a human line addressing the bot that got no answer within
# 2 minutes is a missed intervention. This turns "does the detector work?"
# into a number that can be tracked across changes.
BOT_LABEL = "the bot"
BOT_ID = "1569644550899630112"
# Only calls to THIS bot count as a ground-truth SPEAK opportunity; a
# mention of another person or another bot (<@some-other-id>) does not.
BOT_CALL = re.compile(r"\blain\b|<@!?" + BOT_ID + r">", re.IGNORECASE)


def detector_scores(items, *, bot: str = BOT_LABEL,
                    reply_window: float = 600.0,
                    direct_window: float = 120.0,
                    call_window: float = 90.0) -> dict:
    """Measure the detector's false interruptions and missed calls.

    All inputs are (who, text, timestamp) triples in chronological order.
    No database access: safe to run on exported history and in tests.
    """
    rows = sorted([x for x in (items or []) if len(x) >= 3 and x[2]],
                  key=lambda x: x[2])
    # Tool rows are the bot's own machinery, not another speaker in the
    # room; counting them as human lines would mark unanswered bot lines
    # as "answered" and inflate every score.
    rows = [x for x in rows if x[0] not in ("tool", "web_search",
                                            "verify_claims", "sandbox",
                                            "read_news")]
    unprompted = unprompted_answered = 0
    directs = directs_answered = 0
    for i, (who, text, when) in enumerate(rows):
        if who != bot:
            # A line addressing the bot by name or mention is a ground-truth
            # SPEAK opportunity. Did the bot answer soon?
            if BOT_CALL.search(text or ""):
                directs += 1
                if any(r[0] == bot and 0 <= r[2] - when <= direct_window
                       for r in rows[i + 1:i + 12]):
                    directs_answered += 1
            continue
        if not (text or "").strip() or text.strip() == "*stays quiet*":
            continue
        # No human line in the previous call_window: this was unprompted.
        recent_human = any(r[0] != bot and 0 <= when - r[2] <= call_window
                           for r in rows[max(0, i - 8):i])
        if not recent_human:
            unprompted += 1
            if any(r[0] != bot and 0 <= r[2] - when <= reply_window
                   for r in rows[i + 1:i + 20]):
                unprompted_answered += 1
    fir = (1 - unprompted_answered / unprompted) if unprompted else 0.0
    mir = (1 - directs_answered / directs) if directs else 0.0
    return {
        "unprompted": unprompted,
        "unprompted_answered": unprompted_answered,
        "fir": round(fir, 3),
        "direct_calls": directs,
        "direct_answered": directs_answered,
        "mir": round(mir, 3),
    }
