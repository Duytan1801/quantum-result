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
import statistics
from dataclasses import dataclass, field

import topics

DEFAULT_END_GAP = 300.0       # 5 minutes, before a room has history
MIN_END_GAP = 90.0            # never cut across a lively exchange
MAX_END_GAP = 1800.0          # 30 minutes: past this the room is dead
TARGET_CONTINUATION = 0.10    # shortest gap with <=10% topic continuation
MIN_SAMPLES = 25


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

    @property
    def labels(self) -> list[str]:
        return [t.label for t in topics.cluster(self.messages)]


def current(items, *, now: float, end_gap: float = DEFAULT_END_GAP,
            max_span: float = 6 * 3600) -> Conversation:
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
    ended = bool(last) and (now - last) >= end_gap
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

    return Conversation(
        messages=rows[start:],
        initial_problem=opening,
        end_gap=end_gap,
        last_human=last,
        ended_at=last + end_gap if ended else 0.0,
        ended=ended,
        humans=len(speakers),
    )
