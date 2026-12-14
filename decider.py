"""When to speak, as typed decisions instead of generated text.

The detector used to ask a chat model to answer with two characters, and
then parse the answer. That kept failing in ways that cost the room a reply:

  * Bolt was marked DEGRADED upstream, so every scan was an HTTP 400.
  * Step-5 emitted `<tool_call>` as prose, so a tool round became the answer.
  * A malformed `SPEAK 3 | ...` looked like a quiet decision.

None of those are problems a *decision* model has. `pplx-decider-v1.3` takes
a state and a set of typed questions and returns probabilities:

  `noul`   yes/no, as P(true) between 0 and 1
  `choice` one of the options, with probabilities and confidence
  `score`  a weighted mean over an ordered rubric

The answers are values, not prose, so there is nothing to parse and no format
to get wrong. This module owns those calls; `presence.py` and `proactive.py`
decide what the thresholds mean.

It is on by default because the detector is the thing that decides whether
the room gets answered at all, and a typed answer is strictly safer than a
generated one. If the endpoint is down, the caller falls through to its
existing chain rather than going silent.
"""

import json
import os
import urllib.error
import urllib.request

from config import NVIDIA_API_KEY, NVIDIA_API_URL

DECISION_URL = NVIDIA_API_URL + "/decisions"
DECISION_MODEL = os.getenv("DECISION_MODEL", "perplexity-ai/pplx-decider-v1.3")
DECISION_TIMEOUT = float(os.getenv("DECISION_TIMEOUT", "30"))
HISTORY_RETRIEVAL = os.getenv("DECISION_HISTORY", "0").lower() not in ("0", "false", "no")

DECISION_ENABLED = os.getenv("DECISION_ENABLED", "1").lower() not in (
    "0", "false", "no")

# A message is for the bot above this probability. Below it, the room is
# talking to somebody else and the bot stays out of it.
FOR_BOT_THRESHOLD = float(os.getenv("DECISION_FOR_BOT", "0.90"))

# The speaker has finished their turn above this one. Below it, the bot
# waits a few seconds instead of answering a half-typed sentence.
FINISHED_THRESHOLD = float(os.getenv("DECISION_FINISHED", "0.55"))

SHAPES = ("aside", "question", "deep")

SHAPE_QUESTION = {
    "type": "choice",
    "instructions": "What kind of reply does this message want?",
    "criteria": {
        "aside": "a passing remark - a line back at most, no lookup",
        "question": "something with an answer - a fact, a definition, "
                    "what somebody said or did",
        "deep": "a real job - a lookup, code, a file, a calculation, a paper",
    },
}

FOR_BOT_QUESTION = {
    "type": "noul",
    "instructions": "Is this message addressed to the bot, or plainly meant "
                    "for it to answer - by name, by a mention, by a reply to "
                    "its words, or as a question asked to the room it sits in?",
}

FINISHED_QUESTION = {
    "type": "noul",
    "instructions": "Has the speaker finished their turn, so that answering "
                    "now would not be cutting them off mid-thought?",
}

MOTIVATION_LEVELS = (
    "would not say it even if asked directly",
    "only if the room has been silent a long time",
    "fine either way - no strong reason to speak",
    "strong desire to take the turn as soon as it comes round",
    "would interrupt to say it",
)

MOTIVATION_QUESTION = {
    "type": "score",
    "instructions": "How strongly does the bot want to say something in this "
                    "room right now, given the conversation, what it already "
                    "said, and how quiet it has been?",
    "criteria": list(MOTIVATION_LEVELS),
}


class Unavailable(Exception):
    """The decisions endpoint could not answer."""


def available() -> bool:
    """Is the typed detector switched on?"""
    return DECISION_ENABLED and bool(NVIDIA_API_KEY)


async def related_history(text: str, scopes, limit: int = 4) -> str:
    """What the room remembers that bears on this message.

    The detector used to see only the last few messages. A bare line like
    "cho lain vào thì sao" means nothing on its own, but with the memory
    that they were just discussing which model to put in the room it is
    plainly a question for the bot. Recent messages give the shape of the
    conversation; retrieved memories give its subject.

    The memories table already has embeddings from the flat store, so this
    is one embed call and one vector search rather than a scan of the room.
    A failure is not a reason to stop answering: the recent messages alone
    are what the detector had before.
    """
    # Off by default: measured on the room's own labelled messages, the
    # retrieved memories pulled the score down from 15/20 to 14/19 and
    # lowered P(for bot) on real questions - the facts were near in
    # meaning but not in the conversation. The recent messages are the
    # useful half, and they are already in the state.
    if not HISTORY_RETRIEVAL or not text or not scopes:
        return ""
    try:
        import memory as flat_memory

        found = await flat_memory.retrieve_memories(
            str(scopes[0]), text, top_k=limit, scopes=[str(s) for s in scopes])
    except Exception as exc:
        print(f"decider: no retrieved history ({str(exc)[:80]})")
        return ""
    if not found:
        return ""
    lines = [f"  - {str(r.get('content') or '').strip()[:180]}" for r in found]
    return ("\nThings this room remembers that are relevant to this "
            "message:\n" + "\n".join(lines) + "\n")


async def decide(state: str, questions: dict) -> dict:
    """Ask the decision endpoint, returning its `answers` map.

    A failed call raises `Unavailable`, never returns a guess - a detector
    that invents an answer is worse than one that falls through to the
    caller's next model.
    """
    if not available():
        raise Unavailable("the decisions endpoint is off")
    payload = json.dumps({
        "model": DECISION_MODEL,
        "state": str(state or "")[:12000],
        "questions": questions,
    }).encode()
    request = urllib.request.Request(
        DECISION_URL, data=payload, method="POST",
        headers={"Authorization": f"Bearer {NVIDIA_API_KEY}",
                 "Content-Type": "application/json"})

    def _post():
        with urllib.request.urlopen(request, timeout=DECISION_TIMEOUT) as resp:
            return json.loads(resp.read().decode())

    import asyncio

    try:
        result = await asyncio.to_thread(_post)
    except Exception as exc:
        raise Unavailable(str(exc)[:160]) from exc
    answers = result.get("answers") or {}
    if not answers:
        raise Unavailable("the endpoint returned no answers")
    return answers


def probability(answers: dict, name: str) -> float | None:
    """The yes-probability of a `noul` answer."""
    item = answers.get(name) or {}
    value = item.get("noul")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def choice(answers: dict, name: str) -> str:
    """The selected option of a `choice` answer."""
    item = answers.get(name) or {}
    found = str(item.get("choice") or "").strip().lower()
    return found if found in SHAPES else ""


def score(answers: dict, name: str) -> float | None:
    """The 0-4 rubric score of a `score` answer."""
    item = answers.get(name) or {}
    value = item.get("score")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


async def turn(state: str) -> dict | None:
    """The three decisions the answering path needs, in one call.

    Returns `{"reply": bool, "shape": str, "finished": bool}` or None when the
    endpoint cannot answer and the caller should use its fallback.
    """
    try:
        answers = await decide(state, {
            "for_bot": FOR_BOT_QUESTION,
            "finished": FINISHED_QUESTION,
            "shape": SHAPE_QUESTION,
        })
    except Unavailable as exc:
        print(f"decider: falling back to the scanner ({exc})")
        return None
    for_bot = probability(answers, "for_bot")
    finished = probability(answers, "finished")
    if for_bot is None:
        return None
    return {
        "reply": for_bot >= FOR_BOT_THRESHOLD,
        "shape": choice(answers, "shape") or "aside",
        "finished": True if finished is None else finished >= FINISHED_THRESHOLD,
        "confidence": for_bot,
    }


async def moment(state: str) -> dict | None:
    """Whether the room wants a word, and how much.

    The typed model decides *whether* to speak and *how strongly*; what to
    say still comes from the writing model, because a decision model does not
    write sentences.
    """
    try:
        answers = await decide(state, {"motivation": MOTIVATION_QUESTION})
    except Unavailable:
        return None
    strength = score(answers, "motivation")
    if strength is None:
        return None
    # The floor lives in proactive.py; this module only reports the score.
    return {"motivation": strength}
