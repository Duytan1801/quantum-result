"""When the bot answers, when it stays quiet, when it speaks first.

This is the decision algorithm as a set of named stages, in the order the
bot asks them. The room drew it as a flowchart; this is that flowchart in
code, with each stage answerable on its own and testable on its own.

                    message arrives
                          |
              (1) is it for Lain at all? -- no --> quiet, update state
                          |
              (2) is it addressed or a thread? -- no --> (6)
                          |
              (3) brief or thorough? --> aside | question | deep
                          |
              (4) is it a trigger or a task? --> do it / answer it
                          |
              (5) is the topic new but connected? --> ask a question
                          |
              (6) final call: speak, wait, or stay quiet
                          |
                    update state, continue

Stages 1-2 are free and exact: a mention, a reply, a name at the front, a
follow-up in a thread the bot is in. Stage 1 also has a **negative** half,
which the earlier code did not: a message that is only a reaction or an
affirmation - `yes`, `ok`, `=)))`, `:>` - is somebody acknowledging, not
asking. Sending those to the model was how the bot answered `yes` in a room
where nobody had asked it anything, which is the opposite of the consultant
register the room asked for: a consultant waits until there is a question.

Stages 3-5 need reading, and the scanner does that. The daughter register is
not a stage: it is how every stage is written, so no branch ever says
"Bạn", calls somebody by their handle, or talks like a helpdesk.
"""

import re

# A message made only of acknowledgement, laughter, faces, or punctuation.
# A consultant does not treat "yes" as a request for advice, and a daughter
# does not answer ":>" as if she had been asked something.
_FACE = re.compile(r"^[=:xX;][\s\)\(\-<>/\\DdOo]*(?:\)+|\(+|D+|<3|:3)+$")
_WORD_REACTION = re.compile(r"[\w']+", re.UNICODE)

REACTIONS = {
    # English and Vietnamese acknowledgements that are answers to somebody
    # else, not questions to the bot.
    "yes", "yeah", "yep", "yup", "ok", "okay", "oke", "k", "kk", "sure",
    "lol", "lmao", "haha", "hahaha", "lolol", "nice", "wow", "omg",
    "no", "vâng", "dạ", "ừ", "uh", "uhm", "oke", "được", "dc", "co", "có",
    "không", "ko", "khm", "nope", "nah", "thôi", "rồi", "roi", "vậy",
    "vay", "thật", "that", "same", "fr", "fair", "agreed", "true",
    "bruh", "dude", "damn", "sheesh", "sad", "sigh", "ya", "ye",
}

# A bare emoji, on its own or repeated.
_EMOJI = re.compile(
    r"^[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D\s]+$", re.UNICODE)


def is_reaction(text: str) -> bool:
    """Is this a response to somebody else rather than a turn for the bot?

    Deliberately narrow. A reaction has no question, no request, and no
    subject - it is a face, an acknowledgement, or a bare emoji. Anything
    that could be an answer goes to the scanner, because a rule that
    swallowed real questions would be worse than one that let a `yes`
    through.
    """
    raw = (text or "").strip()
    if not raw:
        return True
    # A face or emoji can carry trailing punctuation - "=))))???" is
    # still a face, not a question. Check the shape before the "?"
    # escape for real words.
    face_body = raw.rstrip("?!.,; ")
    if _EMOJI.match(face_body):
        return True
    if _FACE.match(face_body):
        return True
    words = [w.lower().strip(".,!") for w in _WORD_REACTION.findall(raw)]
    if not words:
        return True
    if "?" in raw:
        return False
    return all(w in REACTIONS for w in words)


STAGES = (
    "for_bot",
    "addressed",
    "shape",
    "trigger",
    "connected",
    "final",
)


def stage_name(index: int) -> str:
    """The stage a decision was settled at, for the decision log."""
    return STAGES[max(0, min(index, len(STAGES) - 1))]
