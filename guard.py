"""The guard: what the bot says on its way out.

Every rule in the prompt is a request, and a request is not a guarantee.
The model still opens with "Great question!", still closes with "Let me know
if you need anything else!", and - after a long personal conversation -
occasionally recites the register rules it was just given, as if the rules
were the answer.

This module is the last thing the reply passes through. It strips the
scaffolding: the bot-speak, the prompt echoes, the sycophancy, and the
"let me look that up" line that should never have been the answer.

Two rules govern how aggressive this is.

**Be conservative.** A reply that has been cut badly is worse than a reply
that keeps one stiff sentence, so every pattern has to be either a whole
line that is clearly scaffolding or a phrase that cannot mean anything else
in context. Nothing here matches on a word alone.

**Never touch the substance.** The numbers, the code, the citations and the
sentences that carry meaning are left exactly as they were. The guard only
removes the wrapper.

The patterns are deliberately conservative about one thing in particular:
"I cannot do X" is a legitimate answer when the thing really cannot be done,
so only the AI-disclaimer shapes ("I'm just an AI", "As a language model")
are removed - never the refusal itself.

Kaiacord does the same thing in its sanitizer: strip the runtime
scaffolding before the message is persisted, so the scaffolding never gets
remembered either.
"""

import re

# ---------------------------------------------------------------------------
# Whole lines that are the prompt talking back
# ---------------------------------------------------------------------------

# The headings and rule lines from the system prompt. If a reply contains
# one of these as a line of its own, the model has started quoting its own
# instructions instead of answering.
_ECHO_LINES = (
    "two registers",
    "how to choose",
    "talking - the default",
    "working - there is a task",
    "when to answer, and when to stay quiet",
    "your tools, for when there is a task",
    "two ways to run code",
    "for academic work",
    "sourcing rules",
    "verification rules",
    "honesty rules",
    "when to delegate",
    "before answering: look at this message only",
    "choose the register",
    "one technical question in the middle",
    "not for the conversation as a whole",
)

# The same rule blocks, but as a bullet or a heading with decoration.
_ECHO_BULLET = re.compile(
    r"^\s*(?:[-*•]|\d+[.)])?\s*"
    r"(?:TALKING|WORKING|talking|working)\s*[-–—:]\s*"
    r".{0,80}$"
)

# ---------------------------------------------------------------------------
# Phrases that are bot-speak wherever they appear
# ---------------------------------------------------------------------------

# The disclaimer family. These are removed even mid-sentence, because
# "I'm just an AI" has no meaning other than "I am about to refuse you".
#
# The Discord-capability statements are NOT in this list: they are removed
# whole, as clauses, further down. Listing them here as well would take
# the phrase out first and leave the rest of the sentence behind.
_AI_DISCLAIMERS = (
    "as an ai language model",
    "as a large language model",
    "as an ai assistant",
    "as an artificial intelligence",
    "as a language model",
    "i am an ai",
    "i'm an ai",
    "i am just an ai",
    "i'm just an ai",
    "i am merely an ai",
    "i'm merely an ai",
    "i am an artificial intelligence",
    "i'm an artificial intelligence",
    "i do not have personal feelings",
    "i don't have personal feelings",
)

# The "let me know if you need anything else" family. These are closers:
# they are stripped from the end of a reply.
_CLOSERS = (
    "i hope this helps",
    "i hope that helps",
    "hope this helps",
    "hope that helps",
    "i hope you find this helpful",
    "hope you find this helpful",
    "let me know if you need anything else",
    "let me know if you need anything",
    "let me know if there's anything else",
    "let me know if there is anything else",
    "feel free to ask me anything",
    "feel free to reach out",
    "if you have any other questions",
    "if you have any further questions",
    "is there anything else i can help with",
    "anything else i can help with",
    "don't hesitate to ask",
    "do not hesitate to ask",
    "happy to help",
    "glad to help",
)

# The "here is the answer" frame. These are openers.
_FRAMES = (
    "here is a helpful response",
    "here's a helpful response",
    "here is my response",
    "here's my response",
    "here is the answer",
    "here's the answer",
    "here is a detailed",
    "here's a detailed",
    "below is a",
    "response:",
    "answer:",
    "output:",
)

# The praise openers. Sycophancy is not warmth; it is a reflex, and it
# makes a reply sound like a form letter.
_SYCOPHANCY = (
    "great question",
    "that's a great question",
    "what a great question",
    "excellent question",
    "that's an excellent question",
    "wonderful question",
    "that's a wonderful question",
    "good question",
    "that's a good question",
    "you're absolutely right",
    "you are absolutely right",
    "that's a completely valid point",
    "that is a completely valid point",
    "that's a very valid point",
    "that's an interesting question",
    "interesting question",
    "great observation",
    "that's a great observation",
)

# The Vietnamese versions of the same few. The bot replies in whatever
# language the room is using, and the scaffolding comes along with it.
_CLOSERS_VI = (
    "hy vọng điều này giúp ích",
    "hy vọng những điều trên hữu ích",
    "rất vui được hỗ trợ",
    "rất vui được giúp đỡ",
    "hãy cho tôi biết nếu bạn cần thêm",
    "nếu bạn cần thêm",
)

_SYCOPHANCY_VI = (
    "câu hỏi hay",
    "đây là một câu hỏi hay",
    "câu hỏi rất hay",
    "bạn hoàn toàn đúng",
)

_AI_DISCLAIMERS_VI = (
    "tôi là một trợ lý ai",
    "mình là một trợ lý ai",
    "tôi chỉ là một ai",
    "là một trợ lý ai",
)

# The Discord-capability family. These are not refusals - they are false
# statements about what the bot can do, and the bot can do them. The whole
# clause goes, rather than the phrase, so that "I can't access Discord
# from here" does not leave "from here" behind.
_CLAUSE_DISCLAIMERS = (
    "i cannot interact with discord",
    "i can't interact with discord",
    "i cannot access discord",
    "i can't access discord",
    "i don't know who you are referring to",
    "i do not know who you are referring to",
    "i cannot interact with mentions",
    "i can't interact with mentions",
)

# A connector left behind at the start of a reply after a clause was
# removed: "..., so I can't help with that" becomes "so I can't help with
# that", which reads as if something before it was still there.
_LEADING_CONNECTOR = re.compile(
    r"^\s*(?:so|but|and|then|therefore|thus|hence|also)\b\s*[,\.]?\s*",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# The "let me do that" line
# ---------------------------------------------------------------------------

# A status line the model writes before it acts. In a turn where it really
# did use a tool, the line is noise; in a turn where it did not, the line
# was a promise instead of an answer.
_LEADING_STATUS = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|alright|sure|right|well|now|here)\s*,?\s*)?"
    r"(?:let me|i(?:'ll| will)|i am going to|i'm going to|going to)\b"
    r"[^.!?\n]*[.!?]?\s*",
    re.IGNORECASE,
)


def _strip_ai_disclaimers(text: str) -> str:
    """Remove the "I am just an AI" family."""
    for phrase in _AI_DISCLAIMERS + _AI_DISCLAIMERS_VI:
        # Match the phrase with the word boundaries around it, and eat the
        # comma or dash that usually follows it.
        pattern = re.compile(
            r"(?<![\w])" + re.escape(phrase) + r"(?![\w])\s*[,\-–—:]*\s*",
            re.IGNORECASE,
        )
        text = pattern.sub("", text)

    # The clause family, which goes whole.
    for phrase in _CLAUSE_DISCLAIMERS:
        pattern = re.compile(
            r"[^.!?,\n]*" + re.escape(phrase) + r"[^.!?,\n]*",
            re.IGNORECASE,
        )
        text = pattern.sub("", text)

    # Whatever is left at the front may start with a connector that used to
    # have something in front of it.
    text = _LEADING_CONNECTOR.sub("", text.lstrip())
    return text


def _strip_line_echoes(text: str) -> str:
    """Drop lines that are the system prompt quoting itself back."""
    kept = []
    for line in text.split("\n"):
        bare = line.strip().lower().lstrip("-*• ").strip()
        bare = re.sub(r"^\d+[.)]\s*", "", bare)
        if bare in _ECHO_LINES:
            continue
        if _ECHO_BULLET.match(line) and len(line.strip()) < 200:
            # A bullet that starts with TALKING or WORKING is the register
            # description, not an answer.
            continue
        kept.append(line)
    return "\n".join(kept)


def _strip_closers(text: str) -> str:
    """Remove the "let me know if you need anything else" family."""
    stripped = text.strip()
    for phrase in _CLOSERS + _CLOSERS_VI:
        pattern = re.compile(
            r"(?<![\w])" + re.escape(phrase) + r"(?![\w])"
            r"[^.!?\n]*[.!?]?\s*$",
            re.IGNORECASE,
        )
        new = pattern.sub("", stripped).strip()
        if new != stripped:
            stripped = new
    return stripped


def _strip_frames(text: str) -> str:
    """Remove a "here is the answer:" frame at the very start."""
    stripped = text.lstrip()
    for phrase in _FRAMES:
        pattern = re.compile(
            r"^\s*" + re.escape(phrase) + r"\s*:?\s*",
            re.IGNORECASE,
        )
        new = pattern.sub("", stripped, count=1)
        if new != stripped:
            stripped = new.lstrip()
    return stripped


def _strip_sycophancy(text: str) -> str:
    """Remove a praise opener."""
    stripped = text.lstrip()
    for phrase in _SYCOPHANCY + _SYCOPHANCY_VI:
        pattern = re.compile(
            r"^\s*" + re.escape(phrase) + r"\s*[!,.]*\s*",
            re.IGNORECASE,
        )
        new = pattern.sub("", stripped, count=1)
        if new != stripped:
            stripped = new.lstrip()
            break
    return stripped


# The acknowledgement opener.
#
# "Mình hiểu rồi, e mệt quá vì hôm nay học nhiều quá." - the reply spends
# its first clause on telling the person that it heard them, and starts
# with nothing. One of those is a tic; every reply starting that way is
# the sound of a bot.
#
# The prompt asks for this not to happen. The prompt is a request, so
# this is the safety net: the opener is cut off when what follows is a
# proper clause. A reply that is *only* an acknowledgement is left
# alone - there is nothing else in it to keep.
_ACKNOWLEDGEMENT_OPENERS = (
    # English
    "absolutely", "certainly", "sure", "of course", "got it", "i see",
    "understood", "noted", "okay", "ok", "right",
    # Vietnamese
    "chắc chắn rồi", "chắc chắn", "được rồi", "mình hiểu rồi",
    "mình hiểu", "ừ", "ok", "oke", "ờ",
)


def acknowledgement_opener(text: str) -> str:
    """The acknowledgement word this reply opens with, if it opens with one.

    Returns the phrase (so the caller can name it in a repair request),
    or an empty string when the reply starts with the actual content.
    """
    if not text:
        return ""
    stripped = text.lstrip()
    for phrase in _ACKNOWLEDGEMENT_OPENERS:
        pattern = re.compile(
            r"^" + re.escape(phrase) + r"(?![^\s,.!?:;])",
            re.IGNORECASE,
        )
        if pattern.match(stripped):
            return phrase
    return ""


def _strip_acknowledgement_opener(text: str) -> str:
    """Take the acknowledgement off the front of a reply.

    Only when the opener is followed by a comma and then a real clause -
    "Mình hiểu rồi, e mệt quá" becomes "e mệt quá", which is what the
    person meant. When the opener is followed by a full stop, cutting it
    would leave a sentence with no subject, so it is left alone and the
    prompt is what has to stop it.
    """
    stripped = text.lstrip()
    for _ in range(3):
        opener = acknowledgement_opener(stripped)
        if not opener:
            break
        pattern = re.compile(
            r"^" + re.escape(opener) + r"\s*,\s*",
            re.IGNORECASE,
        )
        new = pattern.sub("", stripped, count=1)
        if not new.strip() or new == stripped:
            break
        stripped = new
    return stripped


def _strip_leading_status(text: str) -> str:
    """Remove a "let me look that up" line when there is a real answer after it.

    Only the first line is considered, and only when what follows is
    substantial. If the whole reply is "Let me check that", it is kept: in
    that case it is all the model has to say.
    """
    lines = text.split("\n")
    if len(lines) < 2:
        return text
    first = lines[0]
    rest = "\n".join(lines[1:]).strip()
    if len(rest) < 40:
        return text
    match = _LEADING_STATUS.match(first)
    if not match:
        return text
    # The line has to be nothing but the status, not a sentence that happens
    # to start with "let me".
    leftover = first[match.end():].strip()
    if leftover and not leftover.startswith(("and", "but", ",", "-")):
        return text
    return rest


# ---------------------------------------------------------------------------
# The wrong register
# ---------------------------------------------------------------------------
#
# The bot used to answer "Bạn muốn viết văn xin lỗi ba má à? Mình có thể
# giúp bạn..." - formal and casual in the same sentence, in a room where
# nobody says either. The prompt has rules about this, and rules are a
# request, not a guarantee.
#
# There is a second reason to check. The bot's own old replies are in its
# context, and a model adapts to what it reads: one reply in the wrong
# voice makes the next one likely to be in the wrong voice too, and the
# room ends up with a formal bot that cannot stop being formal. Measured
# on the real prompt, a formal reply in the history made the next reply
# formal six times out of eight.
#
# So the wrong register is named, and the answer is asked for again.

# The formal Vietnamese pronouns. "Tôi" is the formal first person and
# "tớ" the literary one; neither is how anybody in this room talks.
_FORMAL_SELF_VI = ("tôi", "tớ")

# The formal second person. "Bạn" is common in ordinary Vietnamese, but
# this room does not use it - and it is the word that makes a reply sound
# like it is being written to a customer rather than to a person.
_FORMAL_ADDRESS_VI = ("bạn",)

# A letter, a formal note, a document. These have a register of their
# own, and the room's register does not apply inside them - a letter to
# somebody's parents is not written the way a chat message is.
_DOCUMENT_MARKERS = (
    "kính gửi", "kinh gui", "kính trình", "trân trọng", "thân chào",
    "đề nghị quý", "đề nghị anh", "đề nghị chị",
)

_VIETNAMESE = re.compile(
    r"[ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]"
)


def _has_vietnamese(text: str) -> bool:
    """Does this reply look like Vietnamese?"""
    return bool(_VIETNAMESE.search(text))


def _is_document(text: str) -> bool:
    """Is this a letter or a formal document rather than a chat message?"""
    low = text.lower()
    if any(marker in low for marker in _DOCUMENT_MARKERS):
        return True
    # A letter set out on its own lines, in italics or in a block quote.
    if "```" in text:
        return True
    if re.search(r"^\s*\*[^*\n]+\*\s*$", text, flags=re.MULTILINE):
        return True
    return False


# The words that follow a kinship term when it is being used as an
# address ("chị ơi") or as the speaker talking about themselves ("chị sẽ
# kiểm tra"). Both are wrong in this room; a term in the middle of a
# sentence about somebody else is not necessarily wrong, so it is left
# alone.
_KINSHIP_FOLLOWERS = (
    "sẽ", "đã", "đang", "có thể", "giúp", "nói", "thấy", "nghe", "biết",
    "lo", "làm", "đợi", "muốn", "không", "đây", "ơi", "nhé",
)

# A kinship term followed by one of these is somebody being talked about
# in the third person - "anh ấy đang bận" - and not somebody being
# spoken to. The bot is allowed to mention Damian in Jade's reply; it
# is not allowed to call Jade "anh".
_KINSHIP_THIRD_PERSON = ("ấy", "đó", "kia", "này")

# The short spellings, and the term they are a short form of.
_KINSHIP_CANONICAL = {"a": "anh", "e": "em"}


def _room_terms() -> tuple[set, dict]:
    """The terms this room actually uses, and what the short ones mean.

    Read from the configuration, so a person added to the room gets a
    term without anybody editing the guard. A term nobody goes by - the
    room has no "chị" - is not in here, and is therefore always wrong.
    """
    try:
        from config import KINSHIP_TERMS
    except Exception:
        return set(), dict(_KINSHIP_CANONICAL)
    valid: set = set()
    for term, spellings in (KINSHIP_TERMS or {}).values():
        valid.add(term)
        for spelling in spellings or ():
            valid.add(spelling)
    return valid, dict(_KINSHIP_CANONICAL)


def _kinship_hits(text: str, valid: set | None = None) -> list[tuple[str, bool]]:
    """The kinship words in a line: the word, and whether it is an address.

    A long term ("anh", "em", "chị") is an address unless it is followed
    by "ấy", "đó", "kia" or "này" - those are somebody being talked
    about in the third person. The exception is a term nobody in the
    room goes by: "chị ấy" is still wrong, because there is no "chị"
    here to be talking about.

    A short term ("a", "e") only counts in a Vietnamese line, where those
    letters are the room's way of writing the terms, and not when the
    word after it is English - "a study" is the article, not an address.
    """
    low = (text or "").lower()
    hits: list[tuple[str, bool]] = []

    for match in re.finditer(r"(?<![\w])(anh|em|chị)(?![\w])", low):
        word = match.group(1)
        after = low[match.end():]
        third = bool(re.match(
            r"\s+(?:%s)\b" % "|".join(_KINSHIP_THIRD_PERSON), after))
        if third and valid is not None and word not in valid:
            third = False
        hits.append((word, not third))

    if _has_vietnamese(text):
        for match in re.finditer(r"(?<![\w])(a|e)(?![\w])", low):
            word = match.group(1)
            after = low[match.end():]
            following = re.match(r"\s+([A-Za-z']+)", after)
            if (word == "a" and following
                    and following.group(1) not in ("a", "e")):
                # "a study" - the English article, not a kinship term.
                continue
            hits.append((word, True))

    return hits


def _canonical(word: str) -> str:
    return _KINSHIP_CANONICAL.get(word, word)


def kinship_mix(text: str) -> str:
    """Two different kinship terms in one line.

    "e có sướng đấy chứ a" calls the same person two different things in
    the same breath. There is no reading of that which is right, and the
    room's log had several of them - so a line like this is not a line
    anybody can say.
    """
    if not text:
        return ""
    valid, _canonical_map = _room_terms()
    terms = []
    for word, is_address in _kinship_hits(text, valid):
        if not is_address:
            continue
        canonical = _canonical(word)
        if canonical not in terms:
            terms.append(canonical)
    if len(terms) < 2:
        return ""
    return " and ".join(f"'{term.capitalize()}'" for term in terms)


def kinship_problem(text: str, expected: str = "") -> str:
    """A kinship term that does not belong in this reply.

    The room has one term for each person - Damian is "anh", Jade is "em".
    The bot calling somebody by the wrong one is the kind of mistake a
    person does not make about somebody they know, so it is worth a second
    try at the answer.

    Three things are wrong:

      - a term that is not the one this person goes by, used to speak to
        them ("anh ơi", in a reply to Jade);
      - two different terms in one line ("e có sướng đấy chứ a");
      - a term nobody in the room goes by, like "chị".

    A term in the third person ("anh ấy đang bận") is somebody being
    talked about, and is left alone.
    """
    if not text:
        return ""

    mixed = kinship_mix(text)
    if mixed:
        return mixed

    if not expected:
        return ""

    valid, _canonical_map = _room_terms()
    expected_canonical = _canonical(expected)
    for word, is_address in _kinship_hits(text, valid):
        if not is_address:
            continue
        canonical = _canonical(word)
        if canonical == expected_canonical:
            continue
        return f"'{canonical.capitalize()}'"
    return ""


def kinship_wrong_person(text: str, people_terms) -> str:
    """A line that calls somebody by a term that is not theirs.

    `people_terms` is a list of (name, term) pairs: the people in the
    room and the term each of them goes by. A line that names somebody
    and then calls them by another term is wrong - "jade m8 anh cười gì
    vậy" names Jade and calls her "anh", and Jade is "em".

    This is for the lines the bot says on its own, where there is no
    addressee to check against: the name in the line is the only clue
    about who is being spoken to.
    """
    if not text:
        return ""
    valid, _canonical_map = _room_terms()
    low = text.lower().replace("_", " ")
    used = []
    for word, is_address in _kinship_hits(text, valid):
        if is_address:
            canonical = _canonical(word)
            if canonical not in used:
                used.append(canonical)
    if not used:
        return ""
    for name, term in people_terms or []:
        if not name:
            continue
        # The name in the room is "jade_m8" and what somebody writes is
        # "jade m8", so the underscores are spaces on both sides.
        if name.lower().replace("_", " ") not in low:
            continue
        canonical = _canonical(term)
        if canonical in used:
            continue
        return f"it calls {name} the wrong thing - they are '{term}'"
    return ""


def register_problem(text: str, expected_term: str = "") -> str:
    """Name the wrong register in this reply, if there is one.

    Returns a short description of what is wrong ("'Bạn'", "'Tôi'") for
    the repair pass to use, or an empty string when the reply is fine.
    An empty string is the common case, and the check is deliberately
    narrow: it only fires on Vietnamese replies that are not letters.

    The kinship terms are the exception: they are checked in every
    language, because "anh" and "em" are not English words, and a reply
    that uses one in English is using the wrong one.
    """
    if not text:
        return ""
    kinship = kinship_problem(text, expected_term)
    if kinship:
        return kinship
    if not _has_vietnamese(text):
        return ""
    if _is_document(text):
        return ""
    low = text.lower()
    found = []
    for word in _FORMAL_SELF_VI:
        if re.search(rf"(?<![\w]){re.escape(word)}(?![\w])", low):
            found.append(f"'{word.capitalize()}'")
            break
    for word in _FORMAL_ADDRESS_VI:
        if re.search(rf"(?<![\w]){re.escape(word)}(?![\w])", low):
            found.append(f"'{word.capitalize()}'")
            break
    if found:
        return " and ".join(found)
    return ""


# The room's own people are not talked about that way.
#
# The bot is this house's daughter. Not anybody's crush, not anybody's
# girlfriend, not a partner - and a daughter does not decide what her
# mother is and then treat that as all she is. "is that the girlfriend
# act" and "silence is her whole brand" were both said live, on the same
# afternoon, after the prompt had already banned them twice. That is
# why they are here: a rule in a prompt is a request, and this is the
# same rule as a check.
#
# Measured over the room's own 114 lines. Every pattern here fires on the
# one line it was written for and on nothing else. The words that fire on
# ordinary chat were left out - "partner" (in "trade partners"), "crush"
# (in "strike, crush and win") and "typical" (in a remark about a company)
# are all in the record and all in use.
_PARTNER = (
    r"\bgirlfriend\b", r"\bboyfriend\b",
    # Vietnamese, both ways the room writes them - with the accents and
    # without, because the room writes it both ways.
    r"chết chung", r"chet chung", r"đồng lõa", r"dong loai",
    r"\banh ôm\b", r"\banh om\b", r"\bôm em\b", r"\bom em\b",
    r"mình với em", r"minh voi em", r"người yêu", r"nguoi yeu",
    r"\bvợ chồng\b", r"\bvo chong\b",
)

# The dig. Not an insult - a put-down: a line that decides what somebody
# in the room is and then treats that as all there is to them. The shape
# is a noun phrase with a possessive in front of it, the person reduced
# to a type: "silence is her whole brand", "that's the girlfriend act".
#
# "whole brand" and "the X act" are constructions, not words, which is
# why they are safe on a room that talks about brands and about acts of
# God in the same afternoon. Measured on the same 114 lines: one each,
# nothing else.
_DIGS = (
    r"\b(her|his|their) whole (brand|vibe|personality|aesthetic)\b",
    r"\bthat\s*'?\s*(is\s+)?the\s+\w+\s+act\b",
)


def partner_problem(text: str) -> str:
    """The partner register, if this line is in it.

    Returns the phrase that puts it there, for the repair pass to use, or
    an empty string when the line is fine. The bot is their daughter, and
    a daughter does not say she will die alongside her mother.
    """
    if not text:
        return ""
    low = text.lower()
    for pattern in _PARTNER:
        found = re.search(pattern, low)
        if found:
            return found.group(0)
    return ""


def dig_problem(text: str) -> str:
    """A line that reduces somebody in the room to a type.

    Returns the phrase that does it, or an empty string. This is the
    thing the daughter-register rule in the prompt could not hold: the
    model was asked not to tease and it teased anyway, so the shapes it
    used are here instead.
    """
    if not text:
        return ""
    low = text.lower()
    for pattern in _DIGS:
        found = re.search(pattern, low)
        if found:
            return found.group(0)
    return ""


def handle_problem(text: str, people_terms) -> str:
    """A line that calls somebody by their Discord handle.

    Jade is "jade_m8" on Discord and "em" to the bot. A line that says
    "jade_m8" is the bot using its mother's username, which is the kind
    of thing a person does about a stranger - and it happened twice in
    one afternoon, one of them a dig at her as well.

    Only the handles are caught, not the names. A handle is what Discord
    made somebody - "jade_m8" has an underscore and a digit in it - and a
    name is what they are called, which is left alone: "maybe just clean
    the lint out jade" is in the record and the room likes it.
    """
    if not text:
        return ""
    from people import plain_name

    low = plain_name(text).lower().replace("_", " ")
    for name, term in people_terms or []:
        handle = str(name or "").lower()
        if "_" not in handle and not any(ch.isdigit() for ch in handle):
            continue
        spaced = handle.replace("_", " ")
        if spaced and spaced in low:
            return f"it calls {name} by their handle - they are '{term}'"
    return ""


def sanitize_reply(text: str) -> str:
    """Strip the scaffolding out of a reply.

    Returns the cleaned text. A reply that was *entirely* scaffolding comes
    back empty, because there was no answer in it to begin with - and the
    bot would rather say nothing than post the rules back at somebody. The
    caller decides what an empty reply means; the Discord layer does not
    send one.
    """
    if not text:
        return text

    cleaned = text

    cleaned = _strip_ai_disclaimers(cleaned)
    cleaned = _strip_line_echoes(cleaned)
    cleaned = _strip_frames(cleaned)
    cleaned = _strip_sycophancy(cleaned)
    cleaned = _strip_acknowledgement_opener(cleaned)
    cleaned = _strip_leading_status(cleaned)
    cleaned = _strip_closers(cleaned)

    # Tidy up the seams: blank lines left behind by a removed block, and
    # trailing spaces.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n")).strip()

    # A leftover piece of punctuation on its own is not a reply either.
    if not cleaned.strip(" .,!?:;-_*`~"):
        return ""
    return cleaned
