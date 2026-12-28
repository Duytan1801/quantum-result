"""Group a room's messages into topics, so context follows the conversation.

A chronological wall of messages mixes several conversations together: a
question about the market, a joke about Bánh đúc, and Jade's exam sit in
one flat list. The model is asked to answer or to start something, and it
has to work out which of those things the current moment belongs to on
its own. Grouping related lines into topics gives it that structure for
free: related things sit together, each topic carries its own time span,
and the line or answer can focus on the topic that is actually live.

This is deliberately cheap and deterministic - word overlap with IDF
weighting over a short window, no embedding call, no network. The window
is tens of messages, not a corpus, and the point is to put the right lines
next to each other rather than to build a taxonomy.
"""

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

# Stopwords in both languages, plus the room's own short particles. Keeping
# them would glue unrelated topics together ("em"/"anh"/"the"/"cái").
_STOP = frozenset("""
a an and are as at be been being but by can could did do does doing for
from had has have having he her here hers him his how i if in is it its
just me my no not of on or our so that the their them then there these
they this those to was we were what when where which who whom why will
with would you your yours yeah ok okay lol lmao
ả à á ạ ă ắ ằ ẳ ẵ ặ â ấ ầ ẩ ẫ ậ bà bả ba bạ bé bọn cả có được dạ để
đã đầu đối đây đi đấy điều em đến đó đôi đủ đoạn được giả giờ giữ pháp
gì hà hả hai halt hấu hết kia làm là lại lắm lẽ lé liệt lo LSTM mã mà
mà mấy mình mùa nảy nào náu né nhé nhiệm nível không ko khuya là lạ lắm
lên lúc mà mấy mới nay né ngoài nhé nivô nọ nút nữa ôi ơi ở phải phía
quả ra rồi rốt寿司 sai sao sắp sếu chúng được rằng rồi sáng sau.sex
số sợ sư tạm tasty tests chữ thực tự tại tầm tối trả trời trực đã
tới từ tự tội tuần tựa ủa ừ ukm vâng vẫn vậy vảy về vốn vừa vội muốn
vợ xong xuôi xa xưa ye yes ê ư ô ơ ắ ằ ẳ ẵ ặ ấ ầ ẩ ẫ ậ ố ồ ổ ỗ ộ ớ
ờ ở ỡ ợ ụ ủ ứ ừ ử ữ ự ỳ ỵ ỷ ỹ g a e k m r t v j w n b c d l s h p q
x y f z o i u 0 1 2 3 4 5 6 7 8 9
""".split())

# A dated or deadline event that is this old is over, not live.
_ENDED_AGE = 36 * 3600
_EVENT = re.compile(
    r"\b(?:exam|test|tomorrow|tonight|today|deadline|interview|flight|"
    r"surgery|appointment|match|game|concert|trip|party|meeting|"
    r"next week|this week|weekend|assignment|submission|result)\b",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lowercase and strip accents, so 'mệt' and 'met' match."""
    text = (text or "").lower()
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


# Status lines and model footers are bot machinery, not what the room was
# talking about. Left in, every "🔍 Searching the web..." spawns its own
# topic and every answer is tagged with its model name.
_NOISE = re.compile(
    r"🔍\s*Searching the web\.\.\.|-#\s*nvidia/.*$|-#\s*qwen/.*$|"
    r"https?://\S+|<@!?\d+>|<#\d+>",
    re.IGNORECASE,
)


def tokenize(text: str) -> set[str]:
    """Content words of a message, accent-insensitive."""
    clean = _NOISE.sub(" ", text or "")
    words = re.findall(r"[a-z0-9']+", normalize(clean))
    return {w.strip("'") for w in words
            if len(w) >= 2 and w not in _STOP and not w.isdigit()}


def is_noise(text: str) -> bool:
    """A status line or bare mention carries no topic of its own."""
    clean = _NOISE.sub(" ", text or "").strip()
    return not clean or not tokenize(clean)


def _idf(docs: list[set[str]]) -> dict[str, float]:
    n = max(1, len(docs))
    counts = Counter(w for d in docs for w in d)
    return {w: math.log(1 + n / (1 + c)) for w, c in counts.items()}


def similarity(a: set[str], b: set[str], idf: dict[str, float],
               min_shared: int = 1) -> float:
    """IDF-weighted overlap, normalised so short lines do not dominate.

    `min_shared` stops one common word ("hows", "what") from merging two
    different conversations into one topic.
    """
    if not a or not b:
        return 0.0
    shared = a & b
    if len(shared) < min_shared:
        return 0.0
    weight = sum(idf.get(w, 1.0) for w in shared)
    norm = math.sqrt(sum(idf.get(w, 1.0) ** 2 for w in a)
                     * sum(idf.get(w, 1.0) ** 2 for w in b))
    return weight / norm if norm else 0.0


@dataclass
class Topic:
    """One thread of conversation, with its own time span."""

    messages: list = field(default_factory=list)   # (who, text, when)
    words: set = field(default_factory=set)
    id: int = 0

    @property
    def first_at(self) -> float:
        return min((p[2] for p in self.messages if len(p) > 2 and p[2]),
                   default=0.0)

    @property
    def last_at(self) -> float:
        return max((p[2] for p in self.messages if len(p) > 2 and p[2]),
                   default=0.0)

    @property
    def keywords(self) -> list[str]:
        # People's words name the topic; the bot's own answer tends to
        # name the answer's vocabulary instead ("congratulations, dry").
        human = [p for p in self.messages if p[0] != "the bot"]
        counts = Counter(w for p in (human or self.messages)
                         for w in tokenize(p[1]))
        return [w for w, _ in counts.most_common(4)]

    @property
    def label(self) -> str:
        return ", ".join(self.keywords[:3]) or "general"

    def ended(self, now: float) -> bool:
        """A dated event whose last mention was more than a day ago."""
        body = " ".join(p[1] for p in self.messages)
        if not _EVENT.search(body):
            return False
        return bool(self.last_at) and (now - self.last_at) >= _ENDED_AGE


def cluster(items, *, threshold: float = 0.11,
            max_gap: float = 6 * 3600) -> list[Topic]:
    """Group timed (who, text, when) items into related topics in order.

    A line joins the best existing topic if it is close enough and that
    topic has been active within `max_gap`; otherwise it starts a new one.
    Topics are also merged if a later one turns out to be about the same
    thing, which is what lets two separate mentions of one story "go onto"
    each other instead of sitting in two fragments.
    """
    rows = []
    for item in (items or []):
        if isinstance(item, dict):
            who = str(item.get("name") or item.get("role") or "someone")
            text = str(item.get("content") or "")
            when = float(item.get("created_at") or 0.0)
        elif len(item) >= 3:
            who, text, when = str(item[0]), str(item[1]), float(item[2] or 0.0)
        else:
            who, text, when = str(item[0]), str(item[1]), 0.0
        if not text.strip():
            continue
        rows.append((who, text, when))

    if not rows:
        return []

    docs = [tokenize(r[1]) for r in rows]
    idf = _idf(docs)
    topics: list[Topic] = []

    last_topic = None
    last_when = 0.0
    for (who, text, when), words in zip(rows, docs):
        best, best_sim = None, 0.0
        for topic in topics:
            if topic.last_at and when and when - topic.last_at > max_gap:
                continue
            # Compare against the topic's recent words, not its whole
            # history: a topic can legitimately shift as the room talks.
            recent_words = set()
            for p in topic.messages[-6:]:
                recent_words |= tokenize(p[1])
            sim = similarity(words, recent_words, idf, min_shared=2)
            if sim > best_sim:
                best, best_sim = topic, sim

        # An answer landing seconds after a message belongs to that
        # message's topic even when the words do not overlap ("what is
        # chinese current population" -> "about 1.4 billion..."). The
        # same goes for a short follow-up in the same burst.
        adjacent = (last_topic is not None and when and last_when
                    and 0 <= when - last_when <= 300)
        if adjacent and who == "the bot" and best is None:
            # A reply with no lexical overlap joins what the room just
            # said, but only if the previous line was addressed to the
            # bot or was a short question - not when two unrelated
            # questions happen to arrive back to back.
            prev = last_topic.messages[-1][1] if last_topic.messages else ""
            if "<@" in prev or len(tokenize(prev)) <= 3:
                best, best_sim = last_topic, threshold
        elif (adjacent and best is None and len(words) <= 1
              and len(text.strip().split()) <= 2 and "?" not in text):
            # A one-word continuation ("Thêm", "Ok") in the same burst
            # continues the last topic. A two-word question ("hows the
            # weather") starts its own.
            best, best_sim = last_topic, threshold

        if best is not None and best_sim >= threshold:
            best.messages.append((who, text, when))
            best.words |= words
            last_topic = best
        else:
            t = Topic(messages=[(who, text, when)], words=set(words))
            t.id = len(topics) + 1
            topics.append(t)
            last_topic = t
        last_when = when

    # Merge topics that turned out to be about the same thing even though
    # they were separated in time. Two passes is enough for short windows.
    for _ in range(2):
        merged = False
        for i in range(len(topics)):
            for j in range(i + 1, len(topics)):
                a, b = topics[i], topics[j]
                if (a.last_at and b.first_at and b.first_at - a.last_at > max_gap):
                    continue
                sim = max(
                    similarity(tokenize(p[1]), tokenize(q[1]), idf,
                               min_shared=2)
                    for p in a.messages[-4:] for q in b.messages[:4]
                )
                if sim >= threshold + 0.08:
                    a.messages.extend(b.messages)
                    a.words |= b.words
                    a.messages.sort(key=lambda p: p[2] or 0.0)
                    del topics[j]
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break
    for n, t in enumerate(topics, 1):
        t.id = n
    return topics


def focus(text: str, topics: list[Topic]) -> Topic | None:
    """Which topic does a message belong to, or None if it starts a new one."""
    if not topics or not text.strip():
        return None
    words = tokenize(text)
    docs = [t.words for t in topics]
    idf = _idf(docs)
    best, best_sim = None, 0.0
    for topic in topics:
        recent = set()
        for p in topic.messages[-6:]:
            recent |= tokenize(p[1])
        sim = similarity(words, recent, idf, min_shared=2)
        if sim > best_sim:
            best, best_sim = topic, sim
    return best if best_sim >= 0.12 else None
