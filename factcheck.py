"""Catch load-bearing factual errors without flooding the room.

Calibrated on 40.3 days of #model (2,355 human messages), using the claim
ledger design from Jarvis (Oh et al., arXiv 2610.07506) and the timing /
cost findings in Kendrick (2015), DiscussLLM (2508.18167), When2Speak
(2605.05626) and the TMLR 2026 proactive-interruption survey.

Why a ledger and not a hard message budget
------------------------------------------
A global "one correction per conversation" cap protects politeness by
throwing away the 5th real error in a long discussion - which is exactly
the failure that makes a whole conversation useless. Instead, every
*distinct* claim gets its own ledger entry. Repeated mentions of one claim
never produce more than one correction (persistence + cooldown + dedup),
while genuinely new errors are each allowed to be caught. Flooding is
bounded by the claim, not by an arbitrary clock.

What the room's own data says
-----------------------------
* Regex claim detection had ~7-10% precision: 141 "claim-like" lines out
  of 2,355 human messages, of which ~10-15 were genuine falsifiable world
  facts (~0.3/day) and only 1 was a clear error ("vietnam là đất nước to
  nhất châu á"). Questions, commands, opinions and jokes dominated.
  So a cheap regex cannot be the monitor; a model verdict is.
* 90% of the claim-like lines were addressed directly to Lain, so the
  ordinary answer path handles them; the ledger is for human-to-human
  assertions nobody asked us about.
* Human gaps: median 22 s, 48% < 20 s, 59% < 30 s, 72% < 60 s. A 20 s
  open-floor threshold plus a 2-turn / 45 s self-repair window gives the
  room a real chance to correct itself before Lain speaks, without letting
  a false premise sit for the 330 s learned conversation-end gap.
"""

import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import topics

# ---------------------------------------------------------------------------
# Prefilter: is a human turn worth sending to the model-based monitor?
# ---------------------------------------------------------------------------
# Deliberately wide but cheap: drops the 45% of short/backchannel/URL-only
# lines that can never be a falsifiable assertion. Precision is decided by
# the model, not by these patterns.
_URL_OR_MENTION = re.compile(r"https?://|<@!?\d+>|\[attached:")
_BACKCHANNEL = re.compile(
    r"^(?:ok|okay|yes|yeah|yep|yup|no|nope|hmm|huh|lol|haha|hahaha|hshs|"
    r"=+\)|😂|👍|ye|ừ|vâng|không|thêm|đúng|sai|wow|oh|ah|bro|duma)\W*$",
    re.IGNORECASE)
_NUM = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|million|billion|trillion|km|km²|kg|usd|vnd|\$|°c|years?|months?|days?|people)\b|\$\d+|\b\d{4}\b", re.IGNORECASE)
_SUPER = re.compile(
    r"\b(?:biggest|largest|smallest|highest|lowest|most|top|first|only|"
    r"fastest|oldest|richest|to nhất|lớn nhất|nhỏ nhất|cao nhất|thấp nhất|"
    r"nhiều nhất|đầu tiên|số 1|số một)\b", re.IGNORECASE)
_ASSERT = re.compile(
    r"\b(?:is|are|was|were|has|have|equals?|causes?|means?|stands for|"
    r"founded|born in|là|được|tăng|giảm|chiếm|có)\b", re.IGNORECASE)
_ADDRESSED = re.compile(r"\blain\b|<@!?\d+>", re.IGNORECASE)


def monitor_needed(text: str, *, addressed_to_bot: bool = False) -> bool:
    """Cheap gate before spending a model call on claim monitoring."""
    t = (text or "").strip()
    if len(t) < 20 or _URL_OR_MENTION.search(t) or _BACKCHANNEL.match(t):
        return False
    if addressed_to_bot or _ADDRESSED.search(t):
        return False  # the direct-answer path handles it
    return bool(_NUM.search(t) or _SUPER.search(t) or _ASSERT.search(t))


# ---------------------------------------------------------------------------
# Model-based monitor (Jarvis's 6-way taxonomy, in one short verdict)
# ---------------------------------------------------------------------------
MONITOR_PROMPT = """You monitor a group chat for load-bearing factual errors.
Look ONLY at the latest human line (marked >>) and the human lines before it.

Classify the latest line as one of:
- incorrect_fact: it asserts a specific, checkable fact about the world that is wrong or very likely wrong.
- missing_fact: the speakers need a specific checkable fact that nobody has supplied.
- misattribution: it credits a source or study with a claim that source does not make.
- on_track: accurate, or an ordinary correct statement.
- off_topic: feelings, personal talk, jokes, opinions, logistics, commands, or a question to the assistant.
- unanswerable: a real factual gap that no reliable source could settle quickly.

Correcting wrong facts matters, but a false correction is worse than silence.
Choose incorrect_fact ONLY when the line is asserted as fact (not a question,
quote, joke, exaggeration, or opinion) AND a reliable source can settle it
AND being wrong would change what the discussion concludes.

Answer on ONE line in exactly this form:
<STATUS> | <short canonical claim, 2-6 words> | <the correct value if known, else ->
Example: incorrect_fact | largest country in Asia | Russia, about 17 million km2
Example: off_topic | - | -
"""

ACTIONABLE = {"incorrect_fact", "missing_fact", "misattribution"}


@dataclass
class Verdict:
    status: str = "off_topic"
    claim: str = ""
    truth: str = ""
    evidence: str = ""

    @property
    def actionable(self) -> bool:
        return self.status in ACTIONABLE and bool(self.claim)


def parse_verdict(text: str) -> Verdict:
    """Parse a monitor verdict; anything malformed is a safe off_topic."""
    if not text:
        return Verdict()
    line = next((x.strip() for x in text.splitlines() if x.strip()), "")
    parts = [p.strip() for p in line.split("|")]
    if len(parts) < 2:
        return Verdict()
    status = parts[0].lower().strip().rstrip(".")
    if status not in ACTIONABLE | {"on_track", "off_topic", "unanswerable"}:
        return Verdict()
    claim = parts[1][:120]
    truth = parts[2].strip() if len(parts) > 2 else ""
    if truth.lower() == "-":
        truth = ""
    return Verdict(status=status, claim=claim, truth=truth[:240],
                   evidence=line[:260])


async def monitor_turn(lines, *, complete_fn=None) -> Verdict:
    """Ask a small model for one verdict on the last human line."""
    recent = list(lines or [])[-8:]
    if not recent or recent[-1][0] == "the bot":
        return Verdict()
    transcript = "\n".join(
        (">> " if i == len(recent) - 1 else "   ")
        + f"{who}: {(text or '').strip()[:260]}"
        for i, (who, text, _when) in enumerate(recent))
    if complete_fn is None:
        import config
        from modelcall import complete

        async def complete_fn(messages):
            return await complete(
                config.nvidia_client, config.NVIDIA_MODEL, messages,
                thinking=False, max_tokens=96, temperature=0.1,
                timeout=25.0)
    try:
        raw = await complete_fn([
            {"role": "system", "content": MONITOR_PROMPT},
            {"role": "user", "content": transcript},
        ])
    except Exception:
        return Verdict()
    return parse_verdict(raw or "")


# ---------------------------------------------------------------------------
# Claim ledger
# ---------------------------------------------------------------------------
# Distances calibrated on this room: 20 s open-floor threshold (48th
# percentile of 2,179 human gaps), 2 turns / 45 s self-repair window,
# 6-turn per-claim cooldown, 10-turn ledger memory (Jarvis's τ=2, ρ=6, W=10).
OPEN_FLOOR_SECONDS = 20.0
SELF_REPAIR_TURNS = 2
SELF_REPAIR_SECONDS = 45.0
PERSISTENCE_NORMAL = 2
PERSISTENCE_HIGH_IMPACT = 1
COOLDOWN_TURNS = 6
LEDGER_WINDOW_TURNS = 10
STALE_AFTER_TURNS = 6
CLAIM_SIMILARITY = 0.60


def claim_key(claim: str) -> str:
    """Canonical form so 'Vietnam biggest country' and 'VN to nhat chau A'
    cannot both open entries for the same point."""
    words = topics.tokenize(claim or "")
    return " ".join(words[:8])


def same_claim(a: str, b: str) -> bool:
    """Lexical overlap stands in for sentence embeddings (NVIDIA's
    embedding endpoint is dead); numbers must match exactly."""
    ta, tb = set(topics.tokenize(a)), set(topics.tokenize(b))
    if not ta or not tb:
        return False
    na = set(re.findall(r"\d+(?:\.\d+)?", a or ""))
    nb = set(re.findall(r"\d+(?:\.\d+)?", b or ""))
    if na and nb and na != nb:
        return False
    overlap = len(ta & tb) / max(1, min(len(ta), len(tb)))
    return overlap >= CLAIM_SIMILARITY


@dataclass
class Claim:
    text: str
    truth: str = ""
    status: str = "incorrect_fact"
    count: int = 1
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    cooldown_until_turn: int = 0
    state: str = "open"       # open | closed | spoken | unverified
    source_url: str = ""
    source_title: str = ""

    @property
    def high_impact(self) -> bool:
        return bool(re.search(r"\b(?:biggest|largest|most|highest|top|first|"
                              r"to nhất|lớn nhất|cao nhất|số 1|số một)\b",
                              self.text, re.IGNORECASE)) or bool(
            re.search(r"\d", self.truth))


class Ledger:
    """One entry per distinct claim, with self-repair and cooldown."""

    def __init__(self):
        self.claims: list[Claim] = []
        self.turn = 0
        self.pending: Claim | None = None
        self.stats: dict = {
            "claims_opened": 0, "self_repairs": 0, "duplicates_merged": 0,
            "unverified": 0, "corrections": 0, "stale_dropped": 0,
        }

    def _find(self, claim: str) -> Claim | None:
        for c in reversed(self.claims):
            if same_claim(c.text, claim):
                return c
        return None

    def observe(self, verdict: Verdict, *, now: float | None = None,
                recent_human=()) -> Claim | None:
        """Feed one monitor verdict; return a claim to verify, if any."""
        self.turn += 1
        now = now if now is not None else time.time()
        if not verdict.actionable:
            return None

        # Deterministic self-repair guard (Jarvis): a claim is resolved only
        # if the correct value was actually stated in the last few human
        # turns - not merely if the topic came up again.
        if self._self_repaired(verdict, recent_human):
            existing = self._find(verdict.claim)
            if existing and existing.state == "open":
                existing.state = "closed"
            self.stats["self_repairs"] += 1
            return None

        existing = self._find(verdict.claim)
        if existing:
            self.stats["duplicates_merged"] += 1
            if existing.state == "spoken":
                if self.turn < existing.cooldown_until_turn:
                    return None
                existing.state = "open"
                existing.count = 1
            elif existing.state in ("closed", "unverified"):
                if self.turn < existing.cooldown_until_turn:
                    return None
                existing.state = "open"
                existing.count = 1
            else:
                existing.count += 1
            existing.last_seen = now
            existing.truth = existing.truth or verdict.truth
            candidate = existing
        else:
            candidate = Claim(text=verdict.claim, truth=verdict.truth,
                              status=verdict.status, first_seen=now,
                              last_seen=now)
            self.claims.append(candidate)
            self.stats["claims_opened"] += 1

        # Drop stale open claims after the ledger window.
        self.claims = [c for c in self.claims
                       if not (c.state == "open" and
                               self.turn - c.first_seen > LEDGER_WINDOW_TURNS)]

        threshold = (PERSISTENCE_HIGH_IMPACT if candidate.high_impact
                     else PERSISTENCE_NORMAL)
        if (candidate.state == "open"
                and candidate.count >= threshold
                and self.turn >= candidate.cooldown_until_turn
                and verdict.truth):
            return candidate
        return None

    @staticmethod
    def _self_repaired(verdict: Verdict, recent_human) -> bool:
        truth = (verdict.truth or "").strip()
        if not truth or not recent_human:
            return False
        tokens = set(topics.tokenize(truth))
        numbers = set(re.findall(r"\d+(?:\.\d+)?", truth))
        for _who, text, _when in list(recent_human)[-SELF_REPAIR_TURNS:]:
            if "?" in text or not text.strip():
                continue
            if numbers and numbers.issubset(set(re.findall(r"\d+(?:\.\d+)?", text))):
                return True
            words = set(topics.tokenize(text))
            if tokens and len(tokens & words) / len(tokens) >= 0.6:
                return True
        return False

    def unverified(self, claim: Claim) -> None:
        claim.state = "unverified"
        claim.cooldown_until_turn = self.turn + COOLDOWN_TURNS
        if self.pending is claim:
            self.pending = None
        self.stats["unverified"] += 1

    def queue(self, claim: Claim, *, now: float | None = None) -> None:
        """One pending slot: a newer claim replaces a stale queued one."""
        now = now if now is not None else time.time()
        if (self.pending is not None
                and now - self.pending.last_seen > STALE_AFTER_TURNS * 20):
            self.stats["stale_dropped"] += 1
        self.pending = claim

    def release(self, *, now: float, last_human: float, typing: int = 0,
                chat_rate: float = 0.0, active_rate: float = 0.6,
                recent_human=()) -> Claim | None:
        """Release the pending correction only at an open floor.

        Re-checks self-repair immediately before speaking: if somebody in
        the room supplied the correct value while we were verifying, drop
        the pending correction without a word.
        """
        claim = self.pending
        if claim is None or claim.state != "open" or not claim.source_url:
            return None
        if typing:
            return None
        if (now - last_human) < OPEN_FLOOR_SECONDS:
            return None
        if chat_rate >= active_rate:
            return None
        if self._self_repaired(Verdict(truth=claim.truth), recent_human):
            claim.state = "closed"
            self.pending = None
            self.stats["self_repairs"] += 1
            return None
        claim.state = "spoken"
        claim.cooldown_until_turn = self.turn + COOLDOWN_TURNS
        self.pending = None
        self.stats["corrections"] += 1
        return claim


# ---------------------------------------------------------------------------
# Grounded verification and soft delivery
# ---------------------------------------------------------------------------
def source_domain(url: str) -> str:
    return (urlparse(url).hostname or "").lower().removeprefix("www.")


VERIFIER_PROMPT = """You verify one factual correction against an evidence dossier.
Decide ONLY whether the dossier's passages clearly SUPPORT the proposed correction AND clearly CONTRADICT the original claim.
A dossier that merely mentions the same topic does NOT count. Numbers must match exactly. If sources conflict, or there is any doubt, say NO.
Answer on one line: YES | <source number> | <one short sentence from the passage that proves it>
or: NO | - | <why>
"""


def source_for_tag(bundle: str, tag: str) -> str:
    """Resolve '[1]' to the bundle's numbered source URL (Jarvis's ID rule)."""
    m = re.search(r"^\[" + re.escape(str(tag).strip("[]")) + r"\] .+ - (https?://\S+)$",
                  bundle or "", flags=re.M)
    return m.group(1) if m else ""


async def verify(claim: Claim, *, bundle_fn=None, complete_fn=None) -> bool:
    """One bounded lookup + one grounded verdict. No clear citation -> silent.

    Measured on 5 representative monitor verdicts from #model history: 5/5
    correct - YES on the one real error (Vietnam 'biggest in Asia'), NO on
    the monitor's own wrong value (99 million), NO on a mislabelled on-track
    claim (6^x), NO on an unsupported HBO claim, NO on conflicting sources.
    """
    query = f"{claim.text} {claim.truth}".strip()
    if bundle_fn is None:
        from tools import research_bundle

        async def bundle_fn(q):
            return await research_bundle(q, count=5, pages=2)
    try:
        bundle = await bundle_fn(query)
    except Exception:
        return False
    if not bundle or bundle.startswith("Error:"):
        return False
    if complete_fn is None:
        import config
        from modelcall import complete

        async def complete_fn(messages):
            return await complete(
                config.nvidia_client, config.NVIDIA_MODEL, messages,
                thinking=False, max_tokens=70, temperature=0.0, timeout=30)
    ask = (VERIFIER_PROMPT
           + f"\nOriginal claim: {claim.text}\n"
           + f"Proposed correction: {claim.truth}\n\n"
           + f"Evidence dossier:\n{bundle[:6000]}")
    try:
        raw = await complete_fn([{"role": "user", "content": ask}])
    except Exception:
        return False
    parts = [p.strip() for p in (raw or "").split("|")]
    if len(parts) < 2 or parts[0].upper() != "YES":
        return False
    url = source_for_tag(bundle, parts[1])
    if not url:
        return False
    claim.source_url = url
    claim.source_title = source_domain(url)
    return True


_BLAME = re.compile(
    r"\b(?:actually|you.?re wrong|that.?s wrong|no, not even|incorrect|"
    r"mistaken|nope|sai rồi|đúng không|không phải đâu)\b", re.IGNORECASE)


def correction_line(claim: Claim, *, language: str = "") -> str:
    """One short, source-attributed line: fix the premise, not the person."""
    truth = (claim.truth or "").strip().rstrip(".")
    if len(truth) > 180:
        truth = truth[:177].rstrip() + "..."
    vi = language.lower().startswith("vi") or bool(
        re.search(r"[àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]",
                  claim.text))
    prefix = "small thing I checked — " if not vi else "nhỏ mình vừa check — "
    line = f"{prefix}{truth}"
    if claim.source_title:
        line += f" ({claim.source_title})" if not vi else f" (theo {claim.source_title})"
    if len(line) > 280:
        line = line[:277].rstrip() + "..."
    return line


def is_acceptable_tone(text: str) -> bool:
    """Hard guard: never lecture, blame, or call out a handle."""
    return not _BLAME.search(text) and not re.search(r"<@!?\d+>", text)
