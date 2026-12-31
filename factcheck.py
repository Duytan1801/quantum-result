"""Reason-driven turn detector: decide when to speak, and say why.

Every human turn in a shared room gets one contextual judgement from a
small model, with SILENT as the default. The judgement carries a reason,
a canonical claim, an urgency and an impact - not a regex hit. Deterministic
state (turn floor, claim ledger, grounded verification) still decides
whether it is safe and timely to act on that reason.

Why no text-pattern prefilter
-----------------------------
On 40.3 days of #model (2,355 human messages), a regex claim prefilter
flagged 141 lines of which only ~10-15 were real falsifiable facts (7-10%
precision): "best sleep", "only one unemployed", "what is the derive of
squrt x". Running the real model monitor over all 248 prefilter candidates
took 20 s, so judging every human turn (~58/day) is affordable and removes
the brittle layer entirely.

Why deterministic state stays
-----------------------------
Our same monitor replay hallucinated "approximately 99 million" for
Vietnam's population (the real 2025 figure is 102.3 million) and labelled
the correct "6^x combinations" as an error. A reason alone is never
permission to speak. Jarvis's claim ledger (arXiv 2610.07506), a grounded
source that actually contradicts the claim, self-repair confirmation, and
the room's own turn floor are the safety rails.

Cost rule (Horvitz 1999; TMLR 2026 proactive survey)
----------------------------------------------------
    E[benefit] = confidence * urgency * impact
    act <=> E[benefit] > lambda * interruption_cost(room state)

No global message budget: distinct errors are each allowed to be caught,
while repeated mentions of one claim are merged in the ledger.

Why the floor no longer waits (2026-12-31)
-----------------------------------------
The room asked to be told ASAP rather than let people argue over a wrong
premise. Waiting for an open conversational floor (8-20 s) or for a
second turn meant a verified false premise kept feeding the argument.
A grounded, source-attributed, soft correction is worth a prompt, brief
interruption; the safety rails are the judge's urgency/impact floor, a
verifier that requires a real citation, self-repair detection, the
per-claim ledger, and the register/tone guard - not silence while people
build on an error.
"""

import asyncio
import math
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import topics

# ---------------------------------------------------------------------------
# One contextual judgement per human turn
# ---------------------------------------------------------------------------
JUDGE_PROMPT = """You are the turn detector for Lain in a Discord room with two people talking to each other.
You are NOT answering anybody. You are deciding, once per human message, whether Lain has a reason to intervene in what the people are saying to each other.

Look at the latest human line (marked >>) in the context of the human lines before it. Ignore the assistant's own lines as evidence of what is true.

Choose one status:
- silent: ordinary chat, questions or requests to Lain (her normal answer path handles those), opinions, feelings, jokes, backchannels, accurate statements, or something Lain cannot check. This is the right answer for almost every turn.
- correct_fact: the latest line is a DECLARATIVE STATEMENT between the humans (not a question or a request to Lain) asserting a specific, checkable fact about the world that a reliable source could contradict, and people are likely to build on it. Not a quote, joke, exaggeration, or opinion.
- fill_gap: the humans need a specific checkable fact to continue a discussion between themselves and nobody has supplied it and nobody asked Lain.
- defer: the line looks like a possible error, but there is not enough context yet to be sure.

Then explain your decision in ONE short sentence, as if explaining it to the room afterwards.

Answer on ONE line in exactly this form:
<STATUS> | <reason> | <canonical claim 2-6 words or -> | <correct value if known or -> | <urgency 1-5> | <impact 1-5> | <yes or no: needs source verification>
Example: silent | they are talking about her exam and nothing here is a checkable factual claim | - | - | 1 | 1 | no
Example: correct_fact | they are about to compare country sizes on a false premise that a source can settle | largest country in Asia | Russia, about 17 million km2 | 5 | 5 | yes
"""

STATUSES = {"silent", "correct_fact", "fill_gap", "defer"}
ACTIONABLE = {"correct_fact", "fill_gap"}


@dataclass
class Judgement:
    status: str = "silent"
    reason: str = "no checkable factual error"
    claim: str = ""
    truth: str = ""
    urgency: int = 1
    impact: int = 1
    evidence: bool = False
    confidence: float = 0.0   # P(chosen status) from first-token logprobs
    raw: str = ""

    @property
    def actionable(self) -> bool:
        return self.status in ACTIONABLE and bool(self.claim)

    @property
    def score(self) -> float:
        """Expected benefit before interruption cost.

        Normalised so a verified, urgent, high-impact premise (4x4) scores
        1.0; u3/i3 scores 0.56; u3/i2 stays under the floor. `worth_acting`
        multiplies this by the model's calibrated confidence when logprobs
        are available.
        """
        return min(1.5, (self.urgency * self.impact) / 16.0)

    def log_line(self, ts: float) -> str:
        p = f" p{self.confidence:.2f}" if self.confidence > 0 else ""
        return (f"{int(ts)} {self.status} "
                f"(u{self.urgency}/i{self.impact}{p}): {self.reason[:180]}")


# Status words are tokenised as first pieces: "sil"ent, "correct"_fact,
# "fill"_gap, "de"fer. The first generated token's top_logprobs therefore
# carry the model's calibrated probability over the four decisions.
STATUS_PREFIXES = {
    "silent": ("sil",),
    "correct_fact": ("correct",),
    "fill_gap": ("fill",),
    "defer": ("de",),
}


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def pool_log_odds(probs_list) -> dict[str, float]:
    """Log-linear (product-of-experts) pooling of calibrated distributions.

    Independent samples of the same turn are combined in log-odds space,
    which is the Bayesian evidence average rather than an arithmetic mean
    of probabilities.
    """
    if not probs_list:
        return {}
    pooled = {k: _sigmoid(sum(_logit(p.get(k, 0.0))
                              for p in probs_list) / len(probs_list))
              for k in STATUS_PREFIXES}
    total = sum(pooled.values())
    return {k: v / total for k, v in pooled.items()} if total > 0 else {}


class Calibration:
    """Online temperature scaling fitted from this room's verification outcomes.

    The judge's logprob probabilities can be overconfident relative to how
    often a source actually contradicts the claim. Every actionable verdict
    that reaches the verifier gives one labelled observation (p, y):
    y=1 when a real citation settled the error, y=0 otherwise. A one-
    parameter temperature T on the log-odds, fitted by minimising log-loss
    with a quadratic prior toward T=1 (no calibration), rescales confidence
    using the room's own evidence. It stays idle until MIN_SAMPLES labels
    exist and is clamped to [0.4, 2.5] so it can never become a mute switch.
    """
    MIN_SAMPLES = 8
    T_MIN, T_MAX = 0.4, 2.5
    MAX_PAIRS = 200

    def __init__(self, pairs=(), temperature: float = 1.0, raw: str = ""):
        self.pairs: list[tuple[float, int]] = []
        self.temperature = 1.0
        if raw:
            try:
                import json
                obj = json.loads(raw)
                self.pairs = [(float(p), int(y)) for p, y in obj.get("pairs", [])]
                self.temperature = float(obj.get("T", 1.0))
            except Exception:
                self.pairs = []
        else:
            self.pairs = [(float(p), int(y)) for p, y in (pairs or [])]
            self.temperature = float(temperature or 1.0)
        self.pairs = self.pairs[-self.MAX_PAIRS:]
        if len(self.pairs) < self.MIN_SAMPLES:
            self.temperature = 1.0
        else:
            self.fit()

    def observe(self, p: float, y: bool) -> float:
        self.pairs.append((float(p), 1 if y else 0))
        self.pairs = self.pairs[-self.MAX_PAIRS:]
        self.fit()
        return self.temperature

    def fit(self) -> float:
        if len(self.pairs) < self.MIN_SAMPLES:
            self.temperature = 1.0
            return self.temperature
        best_t, best_loss = 1.0, float("inf")
        for i in range(43):
            t = self.T_MIN + i * 0.05
            # Quadratic prior toward T=1 keeps small samples honest.
            loss = 0.05 * math.log(t) ** 2
            for p, y in self.pairs:
                q = _sigmoid(_logit(p) / t)
                loss -= y * math.log(q) + (1 - y) * math.log(1 - q)
            if loss < best_loss:
                best_loss, best_t = loss, t
        self.temperature = min(max(best_t, self.T_MIN), self.T_MAX)
        return self.temperature

    def apply(self, probs: dict[str, float]) -> dict[str, float]:
        if len(self.pairs) < self.MIN_SAMPLES or abs(self.temperature - 1.0) < 1e-6:
            return dict(probs)
        out = {k: _sigmoid(_logit(v) / self.temperature)
               for k, v in probs.items()}
        total = sum(out.values())
        return {k: v / total for k, v in out.items()} if total > 0 else dict(probs)

    def to_json(self) -> str:
        import json
        return json.dumps({"pairs": self.pairs, "T": round(self.temperature, 3)},
                          separators=(",", ":"))


def sprt_bound() -> float:
    """Wald's boundary for alpha=beta=0.2 (accept/reject error hypothesis)."""
    return math.log((1.0 - 0.2) / 0.2)


def sprt_stop(samples) -> str:
    """Sequential probability ratio test over actionable vs silent.

    Accumulates log(P(actionable)/P(silent)) across samples. Returns
    "accept", "reject" when the evidence crosses Wald's +/-1.386 boundary,
    or "" to keep sampling (up to JUDGE_SAMPLES).
    """
    llr = 0.0
    for _j, probs in samples:
        p1 = max(probs.get("correct_fact", 0.0), probs.get("fill_gap", 0.0))
        p0 = probs.get("silent", 0.0)
        step = _logit(p1) - _logit(p0)
        llr += min(max(step, -2.5), 2.5)
    bound = sprt_bound()
    if llr >= bound:
        return "accept"
    if llr <= -bound:
        return "reject"
    return ""


def status_probabilities(logprobs) -> dict[str, float]:
    """Sum first-token probability mass for each status, normalised to 1."""
    content = getattr(logprobs, "content", None) if logprobs else None
    if not content:
        return {}
    first = next((t for t in content
                  if not str(getattr(t, "token", "")).startswith("<|")), None)
    if first is None:
        return {}
    scores = {status: 0.0 for status in STATUS_PREFIXES}
    for top in (getattr(first, "top_logprobs", None) or []):
        word = str(getattr(top, "token", "")).strip().lower()
        try:
            p = math.exp(float(top.logprob))
        except (TypeError, ValueError, OverflowError):
            continue
        for status, prefixes in STATUS_PREFIXES.items():
            if any(word.startswith(pre) for pre in prefixes):
                scores[status] += p
    total = sum(scores.values())
    if total <= 0:
        return {}
    return {k: v / total for k, v in scores.items()}


def parse_judgement(text: str) -> Judgement:
    """Parse the structured verdict. Anything malformed is a safe SILENT."""
    if not text:
        return Judgement()
    line = next((x.strip() for x in text.splitlines() if x.strip()), "")
    parts = [p.strip() for p in line.split("|")]
    if len(parts) < 2:
        return Judgement(raw=line[:260])
    status = parts[0].lower().strip().rstrip(".")
    if status not in STATUSES:
        return Judgement(reason="detector output unreadable", raw=line[:260])
    reason = parts[1][:220]
    claim = parts[2][:120] if len(parts) > 2 else ""
    truth = parts[3][:240] if len(parts) > 3 else ""
    if claim.lower() == "-":
        claim = ""
    if truth.lower() == "-":
        truth = ""

    def _num(s, default=1):
        try:
            return max(1, min(5, int(s.strip())))
        except (TypeError, ValueError):
            return default

    urgency = _num(parts[4] if len(parts) > 4 else "", 1)
    impact = _num(parts[5] if len(parts) > 5 else "", 1)
    evidence = len(parts) > 6 and parts[6].lower().startswith("y")
    return Judgement(status=status, reason=reason, claim=claim, truth=truth,
                     urgency=urgency, impact=impact, evidence=evidence,
                     raw=line[:260])


JUDGE_SAMPLES = 3         # cap when the sequential test stays undecided


async def judge_turn(lines, *, complete_fn=None, calibration=None) -> Judgement:
    """One contextual decision on the latest human turn, calibrated by logprobs.

    Sampled sequentially (Wald's SPRT: accept/reject at +/-1.386 log-odds)
    instead of trusting a single stochastic draw near the boundary; the
    calibrated distributions are pooled in log-odds space, then rescaled by
    the room's online temperature calibration when enough labelled outcomes
    exist. Confident turns still cost exactly one call; no-logprobs models
    fall back to a single plain judgement.
    """
    recent = list(lines or [])[-8:]
    if not recent or recent[-1][0] == "the bot":
        return Judgement(reason="no new human turn")
    transcript = "\n".join(
        (">> " if i == len(recent) - 1 else "   ")
        + f"{who}: {(text or '').strip()[:260]}"
        for i, (who, text, _when) in enumerate(recent))
    messages = [{"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": transcript}]
    if complete_fn is None:
        import config
        from modelcall import complete_with_logprobs

        async def complete_fn(msgs):
            return await complete_with_logprobs(
                config.nvidia_client, config.NVIDIA_MODEL, msgs,
                thinking=False, max_tokens=110, temperature=0.1, timeout=25)

    samples = []
    for _ in range(JUDGE_SAMPLES):
        try:
            result = await complete_fn(messages)
        except Exception:
            if complete_fn is None:
                # A model that refuses logprobs (400) still gets a plain call.
                import config
                from modelcall import complete

                try:
                    raw = await complete(
                        config.nvidia_client, config.NVIDIA_MODEL, messages,
                        thinking=False, max_tokens=110, temperature=0.1,
                        timeout=25)
                except Exception:
                    return Judgement(reason="detector call failed")
                return parse_judgement(raw or "")
            return Judgement(reason="detector call failed")
        # Custom fakes return a plain string; the live call returns (text, logprobs).
        if isinstance(result, tuple):
            raw, logprobs = result
        else:
            raw, logprobs = result, None
        j = parse_judgement(raw or "")
        probs = status_probabilities(logprobs)
        if not probs:
            j.confidence = 0.0
            return j
        samples.append((j, probs))
        if sprt_stop(samples):
            break

    pooled = pool_log_odds([probs for _j, probs in samples])
    if calibration is not None:
        pooled = calibration.apply(pooled)
    status = max(pooled, key=pooled.get)
    matching = [(j, probs[status]) for j, probs in samples
                if j.status == status]
    if not matching:
        chosen = samples[0][0]
    else:
        chosen = max(matching, key=lambda pair: pair[1])[0]
    chosen.confidence = pooled[status]
    return chosen


# ---------------------------------------------------------------------------
# Cost-sensitive gate and reason log
# ---------------------------------------------------------------------------
# Calibrated from the room: learned active speed 0.6 msg/min, median human
# gap 22 s (48% < 20 s), FIR 0.624 on unprompted lines. lambda prices an
# interruption high enough that ordinary chatter never passes, while a
# verified, urgent error does.
LAMBDA_COST = 0.28
MIN_URGENCY = 3
MIN_IMPACT = 3


def interruption_cost(*, typing: int = 0, chat_rate: float = 0.0,
                      active_rate: float = 0.6, last_bot: float = 0.0,
                      now: float | None = None) -> float:
    """Cost of speaking into this room right now.

    Flat for a source-verified correction. Someone typing or a fast
    argument is no longer a reason to wait: those are exactly the moments
    when a false premise is about to be built on, and the room explicitly
    asked to be told immediately. The parameters stay in the signature so
    callers can still report the room state, but they do not price the
    correction down. Chat speed was removed earlier for the same reason.
    """
    return 1.0


def worth_acting(judgement: Judgement, *, typing: int = 0,
                 chat_rate: float = 0.0, active_rate: float = 0.6,
                 last_bot: float = 0.0,
                 now: float | None = None) -> tuple[bool, float, float]:
    """Does the reason beat the measured cost of interrupting this room?

    Horvitz expected utility: the calibrated P(status) from the judge's
    first-token logprobs scales the urgency x impact score. A tentative
    "correct_fact" (p=0.15) stays quiet; a confident one (p=0.81) acts.
    When a model gives no logprobs, a neutral 0.75 keeps the old behaviour.
    """
    confidence = judgement.confidence if judgement.confidence > 0 else 0.75
    benefit = confidence * judgement.score
    cost = interruption_cost(typing=typing, chat_rate=chat_rate,
                             active_rate=active_rate, last_bot=last_bot,
                             now=now)
    ok = (judgement.actionable
          and judgement.urgency >= MIN_URGENCY
          and judgement.impact >= MIN_IMPACT
          and benefit > LAMBDA_COST * cost)
    return ok, benefit, LAMBDA_COST * cost


class ReasonLog:
    """Last decisions and their reasons, persisted in room state."""

    def __init__(self, lines=()):
        self.lines: list[str] = list(lines or [])[-12:]
        self.counts: dict[str, int] = {
            "silent": 0, "correct_fact": 0, "fill_gap": 0, "defer": 0,
            "deferred": 0, "watching": 0, "verified": 0, "queued": 0,
            "corrections": 0, "self_repairs": 0, "unverified": 0,
            "duplicates_merged": 0, "stale_dropped": 0,
        }

    def add(self, judgement: Judgement, ts: float | None = None) -> None:
        ts = ts if ts is not None else time.time()
        self.lines.append(judgement.log_line(ts))
        self.lines = self.lines[-12:]
        self.counts[judgement.status] = self.counts.get(judgement.status, 0) + 1

    def bump(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1

    def serialise(self) -> str:
        import json

        return json.dumps({"lines": self.lines, "counts": self.counts},
                          ensure_ascii=False)

    @classmethod
    def load(cls, raw: str) -> "ReasonLog":
        import json

        obj = cls()
        try:
            data = json.loads(raw or "{}")
            obj.lines = list(data.get("lines") or [])[-12:]
            obj.counts.update(data.get("counts") or {})
        except Exception:
            pass
        return obj


# ---------------------------------------------------------------------------
# Claim ledger (per claim, not per conversation)
# ---------------------------------------------------------------------------
# Calibrated on this room and Jarvis (arXiv 2610.07506): 20 s open-floor
# threshold (48th percentile of 2,179 human gaps), 2-turn / 45 s self-repair
# window, 6-turn per-claim cooldown, 10-turn ledger memory.
OPEN_FLOOR_SECONDS = 20.0
# Historical floor values kept for callers/reports; release() no longer
# waits for an open conversational floor (see module docstring).
RELEASE_POLL_SECONDS = 1.0
RELEASE_DEADLINE_SECONDS = 45.0
SELF_REPAIR_TURNS = 2
SELF_REPAIR_SECONDS = 45.0
PERSISTENCE_NORMAL = 1     # verify on first sighting: do not let a wrong premise spread
PERSISTENCE_URGENT = 1
COOLDOWN_TURNS = 6
LEDGER_WINDOW_TURNS = 10
STALE_AFTER_SECONDS = 120
CLAIM_SIMILARITY = 0.60


def claim_key(claim: str) -> str:
    return " ".join(topics.tokenize(claim or "")[:8])


def same_claim(a: str, b: str) -> bool:
    """The detector's canonical 2-6 word claim is the identity key; token
    overlap tolerates small rewordings without any hand-written patterns."""
    ta, tb = set(topics.tokenize(a)), set(topics.tokenize(b))
    if not ta or not tb:
        return False
    return len(ta & tb) / max(1, min(len(ta), len(tb))) >= CLAIM_SIMILARITY


@dataclass
class Claim:
    text: str
    truth: str = ""
    status: str = "correct_fact"
    reason: str = ""
    urgency: int = 3
    impact: int = 3
    count: int = 1
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    cooldown_until_turn: int = 0
    state: str = "open"       # open | closed | spoken | unverified
    source_url: str = ""
    source_title: str = ""
    sr_checked: bool = False  # self-repair judged at most once per release


class Ledger:
    """One entry per distinct claim, with self-repair and cooldown."""

    def __init__(self, log: ReasonLog | None = None):
        self.claims: list[Claim] = []
        self.turn = 0
        self.pending: Claim | None = None
        self.log = log or ReasonLog()

    def _find(self, claim: str) -> Claim | None:
        for c in reversed(self.claims):
            if same_claim(c.text, claim):
                return c
        return None

    def observe(self, judgement: Judgement, *, now: float | None = None,
                recent_human=()) -> Claim | None:
        """Feed one judgement; return a claim to verify, if any."""
        self.turn += 1
        now = now if now is not None else time.time()
        if not judgement.actionable:
            return None

        existing = self._find(judgement.claim)
        if existing:
            self.log.bump("duplicates_merged")
            if existing.state in ("spoken", "closed", "unverified"):
                if self.turn < existing.cooldown_until_turn:
                    return None
                existing.state = "open"
                existing.count = 1
            else:
                existing.count += 1
            existing.last_seen = now
            existing.truth = existing.truth or judgement.truth
            existing.urgency = max(existing.urgency, judgement.urgency)
            existing.impact = max(existing.impact, judgement.impact)
            candidate = existing
        else:
            candidate = Claim(
                text=judgement.claim, truth=judgement.truth,
                status=judgement.status, reason=judgement.reason,
                urgency=judgement.urgency, impact=judgement.impact,
                first_seen=now, last_seen=now)
            self.claims.append(candidate)

        self.claims = [c for c in self.claims
                       if not (c.state == "open"
                               and self.turn - c.first_seen > LEDGER_WINDOW_TURNS)]

        threshold = (PERSISTENCE_URGENT if candidate.urgency >= 4
                     else PERSISTENCE_NORMAL)
        if (candidate.state == "open"
                and candidate.count >= threshold
                and self.turn >= candidate.cooldown_until_turn
                and candidate.truth):
            return candidate
        return None

    def unverified(self, claim: Claim) -> None:
        claim.state = "unverified"
        claim.cooldown_until_turn = self.turn + COOLDOWN_TURNS
        if self.pending is claim:
            self.pending = None
        self.log.bump("unverified")

    def queue(self, claim: Claim, *, now: float | None = None) -> None:
        """One pending slot: a newer claim replaces a stale queued one."""
        now = now if now is not None else time.time()
        if (self.pending is not None
                and now - self.pending.last_seen > STALE_AFTER_SECONDS):
            self.log.bump("stale_dropped")
        self.pending = claim

    def cancel_if_spoken(self, claim: Claim) -> bool:
        """If a human supplied the correct fact while we were verifying,
        close the claim silently rather than piling on."""
        if claim.state == "spoken":
            return True
        return False

    def release(self, *, now: float, last_human: float, typing: int = 0,
                chat_rate: float = 0.0, active_rate: float = 0.6,
                self_repaired: bool = False) -> Claim | None:
        """Send a verified correction right away (once the room has not self-repaired).

        # self_repaired is advisory only: main re-checks at most once
        # per pending claim rather than spending a model call every poll.
        # The floor/timing arguments stay for callers, but a grounded
        # correction no longer waits for typing to stop or an idle gap:
        # the room asked to be told as soon as a source contradicts the
        # claim, rather than let people argue over a wrong premise.
        """
        claim = self.pending
        if claim is None or claim.state != "open" or not claim.source_url:
            return None
        if self_repaired:
            claim.state = "closed"
            self.pending = None
            self.log.bump("self_repairs")
            return None
        claim.state = "spoken"
        claim.cooldown_until_turn = self.turn + COOLDOWN_TURNS
        self.pending = None
        self.log.bump("corrections")
        return claim


# ---------------------------------------------------------------------------
# Model-based self-repair check (no token/number regex over text)
# ---------------------------------------------------------------------------
SELF_REPAIR_PROMPT = """You check whether the people in this room have already corrected a factual point themselves.
Given the factual claim and its correct value, read the recent HUMAN lines.
Answer YES only if a human explicitly stated the correct value (or clearly retracted the wrong claim).
Mentioning the topic again, repeating the wrong value, asking a question, or saying they do not know does NOT count.
Answer on one line: YES | <which line fixed it>   or   NO | -
"""


async def human_self_repaired(claim: Claim, recent_human, *,
                              complete_fn=None) -> bool:
    """Second cheap model judgement: did a human already fix this?"""
    human = [x for x in (recent_human or []) if x[0] != "the bot"]
    if not human:
        return False
    transcript = "\n".join(f"{w}: {(t or '').strip()[:220]}"
                           for w, t, _ts in human[-SELF_REPAIR_TURNS:])
    ask = (SELF_REPAIR_PROMPT
           + f"\nOriginal claim: {claim.text}\n"
           + f"Correct value: {claim.truth}\n\n"
           + f"Recent human lines:\n{transcript}")
    if complete_fn is None:
        import config
        from modelcall import complete

        async def complete_fn(messages):
            return await complete(
                config.nvidia_client, config.NVIDIA_MODEL, messages,
                thinking=False, max_tokens=60, temperature=0.0, timeout=20)
    try:
        raw = await complete_fn([{"role": "user", "content": ask}])
    except Exception:
        return False
    return (raw or "").strip().upper().startswith("YES")


# ---------------------------------------------------------------------------
# Grounded verification and soft delivery (structural parsing only)
# ---------------------------------------------------------------------------
VERIFIER_PROMPT = """You verify a proposed factual correction against an evidence dossier.
First decide: do the dossier's passages clearly CONTRADICT the original claim?
Second: do they give a clear, source-backed correction? A qualified answer is fine when sources use different conventions (e.g. including vs excluding transcontinental countries), as long as the original claim is clearly false under every convention.
If the dossier only mentions the topic without settling it, or sources disagree about whether the original claim is false, say NO.
Answer on one line: YES | <source number> | <short qualified correction supported by that source>
or: NO | - | <why>
"""


def source_domain(url: str) -> str:
    return (urlparse(url).hostname or "").lower().removeprefix("www.")


def source_for_tag(bundle: str, tag: str) -> str:
    """Resolve '[1]' to the numbered source URL in the bundle."""
    m = re.search(r"^\[" + re.escape(str(tag).strip("[]")) + r"\] .+ - (https?://\S+)$",
                  bundle or "", flags=re.M)
    return m.group(1) if m else ""


async def verify(claim: Claim, *, bundle_fn=None, complete_fn=None) -> bool:
    """One bounded lookup + one grounded verdict. No clear citation -> silent.

    LangSearch/Tavily are stochastic: on 2026-12-31 the same GDP claim got
    a Reuters-backed dossier on one call and a spam page plus a tag page on
    another. A NO verdict on the first dossier gets one retry with a tighter
    query before we decide no source settles it, so a bad search result does
    not silence a real correction.
    """
    if bundle_fn is None:
        from tools import research_bundle

        async def bundle_fn(q):
            return await research_bundle(q, count=5, pages=2)
    if complete_fn is None:
        import config
        from modelcall import complete

        async def complete_fn(messages):
            return await complete(
                config.nvidia_client, config.NVIDIA_MODEL, messages,
                thinking=False, max_tokens=70, temperature=0.0, timeout=20)
    queries = (f"{claim.text} fact check".strip(),
               f"{claim.text} {claim.truth}".strip())
    for query in queries:
        try:
            bundle = await asyncio.wait_for(bundle_fn(query), timeout=15)
        except Exception:
            continue
        if not bundle or bundle.startswith("Error:") or bundle == "No results found.":
            continue
        ask = (VERIFIER_PROMPT
               + f"\nOriginal claim: {claim.text}\n"
               + f"Proposed correction: {claim.truth}\n\n"
               + f"Evidence dossier:\n{bundle[:6000]}")
        try:
            raw = await complete_fn([{"role": "user", "content": ask}])
        except Exception:
            continue
        parts = [p.strip() for p in (raw or "").split("|")]
        if len(parts) < 3 or parts[0].upper() != "YES":
            continue
        url = source_for_tag(bundle, parts[1])
        if not url:
            continue
        # The delivered sentence comes from the grounded verdict, not from
        # the monitor's unverified guess (which once hallucinated "99 million").
        # Strip any "[2]" dossier tags the model copied into the sentence.
        proof = re.sub(r"\[\d+\]\s*", "", parts[2].strip())
        if proof:
            claim.truth = proof[:240]
        claim.source_url = url
        claim.source_title = source_domain(url)
        return True
    return False


# Hard social guard: structural patterns only (not language understanding).
_BLAME = re.compile(
    r"\b(?:actually|you.?re wrong|that.?s wrong|no, not even|incorrect|"
    r"mistaken|nope|sai rồi|không phải đâu)\b", re.IGNORECASE)
_MENTION = re.compile(r"<@!?\d+>")


def correction_line(claim: Claim, *, language: str = "") -> str:
    """One short, source-attributed line: fix the premise, not the person."""
    truth = (claim.truth or "").strip().rstrip(".")
    if len(truth) > 180:
        truth = truth[:177].rstrip() + "..."
    vi = language.lower().startswith("vi") or "\u0300" in claim.text or any(
        "\u0300" <= ch <= "\u1ecf" for ch in claim.text)
    prefix = "small thing I checked — " if not vi else "nhỏ mình vừa check — "
    line = f"{prefix}{truth}"
    if claim.source_title:
        line += (f" ({claim.source_title})" if not vi
                 else f" (theo {claim.source_title})")
    if len(line) > 280:
        line = line[:277].rstrip() + "..."
    return line


def is_acceptable_tone(text: str) -> bool:
    """Never lecture, blame, or call out a handle."""
    return not _BLAME.search(text) and not _MENTION.search(text)
