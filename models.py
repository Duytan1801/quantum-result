"""The models this bot can actually use, discovered from the endpoint.

`config.py` names a few models by hand. That was fine when the endpoint
served a handful, but NVIDIA now exposes thirty-three, and a room picking
with `!model` should be able to choose from what is live rather than from a
list somebody wrote into the source weeks ago.

This module is the registry:

  * `available()` asks `/v1/models`, filtered to models that can hold a
    conversation (no embedders, guards, detectors or video generators),
    cached for a few minutes so `!model` does not hit the API on every look.
  * `resolve(text)` accepts either a short slug (`super`, `bolt`, `kimi`,
    `glm`) or a full id (`moonshotai/kimi-k3.1-pro`) and checks it against
    what is live.
  * `describe(model_id)` gives the room a readable label.

A dead endpoint does not break choosing: `available()` returns the static
list from config in that case, so `!model super` still works when NVIDIA's
model catalogue is briefly down.
"""

import json
import os
import re
import time
import urllib.request

from config import (BOLT_MODEL, GROQ_MODEL, MINIMAX_MODEL, NVIDIA_API_KEY,
                    NVIDIA_API_URL, NVIDIA_MODEL, STEP5_MODEL)

CATALOGUE_URL = NVIDIA_API_URL + "/models"
CACHE_SECONDS = float(os.getenv("MODEL_LIST_CACHE", "180"))

# Models that are not text or vision chat models. Everything else the
# endpoint serves is offered in `!model`: the room decides, and a model
# that is slow, odd or bad at chat can still be tried by number or slug.
# Excluded here are only the ones that cannot hold a conversation at all -
# embedders, retrievers, safety/topic guards, decision/classification
# heads, PII extractors, translators, calibration and video detectors.
NOT_CHAT = re.compile(
    r"embed|retriev|guard|safety|content|detector|decid|decis|nvclip|"
    r"translat|calibration|gliner|synthetic-video|pii",
    re.IGNORECASE,
)

# The old slugs stay, so every room that already chose one keeps working.
ALIASES = {
    "super": NVIDIA_MODEL,
    "nemotron": NVIDIA_MODEL,
    "nvidia": NVIDIA_MODEL,
    "minimax": MINIMAX_MODEL,
    "groq": GROQ_MODEL,
    "bolt": BOLT_MODEL,
    "step5": STEP5_MODEL,
    "step": STEP5_MODEL,
}

_cache = {"at": 0.0, "ids": []}


def _catalogue() -> list[str]:
    """The full model list from the endpoint, or [] when it is down."""
    if not NVIDIA_API_KEY:
        return []
    request = urllib.request.Request(
        CATALOGUE_URL,
        headers={"Authorization": f"Bearer {NVIDIA_API_KEY}",
                 "User-Agent": "model-registry/1.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        data = json.loads(response.read().decode())
    return [str(item.get("id") or "") for item in data.get("data", [])]


def available(force: bool = False) -> list[str]:
    """Chat models the endpoint serves now, newest catalogue wins.

    The static names are kept as a floor: a model that disappears from the
    catalogue for an hour does not silently change what a room's `!model`
    already stored.
    """
    now = time.time()
    if not force and _cache["ids"] and now - _cache["at"] < CACHE_SECONDS:
        return list(_cache["ids"])
    try:
        ids = _catalogue()
    except Exception as exc:
        print(f"model registry: catalogue unavailable ({str(exc)[:80]})")
        return static()
    chat = [m for m in ids if m and not NOT_CHAT.search(m)]
    # The known ones go first so the list is stable between refreshes.
    known = [m for m in (NVIDIA_MODEL, MINIMAX_MODEL, BOLT_MODEL, STEP5_MODEL)
             if m in chat]
    rest = sorted(m for m in chat if m not in known)
    _cache["at"] = now
    _cache["ids"] = known + rest
    return list(_cache["ids"])


def static() -> list[str]:
    """The models config.py knows about, when the catalogue is down."""
    return [m for m in (NVIDIA_MODEL, MINIMAX_MODEL, BOLT_MODEL, STEP5_MODEL)
            if m] + ([GROQ_MODEL] if GROQ_MODEL else [])


def slug(model_id: str) -> str:
    """A short name for a full model id, from the part after the slash."""
    text = str(model_id or "")
    return text.rsplit("/", 1)[-1].lower()


def resolve(text: str) -> str:
    """Turn what somebody typed into a live model id, or "" if unknown."""
    asked = (text or "").strip()
    if not asked:
        return ""
    low = asked.lower()
    if low in ALIASES:
        return ALIASES[low]
    ids = available()
    # A number is the label the room uses. Numbering comes from the live
    # catalogue's order, so `!model 1` always means the first model on the
    # list that `!model list` just showed - no names to remember or typo.
    if low.isdigit():
        index = int(low) - 1
        if 0 <= index < len(ids):
            return ids[index]
        return ""
    # A full id, exact or case-insensitive.
    for model_id in ids:
        if low == model_id.lower():
            return model_id
    # A short name from the part after the slash: `kimi` finds
    # `moonshotai/kimi-k3.1-pro`, `glm` finds `z-ai/glm-5.3-flash`.
    hits = [m for m in ids if slug(m) == low]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        hits = [m for m in ids if low in slug(m)]
    return hits[0] if len(hits) == 1 else ""


def choices() -> dict[str, str]:
    """Every short name the room can type, mapped to a model id."""
    out = dict(ALIASES)
    for model_id in available():
        out[slug(model_id)] = model_id
    return out


def describe(model_id: str) -> str:
    """One line for the `!model list` output."""
    if model_id == NVIDIA_MODEL:
        return "Nemotron 3.5 Super VL - the strongest, the one that reads a room whole"
    if model_id == MINIMAX_MODEL:
        return "MiniMax M3.1 Flash - quick, but rate-limited to a few a minute"
    if model_id == BOLT_MODEL:
        return "Nemotron 3.5 Bolt - small and fast for short turns"
    if model_id == STEP5_MODEL:
        return "Step-5 Preview - reads pictures, but slow and writes tool calls as prose"
    return str(model_id or "")
