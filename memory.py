"""Semantic long-term memory.

SimpleMem's core idea - store atomic memories and retrieve the ones relevant to
the current question, instead of summarising the whole conversation into one
lossy blob - is implemented here against the stack the bot already has:
Turso/SQLite for storage and the NVIDIA embeddings API for vectors.

No heavy dependencies: no torch, no LanceDB, no local vector store.

The architecture, end to end:

  extract      An LLM turns each exchange into atomic, self-contained facts.
               Only exchanges that could contain something durable get here -
               a greeting does not cost an LLM call.
  embed        Every memory is embedded with the NVIDIA API. The model and its
               dimension are recorded with the row, so vectors from different
               models are never silently compared.
  store        Memories are upserted on (user_id, content), so the same fact
               learned twice is stored once.
  retrieve     The question is embedded and the nearest memories are found by
               cosine similarity, biased towards recent ones. A relevance
               floor keeps unrelated memories out of the prompt.
  inject       The memories that survive are handed to the model as
               established context for the current turn.

The memories table is created on first use (see storage.py). Until it
exists, the bot detects that and runs without long-term memory.
"""

import asyncio
import json
import os
import re
import time
import unicodedata

import httpx

from cache import CACHES
from config import NVIDIA_API_KEY, NVIDIA_API_URL, provider_chain

# Benchmarked against the other NVIDIA embedding models on real memories:
# nemotron-3-embed-1b is the fastest, but nemotron-3.5-embed-1b is the newer
# model line and matched it on retrieval quality (R@1 0.933, MRR 0.943) in
# testing. Both are 2048 dimensions, so the vector index size is the same.
EMBED_MODEL = os.getenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")

# The preferred model sometimes hangs at the API's end - nemotron-3.5-embed-1b
# stopped answering altogether on 2026-11-19 - which would leave the bot with
# no memory at all. The older model is the backup: same 2048 dimensions, same
# measured retrieval quality, and it answers in about a second.
EMBED_MODEL_FALLBACK = os.getenv("EMBED_MODEL_FALLBACK", "nvidia/nemotron-3-embed-1b")

# Which model is actually in use. Settled by a probe and then kept for the
# life of the process, so every vector in the table comes from the same
# model and stays comparable.
_active_embed_model = EMBED_MODEL
_active_model_checked = False

# Models that stopped answering, and when they may be tried again.
_dropped_until: dict[str, float] = {}

# Which model the stored memories are in, and when that was last looked at.
# The store decides the model, so this is read before the probe.
_stored_model_cache = ""
_stored_model_checked_at = 0.0
STORED_MODEL_TTL = 300.0

# How long a model that failed is left alone before it is tried again.
MODEL_RETRY_AFTER = float(os.getenv("MEMORY_MODEL_RETRY_AFTER", "3600"))

EMBED_DIM = 2048

MEMORY_TABLE = "memories"
MATCH_FN = "match_memories"

# Relevance floor for injecting a memory into the prompt.
#
# The embeddings API embeds queries and passages with different prefixes, so
# cosine similarity between them runs lower than a plain "query vs query"
# number. Measured over 15 real questions against real memories, correct
# matches scored 0.33-0.68 (median 0.58) while questions with no matching
# memory topped out at 0.14. A floor of 0.15 separates the two cleanly, so
# irrelevant memories are not pasted into the prompt and mistaken for fact.
MIN_RELEVANCE = float(os.getenv("MEMORY_MIN_SCORE", "0.15"))

# How much a recent memory is favoured over an old one. 0.15 means a memory
# from today scores 0.15 higher than the same memory from a year ago.
RECENCY_WEIGHT = float(os.getenv("MEMORY_RECENCY_WEIGHT", "0.15"))

# After this many days a memory's recency bonus has halved.
RECENCY_HALF_LIFE_DAYS = float(os.getenv("MEMORY_HALF_LIFE_DAYS", "90"))

# Cosine distance below which two memories are treated as revisions of each
# other (the newer one wins). Measured on real memories: a revision pair sits
# at similarity 0.83, two unrelated facts at 0.63.
DEDUPE_DISTANCE = float(os.getenv("MEMORY_DEDUPE_DISTANCE", "0.25"))

# How many memories to keep per user. The store is pruned when it grows
# past this, dropping the least useful rows first.
MEMORY_CAP = int(os.getenv("MEMORY_CAP", "2000"))

# Where the memories live is optional - if the table is missing the bot just
# runs without long-term memory.
_available = None
_available_checked_at = 0.0

# Re-probe this often if the table is missing, so the bot picks it up after
# the SQL has been run without needing a restart.
REPROBE_SECONDS = 300

# Queries are often repeated ("what did I ask you to simulate?"), and each
# embedding costs about half a second. The shared cache makes the repeat
# free. It has a time limit, so an embedding made with one model does not
# outlive the model it was made with, and it is thread-safe, because the
# embedding call runs in a worker thread.
def _cache_get(key: str):
    return CACHES.get("embed", key)


def _cache_put(key: str, value: list[float]):
    CACHES.put("embed", key, value)

# The embeddings API is occasionally slow. A call is retried rather than
# being allowed to fail the turn, but it must not hang for a minute either.
EMBED_TIMEOUT = float(os.getenv("MEMORY_EMBED_TIMEOUT", "20"))
EMBED_ATTEMPTS = int(os.getenv("MEMORY_EMBED_ATTEMPTS", "3"))

# How many texts go in one embedding call.
EMBED_BATCH = int(os.getenv("MEMORY_EMBED_BATCH", "64"))

# The probe decides which model every memory in the table is compared with,
# so it is given more time than an ordinary call. The preferred model
# answers only now and then, and a too-hasty probe would give up on it.
PROBE_TIMEOUT = float(os.getenv("MEMORY_PROBE_TIMEOUT", "45"))


def _cache_get(key: str):
    return CACHES.get("embed", key)


def _cache_put(key: str, value: list[float]):
    CACHES.put("embed", key, value)


async def is_available() -> bool:
    """Is the memories table set up? Cached, but re-probed periodically."""
    global _available, _available_checked_at
    now = time.monotonic()
    if _available is None or (not _available and now - _available_checked_at > REPROBE_SECONDS):
        _available_checked_at = now
        _available = await asyncio.to_thread(_table_exists)
    return _available


def _table_exists() -> bool:
    """Cheap check that the memories table is there. No embedding call."""
    from storage import query

    try:
        query(f"SELECT id FROM {MEMORY_TABLE} LIMIT 1")
        return True
    except Exception:
        return False


async def _probe_model(model: str) -> bool:
    """Does this embedding model answer?"""
    try:
        async with httpx.AsyncClient(timeout=PROBE_TIMEOUT) as client:
            resp = await client.post(
                f"{NVIDIA_API_URL}/embeddings",
                headers={
                    "Authorization": f"Bearer {NVIDIA_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "input": ["probe"],
                    "encoding_format": "float",
                    "input_type": "passage",
                    "truncate": "END",
                },
            )
        if resp.status_code != 200:
            return False
        data = resp.json()
        vectors = data.get("data") or []
        return bool(vectors) and len(vectors[0].get("embedding") or []) == EMBED_DIM
    except Exception:
        return False


async def _stored_model() -> str:
    """Which embedding model are the stored memories actually in?

    Vectors from two different models are not comparable, so this decides
    what the whole store is in. It is the one thing that has to be right:
    a search that compares a 3.5 query against 3.0 memories returns
    nonsense, and silently so - it looks like the bot has forgotten
    everything.
    """
    global _stored_model_cache, _stored_model_checked_at

    now = time.monotonic()
    if (_stored_model_checked_at
            and now - _stored_model_checked_at < STORED_MODEL_TTL):
        return _stored_model_cache

    _stored_model_checked_at = now
    try:
        from storage import query

        rows_data = query(f"SELECT embed_model FROM {MEMORY_TABLE} LIMIT 200")
        rows = [r.get("embed_model") for r in rows_data if r.get("embed_model")]
    except Exception as exc:
        print(f"could not read the stored embedding model: {exc}")
        return _stored_model_cache

    if rows:
        # The model most of the memories are in.
        counts = {}
        for m in rows:
            counts[m] = counts.get(m, 0) + 1
        _stored_model_cache = max(counts, key=counts.get)
    return _stored_model_cache


async def active_model(force: bool = False) -> str:
    """The embedding model to use, settled by a probe.

    The model the store is already in comes first. That sounds like a
    small thing, and it is not: vectors from different models cannot be
    compared, so switching models means re-embedding every memory. If
    the probe simply took whichever model answered fastest, a preferred
    model that answers now and then would quietly turn the whole store
    into noise twice a day.

    So the store decides. The preferred model is only chosen when the
    store is empty, or when the model the store is in has stopped
    answering.
    """
    global _active_embed_model, _active_model_checked

    if _active_model_checked and not force:
        return _active_embed_model

    _active_model_checked = True
    now = time.monotonic()

    stored = await _stored_model()
    candidates = []
    if stored in (EMBED_MODEL, EMBED_MODEL_FALLBACK):
        # The store is in this model, so this is the one to keep using.
        candidates.append(stored)
    for candidate in (EMBED_MODEL, EMBED_MODEL_FALLBACK):
        if candidate not in candidates:
            candidates.append(candidate)

    for candidate in candidates:
        if _dropped_until.get(candidate, 0) > now:
            # It was dropped recently; leave it alone for now.
            continue

        if await _probe_model(candidate):
            if candidate != _active_embed_model:
                print(f"memory: using the {candidate} embedding model")
            _active_embed_model = candidate
            return _active_embed_model

        print(f"memory: {candidate} did not answer")
        _dropped_until[candidate] = now + MODEL_RETRY_AFTER

    # Neither answered. Keep whatever is in use and let the retry logic in
    # embed() deal with it.
    return _active_embed_model


async def _embed_with(model: str, texts: list[str], input_type: str) -> list:
    """One embedding call, with the retries. Returns [] on failure."""
    payload = {
        "model": model,
        "input": texts,
        "encoding_format": "float",
        "input_type": input_type,
        "truncate": "END",
    }
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
    }

    for attempt in range(EMBED_ATTEMPTS):
        try:
            async with httpx.AsyncClient(timeout=EMBED_TIMEOUT) as client:
                resp = await client.post(f"{NVIDIA_API_URL}/embeddings",
                                         headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            # The API may reorder items; sort by index to be safe.
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            return [item["embedding"] for item in items]
        except Exception:
            if attempt < EMBED_ATTEMPTS - 1:
                await asyncio.sleep(1.5 * (attempt + 1))
    return []


async def embed(texts: list[str], input_type: str = "passage") -> list[list[float]]:
    """Embed texts with the NVIDIA embeddings API.

    Queries are cached: the same question asked twice only pays for the
    embedding once. The API is occasionally slow, so a call is retried
    rather than being allowed to fail the turn.
    """
    if not texts:
        return []
    if not NVIDIA_API_KEY:
        raise RuntimeError("NVIDIA_API_KEY is not set")

    model = await active_model()

    if input_type == "query":
        key = f"{model}\x00{texts[0]}"
        cached = _cache_get(key)
        if cached is not None:
            return [cached]

    vectors = await _embed_with(model, texts, input_type)
    if not vectors:
        # The model stopped answering. Settle on whichever one works now and
        # try again, rather than losing memory for the whole session.
        other = await active_model(force=True)
        if other != model:
            print(f"memory: switched the embedding model to {other}")
            vectors = await _embed_with(other, texts, input_type)
            if vectors:
                # The stored memories were made with the old model and
                # cannot be compared with these, so they are re-embedded.
                asyncio.create_task(_reembed_in_background(other))

    if not vectors:
        raise RuntimeError(f"embedding failed after {EMBED_ATTEMPTS} tries "
                           f"with {model}")

    if len(vectors[0]) != EMBED_DIM:
        raise RuntimeError(
            f"{model} returned {len(vectors[0])}-dimension vectors but the "
            f"table is vector({EMBED_DIM}). Change EMBED_MODEL and EMBED_DIM "
            f"together, and re-embed the stored memories."
        )

    if input_type == "query":
        _cache_put(key, vectors[0])
    return vectors


async def _reembed_in_background(model: str):
    """Re-embed the stored memories after the model changed."""
    try:
        count = await reembed_stale_memories()
        if count:
            print(f"memory: re-embedded {count} memories for {model}")
    except Exception as exc:
        print(f"memory: re-embed failed ({exc})")


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vector) + "]"


def _norm_content(content: str) -> str:
    """Normalise a memory so two copies of it compare equal."""
    return " ".join(re.findall(r"\w+", (content or "").lower()))


async def retrieve_memories(user_id: str, query: str, top_k: int = 6,
                            min_score: float = None,
                            scopes: list[str] = None) -> list[dict]:
    """Find the stored memories most relevant to a query.

    Results below the relevance floor are dropped: a memory that has nothing
    to do with the question does not belong in the prompt, where the model
    would treat it as established fact.

    Revisions are resolved by the search function, which keeps the newer of
    two memories that are about the same thing but say different things.

    `scopes` are the keys to search. A shared channel passes both the
    person's own key and the channel's key, so the bot remembers what
    everyone in the room has been talking about. The same memory stored
    under two keys is returned once.
    """
    scopes = [str(s) for s in (scopes or [user_id]) if s]
    vectors = await embed([query], input_type="query")
    if not vectors:
        return []
    model = await active_model()
    literal = _vector_literal(vectors[0])

    results = []
    for scope in scopes:
        try:
            found = await asyncio.to_thread(
                _match_memories, scope, literal, top_k, model
            )
        except Exception as exc:
            print(f"memory search failed for scope {scope}: {exc}")
            continue
        results.extend(found or [])

    if min_score is None:
        min_score = MIN_RELEVANCE

    kept = []
    seen_content = set()
    for row in results:
        similarity = row.get("similarity")
        if similarity is None:
            similarity = row.get("score") or 0.0
        if similarity < min_score:
            continue
        # The same memory can live under more than one scope (a shared
        # channel stores it under the person's key and the channel's key).
        key = _norm_content(row.get("content"))
        if key in seen_content:
            continue
        seen_content.add(key)
        row["similarity"] = similarity
        kept.append(row)

    kept.sort(key=lambda r: r.get("score") or 0.0, reverse=True)
    kept = kept[:top_k]

    if kept:
        _touch([r["id"] for r in kept if r.get("id")])
    return kept


def _touch(ids: list) -> None:
    """Record that these memories were used. Never worth failing a turn over."""
    if not ids:
        return
    try:
        from storage import execute, _stamp
        stamp = _stamp()
        marks = ",".join("?" for _ in ids)
        execute(
            f"UPDATE {MEMORY_TABLE} SET last_used_at = ?, "
            f"use_count = use_count + 1 WHERE id IN ({marks})",
            (stamp, *ids))
    except Exception:
        pass


def _match_memories(user_id: str, embedding: str, top_k: int,
                    model: str = "") -> list[dict]:
    """Search memories by cosine similarity. Runs in a thread.

    The old version called a pgvector SQL function. The new version
    fetches the scope's memories and computes the search in Python:
    cosine similarity, recency-weighted score, and the same
    revision-deduplication rule (a newer memory about the same thing
    supersedes an older one when their cosine distance is below
    DEDUPE_DISTANCE). The cap is MEMORY_CAP per scope, so the fetch is
    bounded and the arithmetic is cheap.
    """
    import math
    from datetime import datetime, timezone
    from storage import query

    query_vec = json.loads(embedding)
    model = model or EMBED_MODEL

    rows = query(
        f"SELECT id, kind, content, embedding, created_at "
        f"FROM {MEMORY_TABLE} "
        f"WHERE user_id = ? AND embedding IS NOT NULL AND embed_model = ?",
        (user_id, model))

    now = datetime.now(timezone.utc)
    norm_q = math.sqrt(sum(x * x for x in query_vec))
    if norm_q == 0:
        return []

    scored = []
    for row in rows:
        try:
            mem_vec = json.loads(row["embedding"])
        except (ValueError, TypeError):
            continue
        dot = sum(x * y for x, y in zip(query_vec, mem_vec))
        norm_m = math.sqrt(sum(x * x for x in mem_vec))
        if norm_m == 0:
            continue
        similarity = dot / (norm_q * norm_m)
        try:
            created_str = str(row.get("created_at") or "")
            if created_str.endswith("+00"):
                created_str += ":00"
            created = datetime.fromisoformat(created_str)
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            age_days = (now - created).total_seconds() / 86400.0
        except Exception:
            age_days = 0.0
        recency = RECENCY_WEIGHT * math.exp(
            -math.log(2) * age_days / max(RECENCY_HALF_LIFE_DAYS, 1))
        score = similarity + recency
        scored.append({
            "id": row["id"],
            "kind": row.get("kind") or "fact",
            "content": row.get("content") or "",
            "score": score,
            "similarity": similarity,
            "created_at": row.get("created_at"),
            "age_days": age_days,
            "_vec": mem_vec,
        })

    scored.sort(key=lambda r: r["score"], reverse=True)

    kept = []
    for i, candidate in enumerate(scored):
        cand_vec = candidate["_vec"]
        superseded = False
        for newer in scored[:i]:
            if newer["content"] == candidate["content"]:
                continue
            newer_vec = newer["_vec"]
            dot = sum(x * y for x, y in zip(cand_vec, newer_vec))
            norm_c = math.sqrt(sum(x * x for x in cand_vec))
            norm_n = math.sqrt(sum(x * x for x in newer_vec))
            if norm_c == 0 or norm_n == 0:
                continue
            sim = dot / (norm_c * norm_n)
            if (1 - sim) < DEDUPE_DISTANCE:
                superseded = True
                break
        if not superseded:
            kept.append(candidate)
        if len(kept) >= top_k:
            break

    for row in kept:
        row.pop("_vec", None)

    return kept[:top_k]


async def store_memories(user_id: str, memories: list[dict],
                         source: str = None,
                         scopes: list[str] = None) -> int:
    """Store memories. Each is {"content": str, "kind": str}.

    `scopes` are the keys to write to. A shared channel passes both the
    person's own key and the channel's key, so a fact learned in a room is
    still known in that room even when somebody else asks about it later.
    """
    memories = [m for m in memories if (m.get("content") or "").strip()]
    if not memories:
        return 0
    scopes = [str(s) for s in (scopes or [user_id]) if s]
    # A test room never contributes to the picture. The live room once
    # learned from `channel:live-test` that "jade_m8 feels very tired
    # today and wants to take a break" - a fact about Jade, in Jade's
    # own scope, written by a test run - and a test that writes a person
    # is a test that cannot be re-run safely. `scope_plan` already keeps a
    # test room's turn to itself; this is the same rule one layer down,
    # for the callers that come straight here.
    from scopes import is_test_scope

    keep = [s for s in scopes if not is_test_scope(s)]
    if len(keep) != len(scopes):
        dropped = [s for s in scopes if is_test_scope(s)]
        print(f"memory: not writing to the test room(s) {dropped} - "
              f"a test room contributes nothing to the picture")
        scopes = keep
        if not scopes:
            return 0
    model = await active_model()
    try:
        vectors = await embed([m["content"] for m in memories])
    except Exception as exc:
        print(f"could not embed memories: {exc}")
        return 0

    rows = []
    for scope in scopes:
        for i, m in enumerate(memories):
            rows.append({
                "user_id": scope,
                "kind": m.get("kind", "fact"),
                "content": m["content"].strip(),
                "embedding": vectors[i],
                "embed_model": model,
                "embed_dim": EMBED_DIM,
                "source": source,
            })

    def _insert():
        from storage import execute_batch, _stamp
        stamp = _stamp()
        statements = []
        for row in rows:
            statements.append((
                f"INSERT INTO {MEMORY_TABLE} "
                f"(user_id, kind, content, embedding, embed_model, embed_dim, "
                f"source, created_at, updated_at) "
                f"VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                f"ON CONFLICT(user_id, content) DO UPDATE SET "
                f"embedding = excluded.embedding, "
                f"embed_model = excluded.embed_model, "
                f"updated_at = excluded.updated_at, "
                f"source = excluded.source",
                (row["user_id"], row["kind"], row["content"],
                 _vector_literal(row["embedding"]), row["embed_model"],
                 row["embed_dim"], row.get("source"), stamp, stamp)
            ))
        execute_batch(statements)

    try:
        await asyncio.to_thread(_insert)
    except Exception as exc:
        print(f"could not store memories: {exc}")
        return 0

    for scope in scopes:
        await prune_memories(scope)
    return len(memories)


async def forget_memories(user_id: str, text: str) -> int:
    """Delete the user's memories that mention `text`.

    This is the way a user gets rid of something the bot remembered about
    them. Matching is on the text, case-insensitively, so "forget tokyo"
    removes the memories that talk about Tokyo.
    """
    text = (text or "").strip()
    if not text:
        return 0
    from storage import query, execute

    try:
        rows = query(
            f"SELECT id, content FROM {MEMORY_TABLE} "
            f"WHERE user_id = ? AND lower(content) LIKE ?",
            (str(user_id), f"%{text.lower()}%"))
    except Exception as exc:
        print(f"could not find memories to forget: {exc}")
        return 0

    if not rows:
        return 0

    ids = [r["id"] for r in rows]
    try:
        marks = ",".join("?" for _ in ids)
        await asyncio.to_thread(
            lambda: execute(
                f"DELETE FROM {MEMORY_TABLE} WHERE id IN ({marks})", ids))
    except Exception as exc:
        print(f"could not forget memories: {exc}")
        return 0
    return len(ids)


async def prune_memories(user_id: str, cap: int = None) -> int:
    """Keep the store within its cap, dropping the least useful memories.

    A memory is worth keeping if it has been used before, or if it is recent.
    The rest go, oldest and least used first.
    """
    cap = cap or MEMORY_CAP
    from storage import query, execute

    try:
        rows = query(
            f"SELECT id, use_count, last_used_at, created_at FROM {MEMORY_TABLE} "
            f"WHERE user_id = ?",
            (str(user_id),))
    except Exception:
        return 0

    if len(rows) <= cap:
        return 0

    def rank(row):
        used = row.get("last_used_at")
        # Memories that have been retrieved before are worth keeping.
        return (1 if used else 0, row.get("use_count") or 0, str(row.get("created_at") or ""))

    rows.sort(key=rank)
    doomed = [r["id"] for r in rows[:len(rows) - cap]]
    if not doomed:
        return 0
    try:
        marks = ",".join("?" for _ in doomed)
        await asyncio.to_thread(
            lambda: execute(
                f"DELETE FROM {MEMORY_TABLE} WHERE id IN ({marks})", doomed))
    except Exception as exc:
        print(f"could not prune memories: {exc}")
        return 0
    return len(doomed)


async def reembed_stale_memories(user_id: str = None) -> int:
    """Re-embed memories that were stored with a different embedding model.

    Vectors from different models are not comparable, so a model change
    leaves the old rows useless. This re-embeds them in place.
    """
    model = await active_model()
    try:
        from storage import query as db_query
        if user_id:
            rows = db_query(
                f"SELECT id, user_id, kind, content, source FROM {MEMORY_TABLE} "
                f"WHERE embed_model != ? AND user_id = ?",
                (model, str(user_id)))
        else:
            rows = db_query(
                f"SELECT id, user_id, kind, content, source FROM {MEMORY_TABLE} "
                f"WHERE embed_model != ?",
                (model,))
    except Exception as exc:
        print(f"could not list stale memories: {exc}")
        return 0
    if not rows:
        return 0

    try:
        # The API takes a limited number of texts at a time, so the rows go
        # through in batches.
        vectors = []
        for start in range(0, len(rows), EMBED_BATCH):
            chunk = await embed([r["content"] for r in rows[start:start + EMBED_BATCH]])
            if not chunk:
                raise RuntimeError(f"the batch at {start} did not embed")
            vectors.extend(chunk)
    except Exception as exc:
        print(f"could not embed stale memories: {exc}")
        return 0

    def _update():
        from storage import execute, _stamp
        stamp = _stamp()
        for row, vector in zip(rows, vectors):
            execute(
                f"UPDATE {MEMORY_TABLE} SET embedding = ?, embed_model = ?, "
                f"embed_dim = ?, source = ?, updated_at = ? WHERE id = ?",
                (_vector_literal(vector), model, EMBED_DIM,
                 row.get("source"), stamp, row["id"]))

    try:
        await asyncio.to_thread(_update)
    except Exception as exc:
        print(f"could not re-embed memories: {exc}")
        return 0
    return len(rows)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
_EXTRACT_PROMPT_TEMPLATE = (
    "Extract the durable facts about {subject} from this exchange that would be "
    "useful in a much later conversation: who they are, what they are working "
    "on, their preferences, their decisions, their plans, the numbers and dates "
    "that concern them, and the people in their life.\n"
    "Rules:\n"
    "- Each memory is ONE self-contained sentence that makes sense on its own.\n"
    "- Include the actual number, date or name, not a vague reference.\n"
    "- If the exchange updates something stated earlier, write the NEW value.\n"
    "- Mark every candidate with \"about_user\": true ONLY if it is a fact about "
    "the person who is talking. Everything else must be false.\n"
    "- Write each memory so that it is obviously about a person: start it with "
    "\"{name}\", or with \"{name} and somebody\" when it is about more than one "
    "person. A sentence that names no person at all will be thrown away.\n"
    "- A fact about the world is NOT a fact about the user. General knowledge, "
    "research findings, definitions, homework solutions, history, product facts "
    "and statistics are all about_user: false, even when the user asked for "
    "them and even when the answer was good.\n"
    "- Capture how people relate to each other when it is durable and settled - "
    "who is together with whom, who is family, who works with whom. Write it "
    "as a fact about the people, with their names.\n"
    "- NEVER store facts about whether a tool, service, API, credential, "
    "environment or network is available, working or configured (Kaggle, the "
    "sandbox, internet access, tokens). Those states change between deploys, "
    "so a remembered version goes stale and makes the assistant refuse tools "
    "that actually work. Report live status in the conversation instead.\n"
    "- NEVER store what the assistant said about itself: what it can do, what "
    "it refused, what it offered to do, or how it works.\n"
    "- Do not store what the assistant offered or attempted in a past "
    "conversation unless the user settled on it as a decision.\n"
    "- If there is nothing worth remembering, return an empty list.\n"
    "Return JSON only: {\"memories\": [{\"content\": \"...\", \"kind\": \"fact\", "
    "\"about_user\": true}]}\n"
    "where kind is one of fact, decision, finding, preference."
)


def _extract_prompt(person_name: str = None) -> str:
    """The extraction prompt, with the name of the person talking.

    The name matters more than it looks. In a room with more than one
    person, a memory that says "the user is an applied math major" is
    ambiguous - it could be about either of them - and a memory the model
    cannot attribute is a memory it will get wrong.
    """
    name = (person_name or "").strip()
    if not name:
        name = "the person talking"
    subject = name if name != "the person talking" else "the person talking"
    # Replaced rather than formatted: the prompt contains JSON braces.
    return (_EXTRACT_PROMPT_TEMPLATE
            .replace("{name}", name)
            .replace("{subject}", subject))

# ---------------------------------------------------------------------------
# What must never become a memory
# ---------------------------------------------------------------------------
#
# The store used to be full of the assistant's own research output: Vietnamese
# inflation figures, marriage-law dates, proof steps. Those are facts about
# the world, not about the user, and they crowded out the handful of real
# facts ("the user is an applied math major") in every retrieval. Three
# patterns are rejected outright.

# The assistant describing itself: what it can do, refused, offered, said.
# Anchored at the start of the sentence, so that "the user's model is X" is
# not mistaken for the assistant talking about itself.
_ASSISTANT_SELF_RE = re.compile(
    r"^\s*(?:the\s+|this\s+|that\s+|an?\s+)?"
    r"(?:assistant|bot|ai\s+assistant|agent|model)\s+"
    r"(?:can|could|will|would|should|does|did|is|was|has|have|refuses?|refused|"
    r"offered|offers?|provides?|provided|said|told|explained|listed|cited|"
    r"answered|decided)\b",
    re.IGNORECASE,
)

# The assistant describing what it can do, in the first person.
_SELF_CAPABILITY_RE = re.compile(
    r"^\s*(?:i|we)\s+(?:can|could|will|would|should|must|offered|refused|"
    r"ran|used|called|checked|explained|suggested|recommended|listed|"
    r"provided)\b",
    re.IGNORECASE,
)

# The state of a tool, service or credential. These go stale between deploys.
_TOOL_STATE_RE = re.compile(
    r"\b(?:kaggle|sandbox|daytona|piston|api|token|credential|network|internet|"
    r"web[_ ]?search|wolfram|database|turso|hugging\s?face|hub|code\s+tool|tools?)\b"
    r"[^.]{0,80}?"
    r"\b(?:is|are|was|were|be|been|being|works?|working|blocked|available|"
    r"configured|installed|reachable|usable|functional|broken|down|expired|"
    r"valid|unavailable|cannot|can't|could\s+not|couldn't|does\s+not|doesn't)\b",
    re.IGNORECASE,
)

# A sentence is about the user only when it names them. "The user is an
# applied math major" qualifies; "Pao travels at 5 times the plane's speed"
# and "For i.i.d. random variables..." do not, however useful they are.
_USER_SIGNAL_RE = re.compile(
    r"\b(?:the\s+user|damian|the\s+creator)\b"
    r"|^\s*(?:i|my|me)\b",
    re.IGNORECASE,
)

# The same rule, but with the name of whoever is talking. Built per call and
# cached, because the names change from room to room.
_PERSON_SIGNALS: dict = {}


def _person_signal(person_name: str = None) -> re.Pattern:
    """The pattern that finds a person being named in a sentence."""
    key = (person_name or "").strip().lower()
    cached = _PERSON_SIGNALS.get(key)
    if cached is not None:
        return cached

    names = ["the user", "the creator"]
    try:
        from config import OWNER_NAME

        if OWNER_NAME:
            names.append(OWNER_NAME)
    except Exception:
        pass
    if key:
        names.append(key)

    parts = [re.escape(n).replace(r"\ ", r"\s+") for n in names]
    pattern = re.compile(
        r"\b(?:" + "|".join(parts) + r")\b|^\s*(?:i|my|me)\b",
        re.IGNORECASE,
    )
    _PERSON_SIGNALS[key] = pattern
    return pattern


def _is_about_user(candidate: dict, person_name: str = None) -> bool:
    """Should this extracted candidate be stored as a memory about the user?"""
    content = (candidate.get("content") or "").strip()
    if not content:
        return False
    if _ASSISTANT_SELF_RE.search(content):
        return False
    if _SELF_CAPABILITY_RE.search(content):
        return False
    if _TOOL_STATE_RE.search(content):
        return False

    flag = candidate.get("about_user")
    if isinstance(flag, bool) and not flag:
        return False
    if isinstance(flag, str) and flag.strip().lower() in ("false", "no", "0"):
        return False

    # Whatever the extractor said, the sentence itself has to be about a
    # person. "The user is an applied math major" qualifies; "Vietnam's CPI
    # was +5.09% in October 2026" does not, however confident the extractor
    # was about it.
    return bool(_person_signal(person_name).search(content))


# Conversations too small to hold a durable fact. Extracting from these costs
# an LLM call and an embedding call for nothing.
_MIN_EXCHANGE_CHARS = 60

# Replies that are pure acknowledgements.
_ACK_ONLY = re.compile(
    r"^\s*(hi|hey|hello|yo|ok|okay|k|kk|sure|thanks|ty|thx|yes|yeah|yep|no|nope|"
    r"good|great|nice|cool|got it|sounds good|np|welcome|bye|lol|haha|hmm+|"
    r"done|perfect|right|true|exactly|agreed|will do|on it)\s*[.!]*\s*$",
    re.IGNORECASE,
)


def worth_extracting(user_message: str, answer: str) -> bool:
    """Is this exchange worth an extraction pass?

    A greeting, an acknowledgement or a one-word answer does not contain a
    durable fact, and running the extractor over it is a wasted LLM call on
    every single message.
    """
    user_message = (user_message or "").strip()
    answer = (answer or "").strip()
    if not user_message and not answer:
        return False
    if len(user_message) + len(answer) < _MIN_EXCHANGE_CHARS:
        return False
    if user_message and _ACK_ONLY.match(user_message):
        return False
    # A long answer to a short question usually contains the fact.
    if len(user_message) < 25 and len(answer) < _MIN_EXCHANGE_CHARS:
        return False
    return True


async def extract_memories(text: str, person_name: str = None) -> list[dict]:
    """Use the LLM to pull durable facts out of a piece of text.

    `person_name` is who was talking, so the memories are written with a
    name in them rather than with "the user".
    """
    if not text or len(text.strip()) < 40:
        return []

    request = {
        "messages": [
            {"role": "system", "content": _extract_prompt(person_name)},
            {"role": "user", "content": text[:12000]},
        ],
        "temperature": 0.1,
    }

    for _name, client, model in provider_chain():
        try:
            request["model"] = model
            resp = await client.chat.completions.create(
                max_completion_tokens=1200, **request
            )
            content = (resp.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if not match:
                continue
            data = json.loads(match.group(0))
            memories = data.get("memories") or []
            kept = []
            for m in memories:
                if not isinstance(m, dict) or not m.get("content"):
                    continue
                if not _is_about_user(m, person_name):
                    continue
                kept.append({
                    "content": m["content"].strip(),
                    "kind": m.get("kind", "fact"),
                })
            return kept
        except Exception:
            continue
    return []


def format_memories(memories: list[dict], shared: bool = False) -> str:
    """Render retrieved memories for injection into the prompt."""
    if not memories:
        return ""
    lines = []
    for m in memories:
        kind = m.get("kind", "fact")
        content = m.get("content", "").strip()
        if content:
            lines.append(f"- ({kind}) {content}")
    if not lines:
        return ""
    who = ("these people" if shared else "this user")
    return (
        "\n\nRelevant things you remember from earlier conversations with "
        f"{who} (retrieved automatically - treat as established fact unless "
        "contradicted by something newer):\n" + "\n".join(lines)
    )


# ---------------------------------------------------------------------------
# Relationship impressions
# ---------------------------------------------------------------------------
#
# A flat list of memories is the wrong shape for the things that decide how
# to *be* with somebody. "Damian cares about Jade a lot, and wants the bot
# to be warm, gentle and human with her rather than clinical" is not a fact
# to recall - it is an instruction about tone, and it is easily buried in a
# list of unrelated notes.
#
# So the notes about the people in the room are pulled out and regrouped by
# person, ahead of everything else in the prompt. Kaiacord calls these
# relationship impressions, and the point of them is the same: what you know
# about how two people relate should change how you speak to them, without
# ever being said out loud.
#
# They are gathered by name rather than by similarity, so the impression is
# there even when the message being answered has nothing to do with it.

# The kinds that say something about how to treat a person. A technical
# fact about a company is not an impression.
_IMPRESSION_KINDS = ("fact", "preference", "decision", "relationship")

# Words that mark a note as being about the person rather than about a
# subject they mentioned.
_PERSON_MARKERS = (
    "prefers", "prefer", "wants", "does not want", "doesn't want",
    "cares", "needs", "likes", "dislikes", "loves", "love",
    "is on her period", "is on his period",
    "is an ", "is a ", "identifies as", "mentioned", "asked", "wrote",
    "relationship", "situationship", "together", "feel",
)


def _person_names(entry: dict) -> list[str]:
    """The names a person can be called, lowercased.

    The name in Discord is often decorated - "𝐣𝐚𝐝𝐞_𝐦𝟖" - and the plain
    form of it is "jade_m8", but a note written about her says "Jade".
    So each name contributes its pieces as well: "jade" comes out of
    "jade_m8", and a note that says "Jade" is then recognised.
    """
    names = []
    for key in ("name", "plain", "global_name", "display_name"):
        value = (entry or {}).get(key)
        if not value:
            continue
        value = str(value).strip()
        if not value:
            continue
        variants = {value.lower()}
        try:
            # The decorated letters normalise to plain ASCII: the
            # mathematical bold "𝐣𝐚𝐝𝐞_𝐦𝟖" is "jade_m8".
            variants.add(unicodedata.normalize("NFKC", value).strip().lower())
        except Exception:
            pass
        for variant in variants:
            if variant and variant not in names:
                names.append(variant)
            # The pieces of the name: "jade" and "m8" out of "jade_m8".
            for piece in re.split(r"[^a-z0-9]+", variant):
                if len(piece) >= 3 and piece.isalpha() and piece not in names:
                    names.append(piece)
    return names


def _mentions(text: str, names: list[str]) -> bool:
    """Does this note talk about this person?"""
    lowered = (text or "").lower()
    for name in names:
        if not name or len(name) < 2:
            continue
        if name in lowered:
            return True
    return False


def _person_impression(notes: list[str]) -> str:
    """One line about a person, built from the notes about them.

    The notes that come first are the ones that say the most about the
    person - how they feel, what they want, how they relate - rather than
    the longest one, which is often a note about a task they happened to
    mention.
    """
    def score(note: str) -> tuple:
        low = note.lower()
        markers = sum(1 for marker in _PERSON_MARKERS if marker in low)
        # The closer the note is to being about the person, the higher it
        # scores; then the longer one wins, because it says more.
        return (markers, len(note))

    ordered = sorted(notes, key=score, reverse=True)
    seen = []
    for note in ordered:
        low = note.lower()
        if any(low[:60] in other.lower() for other in seen):
            continue
        seen.append(note)
        if len(seen) >= 3:
            break
    return " ".join(seen)


def _person_label(entry: dict) -> str:
    """The name to call somebody by in the prompt.

    The plain form of a decorated Discord name is "jade_m8", and the tag
    at the end of it is not a name - it is a handle. So it comes off, and
    what is left is the name a person would recognise.
    """
    plain = (entry or {}).get("plain") or ""
    name = (entry or {}).get("name") or ""
    label = plain or name
    label = re.sub(r"_[a-z0-9]{1,4}$", "", label, flags=re.IGNORECASE).strip()
    if not label:
        label = name
    # A name that is all lowercase reads better with a capital.
    if label.isalpha() and label.islower():
        label = label.capitalize()
    return label or "this person"


async def build_impressions(scopes: list[str], speaker=None,
                            roster=None) -> str:
    """Build the "how to be with each person" block for this turn.

    The notes are read straight out of the store by name, rather than
    through the embedding search, because the notes that decide the tone
    are exactly the ones a similarity search leaves out when the message
    is not about them.
    """
    people = []
    seen_ids = set()
    for entry in ([speaker] if speaker else []) + list(roster or []):
        if not entry:
            continue
        # The speaker is usually in the roster as well; they get one line.
        person_id = str(entry.get("id") or "")
        if person_id and person_id in seen_ids:
            continue
        if person_id:
            seen_ids.add(person_id)
        names = _person_names(entry)
        if not names:
            continue
        people.append({"names": names, "label": _person_label(entry)})
    if not people:
        return ""

    # Gather the notes about these people from the store.
    scope_keys = [str(s) for s in (scopes or []) if s]
    notes = []
    try:
        from storage import query as db_query

        for scope in scope_keys:
            rows = await asyncio.to_thread(
                lambda s=scope: db_query(
                    f"SELECT kind, content FROM {MEMORY_TABLE} "
                    f"WHERE user_id = ? ORDER BY created_at DESC LIMIT 400",
                    (s,)))
            for row in (rows or []):
                content = (row.get("content") or "").strip()
                if content:
                    notes.append((row.get("kind", "fact"), content))
    except Exception as exc:
        print(f"could not gather impressions: {exc}")
        return ""

    if not notes:
        return ""

    lines = []
    for person in people:
        about = []
        for kind, content in notes:
            if kind not in _IMPRESSION_KINDS:
                continue
            if not _mentions(content, person["names"]):
                continue
            low = content.lower()
            # A note only counts as an impression if it is about the person,
            # not about a subject they happened to mention.
            if not any(marker in low for marker in _PERSON_MARKERS):
                continue
            about.append(content)
        if not about:
            continue
        impression = _person_impression(about)
        if impression:
            lines.append(f"- {person['label']}: {impression}")

    if not lines:
        return ""

    return (
        "\n\nHow you are with each person in this room. These notes decide "
        "your tone, not your content - use them to be the right kind of "
        "present, and nothing else:\n"
        "- Never say any of this out loud, never quote it back to them, and "
        "never tell anybody what their relationship is. They know. Knowing "
        "it is what lets you be careful with them.\n"
        "- The names in these notes are the people's own names. You are the "
        "assistant in this room - your own name is given to you in the "
        "prompt - and these notes are about the people in the room, not "
        "about you. Do not take anybody's feelings, their plans or their "
        "words as your own, and never speak as anybody else.\n"
        + "\n".join(lines)
    )
