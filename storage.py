"""Persistence: conversation history and remembered facts, on Turso.

NOTE: user_id is a text column, so a pattern match like ``user_id LIKE
'__%'`` treats ``_`` as a single-character wildcard and matches EVERY
user. Always filter with exact values, never a LIKE pattern over scopes.
(In SQL that was ``eq.``; here it is ``= ?``.)

Why Turso, and why not Supabase any more
-----------------------------------------
On 2026-12-19 the Supabase project's REST API started answering
``402 Payment Required`` to everything this bot sent it, and kept
answering it: the bot stayed online but stopped remembering - history
writes, facts, schedules, the proactive switch, all of it, silently
swallowed by callers that treat a database error as a quiet room.

The replacement had to be free in a way that cannot bill-block:

* **Render's free Postgres** expires 30 days after creation (+14 days'
  grace, then deletion). That is the same wall again, thirty days out.
* **Neon's free Postgres** is permanent and generous (1 GB, pgvector),
  but suspended compute after 100 CU-hours/month. This bot polls the
  database every 20 seconds (the schedule tick) and every 60 seconds
  (the proactive tick), so its compute would never scale to zero:
  ~180 CU-hours a month against a 100 quota, suspended mid-month until
  the reset. Same failure mode, different logo.
* **Turso** (libSQL/SQLite) free tier, verified on its pricing page
  2026-12-19: 5 GB storage, 500M rows read and 10M rows written a
  month, no credit card, no inactivity pause, no compute quota to burn
  by polling. This bot reads maybe a million rows a day on a busy day
  (the full-history read per turn is the big one) - two orders of
  magnitude inside the allowance.

Honesty requires one line here: Turso is now part of Supabase. The free
plan on that page is $0 with no card on file, so there is no payment
instrument to fail and no 402 to hand back, but the long-term risk is
the same corporate family. The SQL in this file is plain SQLite and
the client is behind the two helpers below (`query`/`execute`), so
moving to Cloudflare D1 later (5M reads/day, 5 GB, explicitly always
free) is a transport swap, not a rewrite.

The database is chosen by configuration (see config.py):

* ``TURSO_DATABASE_URL`` + ``TURSO_AUTH_TOKEN`` - the hosted database.
* ``DATABASE_PATH`` - a local SQLite file, for development and tests.
  A local file wins when both are set, so a test can never write the
  live record by accident.

Schema is created on first use (``CREATE TABLE IF NOT EXISTS``), so a
fresh database works as-is; `migrate_to_turso.py` loads an exported
Supabase dump into it.

Timestamps are stored as text in the shape the Supabase rows had -
``2026-12-17 19:21:07.808953+00`` - normalized on every write by
`_stamp`. That matters twice over: the rest of the bot sorts rows by
the string, which only orders correctly when every row has the same
shape, and the model reads the same shape it always read.
"""

import asyncio
import atexit
import json
import threading
import time
import uuid
from datetime import datetime, timezone

from config import DATABASE_PATH, HISTORY_ROWS, TURSO_AUTH_TOKEN, TURSO_DATABASE_URL

# ---------------------------------------------------------------------------
# The connection
# ---------------------------------------------------------------------------
#
# One sync client (libsql-client), every call made from a worker thread
# (asyncio.to_thread at each call site, as with the old REST client).
# Calls are serialized with a lock: the bot is one process talking to one
# database, a query is a few milliseconds, and one lock is cheaper than
# reasoning about which backends are thread-safe.

_lock = threading.RLock()
_client = None
_schema_ready = False


def _close_client_on_exit():
    """Stop the driver's background thread when the process exits.

    libsql-client spawns a non-daemon thread. Without closing the client
    the interpreter finishes all its work and then waits forever for that
    thread - every test, and the migration, would hang on exit. Closing
    it here stops the thread so the process can actually leave.
    """
    global _client
    client, _client = _client, None
    if client is not None:
        try:
            client.close()
        except Exception:
            pass


atexit.register(_close_client_on_exit)


def _create_client_daemonized(factory, **kwargs):
    """Create the driver's client with its threads forced to daemon.

    libsql-client spawns a non-daemon thread during client creation. A
    running thread's daemon flag cannot be changed afterwards (Python
    3.12 refuses), so the flag is set as each thread is *constructed*,
    before it starts. Without this the interpreter finishes all its work
    and then waits forever for that thread - the process hangs on exit
    (seen live: the migration, and every test in the suite). A daemon
    thread costs nothing here: it only manages the connection this
    process owns, and closing the client on exit ends it anyway.
    """
    orig_init = threading.Thread.__init__

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.daemon = True

    threading.Thread.__init__ = patched_init
    try:
        return factory(**kwargs)
    finally:
        threading.Thread.__init__ = orig_init


def _connect():
    global _client
    if _client is None:
        from libsql_client import create_client_sync

        if DATABASE_PATH:
            _client = _create_client_daemonized(
                create_client_sync, url=f"file:{DATABASE_PATH}")
        elif TURSO_DATABASE_URL:
            _client = _create_client_daemonized(
                create_client_sync,
                url=TURSO_DATABASE_URL,
                auth_token=TURSO_AUTH_TOKEN or None)
        else:  # config.py refuses to import in this state; belt and braces
            raise SystemExit(
                "No database configured: set TURSO_DATABASE_URL + "
                "TURSO_AUTH_TOKEN, or DATABASE_PATH for a local file.")
    return _client


def use_database(url: str, auth_token: str = ""):
    """Point the store at another database, and (re)create its schema.

    For tests, which get a scratch file, and for the migration, which
    targets the hosted database before the bot is redeployed onto it.
    """
    global _client, _schema_ready
    from libsql_client import create_client_sync

    with _lock:
        _client = _create_client_daemonized(
            create_client_sync, url=url, auth_token=auth_token or None)
        _schema_ready = False
        _ensure_schema()


_SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS chat_mode (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        channel_id TEXT NOT NULL UNIQUE,
        enabled INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS conversation_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        role TEXT,
        content TEXT,
        created_at TEXT,
        tool_calls TEXT,
        tool_call_id TEXT,
        name TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS conversation_user_created_idx "
    "ON conversation_history (user_id, created_at DESC, id DESC)",
    "CREATE INDEX IF NOT EXISTS conversation_user_id_idx "
    "ON conversation_history (user_id, id)",
    """
    CREATE TABLE IF NOT EXISTS user_facts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        fact_key TEXT NOT NULL,
        fact_value TEXT,
        updated_at TEXT NOT NULL,
        UNIQUE (user_id, fact_key)
    )
    """,
    "CREATE INDEX IF NOT EXISTS user_facts_user_idx "
    "ON user_facts (user_id)",
    """
    CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'fact',
        content TEXT NOT NULL,
        embedding TEXT,
        embed_model TEXT NOT NULL DEFAULT 'nvidia/nemotron-3.5-embed-1b',
        embed_dim INTEGER NOT NULL DEFAULT 2048,
        source TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        last_used_at TEXT,
        use_count INTEGER NOT NULL DEFAULT 0,
        UNIQUE (user_id, content)
    )
    """,
    "CREATE INDEX IF NOT EXISTS memories_user_idx ON memories (user_id)",
    "CREATE INDEX IF NOT EXISTS memories_user_model_idx "
    "ON memories (user_id, embed_model)",
    "CREATE INDEX IF NOT EXISTS memories_created_idx "
    "ON memories (user_id, created_at DESC)",
    # Feedback left in the room (`!feedback ...`). The boot script on
    # the owner's machine reads the pending ones and turns them into
    # the next improvement goal - see lain-feedback-check.sh in the
    # machine's home, not in this repo. Status moves
    # pending -> picked_up -> done, so the same note is never handed
    # to two mornings in a row.
    """
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        author TEXT,
        source TEXT,
        channel_id TEXT,
        text TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending'
    )
    """,
    "CREATE INDEX IF NOT EXISTS feedback_status_idx "
    "ON feedback (status, created_at)",
]


def _ensure_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    _connect().batch([(sql, []) for sql in _SCHEMA])
    _schema_ready = True


def query(sql: str, args=()) -> list[dict]:
    """Run a read and return the rows as dicts. Synchronous - call from a
    thread, which the async functions below already do."""
    with _lock:
        _ensure_schema()
        rs = _client.execute(sql, list(args))
        return [dict(zip(rs.columns, row)) for row in rs.rows]


def execute(sql: str, args=()) -> None:
    """Run one write. Synchronous - call from a thread."""
    with _lock:
        _ensure_schema()
        _client.execute(sql, list(args))


def execute_batch(statements) -> None:
    """Run many writes as one batch. `statements` is [(sql, args), ...]."""
    with _lock:
        _ensure_schema()
        _client.batch([(sql, list(args)) for sql, args in statements])


# ---------------------------------------------------------------------------
# Moments and JSON, the two shapes that differ between databases
# ---------------------------------------------------------------------------

def _stamp(when=None) -> str:
    """A moment, in the one shape every row is stored in.

    Accepts what callers actually pass: nothing (now), a number (seconds
    since the epoch), a datetime, an ISO string with a ``T`` and
    ``+00:00``, or a stored string with a space and ``+00`` - the last
    two because the record being migrated, and the catch-up that writes
    Discord's history back, arrive in those shapes. Everything leaves
    as ``YYYY-MM-DD HH:MM:SS.ffffff+00`` so a string sort is a time sort.
    """
    if when is None:
        dt = datetime.now(timezone.utc)
    elif isinstance(when, datetime):
        dt = when if when.tzinfo else when.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
    elif isinstance(when, (int, float)):
        dt = datetime.fromtimestamp(float(when), tz=timezone.utc)
    else:
        text = str(when).strip()
        parsed = None
        for candidate in (text,
                          text[:-1] + "+00:00" if text.endswith("Z") else text,
                          text[:-3] + ":00" if text.endswith("+00") else text,
                          text[:-3] + ":00" if text.endswith("-00") else text):
            try:
                parsed = datetime.fromisoformat(candidate)
                break
            except ValueError:
                continue
        if parsed is None:
            # Not a shape we recognise. Store it as given rather than
            # crash a turn over a timestamp - the row is still readable.
            return text
        dt = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f") + "+00"


def _json_out(value):
    """A JSON value as stored text (None stays None)."""
    return None if value is None else json.dumps(value)


def _json_in(value):
    """Stored text back into the value it was: a list, a dict, or None."""
    if value is None or not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def _history_rows(rows) -> list[dict]:
    """Rows as the bot reads them, tool_calls parsed back into a value."""
    out = []
    for row in rows or []:
        row = dict(row)
        if isinstance(row.get("tool_calls"), str):
            row["tool_calls"] = _json_in(row["tool_calls"])
        out.append(row)
    return out


def _in_clause(values) -> tuple[str, list]:
    """Placeholders for an IN list, and the values. Empty list never
    reaches SQL: every caller checks first, as the old client required
    (an empty ``in`` was a request nobody should make)."""
    marks = ",".join("?" for _ in values)
    return marks, list(values)


# ---------------------------------------------------------------------------
# Chat mode switches
# ---------------------------------------------------------------------------

async def db_is_chat_mode_enabled(channel_id: str) -> bool:
    """Check if chat mode is enabled for a channel."""
    def _fetch():
        rows = query(
            "SELECT enabled FROM chat_mode WHERE channel_id = ? LIMIT 1",
            (str(channel_id),))
        return bool(rows and rows[0].get("enabled"))
    return await asyncio.to_thread(_fetch)


async def db_set_chat_mode(channel_id: str, enabled: bool):
    """Enable or disable chat mode for a channel."""
    def _upsert():
        execute(
            "INSERT INTO chat_mode (channel_id, enabled, created_at) "
            "VALUES (?, ?, ?) "
            "ON CONFLICT(channel_id) DO UPDATE SET enabled = excluded.enabled",
            (str(channel_id), 1 if enabled else 0, _stamp()))
    await asyncio.to_thread(_upsert)


# The proactive switch is another row in the same table.
#
# chat_mode is already a per-channel settings table, and a second column
# would be a schema change for one switch. So the switch is a second row,
# keyed with a prefix that can never be a channel id. The prefix is
# filtered out everywhere the channel list is read, so a row here can
# never be mistaken for a room.
PROACTIVE_PREFIX = "proactive:"


async def db_set_proactive_mode(channel_id: str, enabled: bool):
    """Switch proactive talking on or off for a room."""
    def _upsert():
        execute(
            "INSERT INTO chat_mode (channel_id, enabled, created_at) "
            "VALUES (?, ?, ?) "
            "ON CONFLICT(channel_id) DO UPDATE SET enabled = excluded.enabled",
            (f"{PROACTIVE_PREFIX}{channel_id}", 1 if enabled else 0, _stamp()))
    await asyncio.to_thread(_upsert)


async def db_is_proactive_enabled(channel_id: str, default: bool = True) -> bool:
    """Is proactive talking switched on for this room?

    On unless somebody has turned it off. A row that cannot be read is
    an error, not an answer: the caller is told, so it can stay quiet
    rather than talk when it was told not to.
    """
    def _fetch():
        return query(
            "SELECT enabled FROM chat_mode WHERE channel_id = ? LIMIT 1",
            (f"{PROACTIVE_PREFIX}{channel_id}",))

    rows = await asyncio.to_thread(_fetch)
    if not rows:
        return default
    return bool(rows[0].get("enabled"))


async def db_list_chat_channels() -> list[str]:
    """The channels with chat mode switched on.

    The proactive tick looks at these: a channel with chat mode off is a
    channel where the bot stays quiet, and that is true whether or not
    anybody is talking to it.
    """
    def _fetch():
        return query(
            "SELECT channel_id FROM chat_mode WHERE enabled = 1")

    rows = await asyncio.to_thread(_fetch)
    return [str(r.get("channel_id")) for r in (rows or [])
            if r.get("channel_id")
            and not str(r.get("channel_id")).startswith(PROACTIVE_PREFIX)]


# ---------------------------------------------------------------------------
# Conversation history
# ---------------------------------------------------------------------------

_HISTORY_COLS = "role, content, tool_calls, tool_call_id, name, created_at"


async def db_get_history(user_id, limit=HISTORY_ROWS):
    """Fetch the most recent conversation rows for a user, oldest first."""
    def _fetch():
        return query(
            f"SELECT {_HISTORY_COLS} FROM conversation_history "
            f"WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT ?",
            (str(user_id), int(limit)))

    rows = await asyncio.to_thread(_fetch)
    return list(reversed(_history_rows(rows)))


async def db_get_history_multi(user_ids, limit=HISTORY_ROWS):
    """Fetch the most recent conversation rows across several scopes.

    A channel with more than one person uses two scopes: the person's own
    rows and the channel's shared rows. They are merged and sorted by time,
    so the bot reads one continuous thread rather than two half-histories.
    """
    ids = [str(u) for u in (user_ids or []) if u is not None]
    if not ids:
        return []
    if len(ids) == 1:
        return await db_get_history(ids[0], limit)

    def _fetch():
        marks, args = _in_clause(ids)
        return query(
            f"SELECT {_HISTORY_COLS} FROM conversation_history "
            f"WHERE user_id IN ({marks}) "
            f"ORDER BY created_at DESC, id DESC LIMIT ?",
            (*args, int(limit)))

    rows = await asyncio.to_thread(_fetch)
    return list(reversed(_history_rows(rows)))


async def db_get_history_all(user_ids, max_rows: int = 20000) -> list:
    """Every conversation row for these scopes, oldest first.

    The room is read whole. The old window - the last few hundred rows -
    meant the beginning of the room was invisible: the model could see
    what was said ten minutes ago and not what was said yesterday, and
    the people in the room were only visible in the part of the room the
    bot had already answered.

    The rows are paged by id, so a room with more rows than one read
    returns comes back in pieces. The id order is how the paging works -
    it is not the order the rows are given back in.

    The catch-up fills the room in from Discord's own history: a message
    that was said last Tuesday is written down on Wednesday, with its
    own time put back on it. So a row's id says when it was written and
    its created_at says when it was said, and those are not the same
    order any more. Sorted by id, the room the model reads comes out in
    the wrong order - the catch-up writes the middle of the room at the
    end, and the model is asked "what does she mad about" out of a
    conversation where the question comes before the thing it is about.

    So the paging is by id and the answer is sorted by time, which is
    the order the room happened in and the order the promise in the
    name of this function says.
    """
    ids = [str(u) for u in (user_ids or []) if u is not None]
    if not ids:
        return []

    rows: list[dict] = []
    last = 0
    marks, args = _in_clause(ids)

    while len(rows) < max_rows:
        page = min(1000, max_rows - len(rows))

        def _fetch(last_id=last, page_size=page):
            return query(
                "SELECT id, role, content, tool_calls, tool_call_id, name, "
                f"created_at FROM conversation_history "
                f"WHERE user_id IN ({marks}) AND id > ? "
                f"ORDER BY id LIMIT ?",
                (*args, int(last_id), int(page_size)))

        try:
            batch = await asyncio.to_thread(_fetch)
        except Exception:
            rows.sort(key=lambda row: str(row.get("created_at") or ""))
            return _history_rows(rows)

        if not batch:
            break
        rows.extend(batch)
        last = batch[-1]["id"]
        if len(batch) < page:
            break

    # The order the rows were said in, not the order they were written
    # down in. Two rows said in the same second keep the order they came
    # back in, which is stable enough for a conversation.
    rows.sort(key=lambda row: (str(row.get("created_at") or ""), row.get("id") or 0))
    return _history_rows(rows)


async def db_scope_has_rows(scope: str) -> bool:
    """Does this scope already have conversation rows stored under it?

    Used to work out whether a channel has been a room before. The tracker in
    memory only knows who has spoken since the bot started; after a restart
    it would think a busy channel was a private chat until somebody said
    something.
    """
    def _fetch():
        return query(
            "SELECT id FROM conversation_history WHERE user_id = ? LIMIT 1",
            (str(scope),))

    try:
        rows = await asyncio.to_thread(_fetch)
    except Exception:
        return False
    return bool(rows)


async def db_all_scopes() -> list[str]:
    """Every scope the bot has ever written to.

    A detached room reads the whole picture, so it needs to know every key
    the memory is stored under: one per person, one per room. The tables
    are read one column at a time, so this costs a few small queries
    rather than a scan of the conversation itself.
    """
    scopes: set[str] = set()

    for table in ("conversation_history", "memories", "user_facts"):
        def _fetch(table=table):
            rows = query(f"SELECT DISTINCT user_id FROM {table}")
            return {str(r["user_id"]) for r in rows if r.get("user_id")}

        try:
            scopes |= await asyncio.to_thread(_fetch)
        except Exception:
            # A table that is not there yet simply does not contribute
            # scopes.
            continue

    return sorted(scopes)


# ---------------------------------------------------------------------------
# Remembered facts
# ---------------------------------------------------------------------------

async def db_get_user_facts(user_id):
    """All remembered facts for a user, as a dict of key -> value."""
    def _fetch():
        return query(
            "SELECT fact_key, fact_value FROM user_facts WHERE user_id = ?",
            (str(user_id),))

    rows = await asyncio.to_thread(_fetch)
    return {r["fact_key"]: r["fact_value"] for r in rows}


async def db_get_user_facts_multi(user_ids) -> dict:
    """All remembered facts across several scopes, as key -> value."""
    ids = [str(u) for u in (user_ids or []) if u is not None]
    if not ids:
        return {}
    if len(ids) == 1:
        return await db_get_user_facts(ids[0])

    def _fetch():
        marks, args = _in_clause(ids)
        return query(
            f"SELECT fact_key, fact_value FROM user_facts "
            f"WHERE user_id IN ({marks})", args)

    rows = await asyncio.to_thread(_fetch)
    return {r["fact_key"]: r["fact_value"] for r in rows}


async def db_get_facts_by_scope(scopes) -> dict:
    """The facts of several scopes at once, as scope -> {key: value}.

    The flat version of this (db_get_user_facts_multi) throws the scope
    away, which is fine for the memory and useless for the schedules:
    every schedule has the same keys, so without the scope there is no
    way to tell whose "message" is whose.
    """
    ids = [str(s) for s in (scopes or []) if s is not None]
    if not ids:
        return {}

    def _fetch():
        marks, args = _in_clause(ids)
        rows = query(
            f"SELECT user_id, fact_key, fact_value FROM user_facts "
            f"WHERE user_id IN ({marks})", args)
        out: dict[str, dict] = {}
        for row in rows or []:
            scope = str(row.get("user_id") or "")
            if not scope:
                continue
            out.setdefault(scope, {})[row.get("fact_key")] = row.get("fact_value")
        return out

    return await asyncio.to_thread(_fetch)


async def db_get_fact(user_id, key):
    """Return a single stored fact value, or None if it does not exist."""
    facts = await db_get_user_facts(user_id)
    return facts.get(key)


async def db_set_fact(user_id, key, value):
    """Store (or overwrite) one remembered fact."""
    def _upsert():
        execute(
            "INSERT INTO user_facts (user_id, fact_key, fact_value, updated_at) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(user_id, fact_key) DO UPDATE SET "
            "fact_value = excluded.fact_value, updated_at = excluded.updated_at",
            (str(user_id), key, value, _stamp()))
    await asyncio.to_thread(_upsert)


async def db_delete_fact(user_id, key):
    """Forget one remembered fact."""
    def _delete():
        execute(
            "DELETE FROM user_facts WHERE user_id = ? AND fact_key = ?",
            (str(user_id), key))
    await asyncio.to_thread(_delete)


async def db_clear_room_model(channel_id: str):
    """Forget a room's chosen model, so the default chain is used again."""
    await db_delete_fact(f"{MODEL_SETTING_PREFIX}{channel_id}", "model")


# A room's chosen model lives in the facts table, under a scope that is
# never read into a prompt. The room's own scope is "channel:<id>", and
# this one is "setting:model:<id>", so a model id can never turn up as
# something the bot knows about the people.
MODEL_SETTING_PREFIX = "setting:model:"


async def db_set_room_model(channel_id: str, model: str):
    """Choose which model answers in this room."""
    await db_set_fact(f"{MODEL_SETTING_PREFIX}{channel_id}", "model", model)


async def db_get_room_model(channel_id: str) -> str:
    """The model chosen for this room, or "" for the default chain."""
    try:
        value = await db_get_fact(f"{MODEL_SETTING_PREFIX}{channel_id}", "model")
    except Exception:
        return ""
    return str(value or "")


# ---------------------------------------------------------------------------
# The bot's own state in a room
# ---------------------------------------------------------------------------
#
# What the bot has been doing in a room - when it last spoke on its own,
# how many of those lines nobody answered, which subjects it has already
# used, whether somebody has told it to be quiet - used to live in memory
# only. And memory does not survive a deploy.
#
# The bot is deployed whenever it is changed, and every deploy wiped the
# state. The bot came back with no memory of having spoken, so it spoke
# again: the log showed forty unprompted messages in two hours, all of
# them repeats, all of them caused by restarts rather than by anything
# the bot had decided.
#
# So the state is stored, the same way the schedules and the room's model
# are: in the facts table, under a scope of its own, in the settings
# namespace.
#
#     setting:proactive:<channel>   last_proactive, ignored, subjects, ...
#
# It is a setting, not a memory: it is never read into a prompt, so it
# cannot become something the model knows about the people.

PROACTIVE_STATE_PREFIX = "setting:proactive:"


def _proactive_scope(channel_id: str) -> str:
    return f"{PROACTIVE_STATE_PREFIX}{channel_id}"


async def db_get_proactive_state(channel_id: str) -> dict:
    """The bot's own record of what it has been doing in this room.

    Returns a dict of the stored fields. A room that has never been
    spoken in returns an empty dict, and a database that cannot be read
    returns one too - the caller then behaves as if the bot had never
    spoken, which is the safe direction: it will talk a little sooner
    rather than pretend it has already said everything.
    """
    scope = _proactive_scope(channel_id)
    try:
        facts = await db_get_facts_by_scope([scope])
    except Exception:
        return {}
    return {k: str(v) for k, v in (facts.get(scope) or {}).items()}


async def db_set_proactive_state(channel_id: str, fields: dict):
    """Store the bot's own state in this room.

    All the fields go up in one batch. They are written together
    because they are written often - the bot's own state changes every
    time somebody says something to it - and nine requests for one
    state is nine chances to be slow.
    """
    scope = _proactive_scope(channel_id)
    stamp = _stamp()
    rows = [(scope, str(key), "" if value is None else str(value), stamp)
            for key, value in (fields or {}).items()]
    if not rows:
        return

    def _upsert():
        execute_batch([
            ("INSERT INTO user_facts (user_id, fact_key, fact_value, updated_at) "
             "VALUES (?, ?, ?, ?) "
             "ON CONFLICT(user_id, fact_key) DO UPDATE SET "
             "fact_value = excluded.fact_value, "
             "updated_at = excluded.updated_at", row)
            for row in rows
        ])

    await asyncio.to_thread(_upsert)


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------
#
# A schedule is a message the bot sends at a time Damian chose. It lives
# in the facts table under a scope of its own, in the settings namespace:
#
#     setting:schedule:<id>   at, days, to, message, where, channel, ...
#
# The same trick the room's model uses. It is a setting, not a memory -
# it is never read into a prompt - so a private message does not become
# something the model knows and can repeat somewhere else. And it is
# keyed by its own id, so one schedule can be edited or deleted without
# touching the others.
#
# The list of schedules is itself a row - "setting:schedules" - rather
# than a pattern over the scopes. A scope pattern like
# "setting:schedule:%" would be read as a pattern and not as the prefix
# it looks like; the index is read with an exact match and the scopes
# are then fetched with "in", which is exact.

SCHEDULE_SETTING_PREFIX = "setting:schedule:"
SCHEDULE_INDEX_SCOPE = "setting:schedules"
SCHEDULE_INDEX_KEY = "ids"


def _schedule_id() -> str:
    """A new schedule id."""
    return "s" + uuid.uuid4().hex[:10]


async def _schedule_ids() -> list[str]:
    """The ids of every schedule that has been set."""
    try:
        value = await db_get_fact(SCHEDULE_INDEX_SCOPE, SCHEDULE_INDEX_KEY)
    except Exception:
        return []
    return [part for part in str(value or "").split(",") if part]


async def db_set_schedule(schedule_id: str, fields: dict):
    """Store a schedule, or change one."""
    scope = f"{SCHEDULE_SETTING_PREFIX}{schedule_id}"
    for key, value in (fields or {}).items():
        await db_set_fact(scope, key, "" if value is None else str(value))

    ids = await _schedule_ids()
    if schedule_id not in ids:
        ids.append(schedule_id)
        await db_set_fact(SCHEDULE_INDEX_SCOPE, SCHEDULE_INDEX_KEY,
                          ",".join(ids))


async def db_get_schedule(schedule_id: str) -> dict:
    """One schedule, as a dict of its fields."""
    try:
        facts = await db_get_user_facts(f"{SCHEDULE_SETTING_PREFIX}{schedule_id}")
    except Exception:
        return {}
    return {k: str(v) for k, v in (facts or {}).items()}


async def db_list_schedules() -> list[dict]:
    """Every schedule that has been set."""
    ids = await _schedule_ids()
    if not ids:
        return []

    scopes = [f"{SCHEDULE_SETTING_PREFIX}{schedule_id}" for schedule_id in ids]
    try:
        facts = await db_get_facts_by_scope(scopes)
    except Exception:
        return []

    out = []
    for schedule_id in ids:
        fields = facts.get(f"{SCHEDULE_SETTING_PREFIX}{schedule_id}") or {}
        if not fields:
            continue
        out.append({"id": schedule_id,
                    **{k: str(v) for k, v in fields.items()}})
    return out


async def db_delete_schedule(schedule_id: str):
    """Forget a schedule."""
    scope = f"{SCHEDULE_SETTING_PREFIX}{schedule_id}"
    try:
        facts = await db_get_user_facts(scope)
    except Exception:
        facts = {}
    for key in list(facts or {}):
        await db_delete_fact(scope, key)

    ids = await _schedule_ids()
    if schedule_id in ids:
        ids.remove(schedule_id)
        await db_set_fact(SCHEDULE_INDEX_SCOPE, SCHEDULE_INDEX_KEY,
                          ",".join(ids))


# ---------------------------------------------------------------------------
# Writing the record
# ---------------------------------------------------------------------------

def _insert_history(user_id, role, content, tool_calls=None, tool_call_id=None,
                    name=None, created_at=None):
    execute(
        "INSERT INTO conversation_history "
        "(user_id, role, content, created_at, tool_calls, tool_call_id, name) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (str(user_id), role, content, _stamp(created_at),
         _json_out(tool_calls), tool_call_id, name))


async def db_add_message(user_id, role, content, tool_calls=None, tool_call_id=None, name=None):
    """Append one row to the conversation history."""
    content = content or ""
    await asyncio.to_thread(
        _insert_history, user_id, role, content, tool_calls, tool_call_id, name)


async def db_add_message_at(user_id, role, content, tool_calls=None,
                            tool_call_id=None, name=None, created_at=None):
    """Append one row to the conversation history, at a given moment.

    A message that is written down after the fact - one the bot missed
    while it was away, and is now putting back from Discord's own history
    of the room - belongs at the time it was said, not at the time it was
    put back. Otherwise the room's record reads as though a conversation
    that happened over three days happened in one burst, and the model
    cannot tell what was said just now from what was said last week.
    """
    content = content or ""
    await asyncio.to_thread(
        _insert_history, user_id, role, content, tool_calls, tool_call_id,
        name, created_at)


async def db_patch_message(row_id, **fields):
    """Change some fields of one row that is already there.

    Used to repair a row: to put the speaker's name on a message whose
    name was thrown away, and to move it back to the moment it was said.
    """
    if not fields:
        return

    allowed = {}
    for key, value in fields.items():
        if key == "created_at":
            allowed[key] = _stamp(value)
        elif key == "tool_calls":
            allowed[key] = _json_out(value)
        elif key in ("role", "content", "tool_call_id", "name"):
            allowed[key] = value
    if not allowed:
        return

    def _patch():
        sets = ", ".join(f"{key} = ?" for key in allowed)
        execute(
            f"UPDATE conversation_history SET {sets} WHERE id = ?",
            (*allowed.values(), int(row_id)))

    await asyncio.to_thread(_patch)


async def db_delete_messages(row_ids):
    """Remove rows from the conversation history by id.

    Used to clear out a message that is written down twice - the room's
    record used to keep both the raw message and the same message with
    the bot's mention taken out of it, and a room with every message in
    it twice is a room the model reads as if everybody said everything
    twice.
    """
    ids = [int(i) for i in (row_ids or []) if str(i).isdigit()]
    if not ids:
        return

    def _delete():
        marks, args = _in_clause(ids)
        execute(
            f"DELETE FROM conversation_history WHERE id IN ({marks})", args)

    await asyncio.to_thread(_delete)


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------
#
# `!feedback <text>` in the room lands here, as a pending row. The boot
# script on the owner's machine (lain-feedback-check.sh, a systemd user
# service) reads the pending ones each morning and turns them into the
# day's improvement goal; with nothing pending it falls back to the
# standing goal - keep improving the detector, the mechanism that
# decides when to talk and when to stay silent. `!feedbacks` lists the
# pending ones in the room, so the person who left one can see it
# landed.

async def db_add_feedback(text: str, author: str = "", source: str = "discord",
                          channel_id: str = "") -> int:
    """Store one piece of feedback. Returns its id."""
    text = (text or "").strip()
    if not text:
        return 0

    def _insert():
        # RETURNING, not last_insert_rowid(): each statement goes out as
        # its own hrana call, so the connection-local last rowid is gone
        # by the time a second query asks for it.
        rows = query(
            "INSERT INTO feedback (created_at, author, source, channel_id, "
            "text, status) VALUES (?, ?, ?, ?, ?, 'pending') RETURNING id",
            (_stamp(), author or None, source or None,
             str(channel_id) if channel_id else None, text))
        return int(rows[0]["id"]) if rows else 0

    return await asyncio.to_thread(_insert)


async def db_list_feedback(status: str = "pending", limit: int = 20) -> list[dict]:
    """Feedback rows in one status, oldest first."""
    def _fetch():
        return query(
            "SELECT id, created_at, author, source, channel_id, text, status "
            "FROM feedback WHERE status = ? ORDER BY created_at, id LIMIT ?",
            (status, int(limit)))

    return await asyncio.to_thread(_fetch)


async def db_set_feedback_status(feedback_id, status: str):
    """Move one feedback row to a new status (picked_up, done, ...)."""
    def _update():
        execute("UPDATE feedback SET status = ? WHERE id = ?",
                (status, int(feedback_id)))

    await asyncio.to_thread(_update)
