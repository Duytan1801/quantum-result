"""Load an exported Supabase dump into the new database.

The export is a set of JSON files produced by draining the old Supabase
project before it was replaced (see storage.py for why). This tool reads
them and writes every row into the configured database - Turso in
production, a local SQLite file for a dry run - preserving the original
ids and normalising the timestamps into the one shape the bot reads.

Usage:

    # Dry run against a local file (nothing live is touched):
    DATABASE_PATH=/tmp/opencode/migrate-check.db \
        python migrate_to_turso.py /tmp/opencode/dbexport

    # Load the live hosted database:
    TURSO_DATABASE_URL=libsql://... TURSO_AUTH_TOKEN=... \
        python migrate_to_turso.py /tmp/opencode/dbexport

The dump directory is expected to contain:

    dump_chat_mode.json
    dump_user_facts.json
    dump_history_NN.json   (one or more pages)
    dump_memories_NN.json  (one or more pages)

It is idempotent: rows are inserted with INSERT OR REPLACE keyed on the
original id, so running it twice does not duplicate anything.
"""

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _stamp(value):
    """Normalise a timestamp into the one shape the bot reads.

    The Supabase rows arrive as ``2026-12-17 19:21:07.808953+00``; the
    catch-up writes ``...T...+00:00``. Both are accepted and leave as
    ``YYYY-MM-DD HH:MM:SS.ffffff+00`` so a string sort is a time sort.
    """
    from datetime import datetime, timezone

    if value is None:
        return datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S.%f") + "+00"
    text = str(value).strip()
    for candidate in (text,
                      text[:-1] + "+00:00" if text.endswith("Z") else text,
                      text[:-3] + ":00" if text.endswith("+00") else text,
                      text[:-3] + ":00" if text.endswith("-00") else text):
        try:
            dt = datetime.fromisoformat(candidate)
            break
        except ValueError:
            continue
    else:
        return text
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f") + "+00"


def _json_out(value):
    return None if value is None else json.dumps(value)


def main():
    dump_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/dbexport"
    if not os.path.isdir(dump_dir):
        print(f"dump directory not found: {dump_dir}")
        return 1

    from config import DATABASE_PATH, TURSO_AUTH_TOKEN, TURSO_DATABASE_URL
    import storage

    target = DATABASE_PATH or TURSO_DATABASE_URL
    print(f"target: {target or '(not set)'}")
    if not target:
        print("Set DATABASE_PATH (dry run) or TURSO_DATABASE_URL + "
              "TURSO_AUTH_TOKEN (live).")
        return 1

    # Point the store at the target and create the schema.
    if DATABASE_PATH:
        storage.use_database(f"file:{DATABASE_PATH}")
    else:
        storage.use_database(TURSO_DATABASE_URL, TURSO_AUTH_TOKEN)
    print("schema ready")

    counts = {}

    # --- chat_mode ---
    path = os.path.join(dump_dir, "dump_chat_mode.json")
    if os.path.exists(path):
        rows = json.load(open(path))
        stmts = [(
            "INSERT OR REPLACE INTO chat_mode "
            "(id, channel_id, enabled, created_at) VALUES (?, ?, ?, ?)",
            (r["id"], r["channel_id"],
             1 if r.get("enabled") else 0, _stamp(r.get("created_at"))))
            for r in rows]
        storage.execute_batch(stmts)
        counts["chat_mode"] = len(stmts)

    # --- user_facts ---
    path = os.path.join(dump_dir, "dump_user_facts.json")
    if os.path.exists(path):
        rows = json.load(open(path))
        stmts = [(
            "INSERT OR REPLACE INTO user_facts "
            "(id, user_id, fact_key, fact_value, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (r["id"], r["user_id"], r["fact_key"], r.get("fact_value"),
             _stamp(r.get("updated_at"))))
            for r in rows]
        storage.execute_batch(stmts)
        counts["user_facts"] = len(stmts)

    # --- conversation_history (paged) ---
    total = 0
    for path in sorted(glob.glob(os.path.join(dump_dir, "dump_history_*.json"))):
        rows = json.load(open(path))
        stmts = [(
            "INSERT OR REPLACE INTO conversation_history "
            "(id, user_id, role, content, created_at, tool_calls, "
            " tool_call_id, name) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (r["id"], r["user_id"], r.get("role"), r.get("content"),
             _stamp(r.get("created_at")), _json_out(r.get("tool_calls")),
             r.get("tool_call_id"), r.get("name")))
            for r in rows]
        storage.execute_batch(stmts)
        total += len(stmts)
    counts["conversation_history"] = total

    # --- memories (paged, embedding kept as text) ---
    total = 0
    for path in sorted(glob.glob(os.path.join(dump_dir, "dump_memories_*.json"))):
        rows = json.load(open(path))
        stmts = [(
            "INSERT OR REPLACE INTO memories "
            "(id, user_id, kind, content, embedding, embed_model, embed_dim, "
            " source, created_at, updated_at, last_used_at, use_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (r["id"], r["user_id"], r.get("kind") or "fact", r.get("content"),
             r.get("embedding"), r.get("embed_model"),
             r.get("embed_dim") or 2048, r.get("source"),
             _stamp(r.get("created_at")), _stamp(r.get("updated_at")),
             _stamp(r.get("last_used_at")) if r.get("last_used_at") else None,
             r.get("use_count") or 0))
            for r in rows]
        storage.execute_batch(stmts)
        total += len(stmts)
    counts["memories"] = total

    print("loaded:")
    for table, n in counts.items():
        print(f"  {table}: {n}")

    # Verify by reading back.
    print("verify:")
    for table in ("chat_mode", "user_facts", "conversation_history", "memories"):
        n = len(storage.query(f"SELECT id FROM {table}"))
        print(f"  {table}: {n} rows in the database")

    print("done")

    # libsql_client spawns a non-daemon thread; without closing it the
    # process finishes its work and then hangs on exit. Close so the
    # interpreter can shut down.
    try:
        storage._client.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
