"""Put the speaker's name back on the messages the room already has.

The room's record has 1,065 messages from people, and not one of them
carried the name of who said it. The bot's own lines were marked as the
bot's; everybody else was just "user".

That is why the whole room did not work. Asked "lain, what does she mad
about", the model could not tell that "she" was Jade - it was reading
1,065 anonymous messages. It answered about an older thread, or said it
did not know.

So the names go back on, from Discord's own history of the channel: the
room is pulled again, each message is matched to the row in the record
by what was said and when, and the row gets the name of the person who
said it.

    python3 backfill_names.py [dry]
"""

import json
import sys
from datetime import datetime, timezone

sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")

import storage  # noqa: E402
from people import plain_name  # noqa: E402

ROOM = "1569657875368902666"
PULL = "/tmp/opencode/room_full.json"

# How far apart a message in Discord and the row in the record may be and
# still be the same message. The row is written when the bot handles the
# message, so it is a moment later - a second or two, sometimes more if
# the bot was busy.
TOLERANCE = 600


def stamp(text):
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


def main():
    dry = "--dry" in sys.argv[1:]

    pull = json.load(open(PULL))
    print(f"the pull: {len(pull)} messages from Discord")

    # The people in it, by what they said and when.
    wanted = []
    for row in pull:
        if row.get("bot"):
            continue
        content = (row.get("content") or "").strip()
        when = stamp(row.get("timestamp"))
        if not content or when is None:
            continue
        wanted.append((when, content, plain_name(row.get("author") or ""),
                       row.get("author_id")))
    print(f"the human messages in it: {len(wanted)}")

    # The record.
    rows = []
    last = ""
    while True:
        query = (storage.supabase.table("conversation_history")
                 .select("id,role,content,name,created_at")
                 .eq("user_id", f"channel:{ROOM}")
                 .order("created_at"))
        if last:
            query = query.gt("created_at", last)
        page = query.limit(1000).execute().data
        if not page:
            break
        rows.extend(page)
        last = page[-1]["created_at"]
        if len(page) < 1000:
            break
    targets = [r for r in rows
               if r.get("role") == "user" and not r.get("name")]
    print(f"the record: {len(rows)} rows, {len(targets)} of them a person's "
          f"message with no name")
    print()

    # Match them: the same words, and close enough in time.
    by_content = {}
    for when, content, name, author_id in wanted:
        by_content.setdefault(content, []).append((when, name, author_id))

    updates = []
    unmatched = []
    for row in targets:
        content = (row.get("content") or "").strip()
        when = stamp(row.get("created_at"))
        candidates = by_content.get(content)
        if not candidates or when is None:
            unmatched.append(row)
            continue
        best = None
        best_gap = None
        for candidate_when, name, author_id in candidates:
            gap = abs((candidate_when - when).total_seconds())
            if gap <= TOLERANCE and (best_gap is None or gap < best_gap):
                best = (name, author_id)
                best_gap = gap
        if not best:
            unmatched.append(row)
            continue
        updates.append((row["id"], best[0]))

    print(f"matched: {len(updates)}")
    print(f"unmatched: {len(unmatched)}")
    if unmatched:
        print("  the first few:")
        for row in unmatched[:6]:
            print(f"    [{str(row.get('created_at'))[5:19]}] "
                  f"{(row.get('content') or '')[:60]}")
    print()

    names = {}
    for _, name in updates:
        names[name] = names.get(name, 0) + 1
    print("the names that go on:")
    for name, count in sorted(names.items(), key=lambda kv: -kv[1]):
        print(f"   {name!r}: {count}")
    print()

    if dry:
        print("dry run - nothing was written")
        return

    # Write them, a few at a time.
    written = 0
    for start in range(0, len(updates), 100):
        batch = updates[start:start + 100]
        payload = [{"id": row_id, "name": name} for row_id, name in batch]
        storage.supabase.table("conversation_history").upsert(payload).execute()
        written += len(batch)
        print(f"  written {written} of {len(updates)}")

    # Read back.
    check = (storage.supabase.table("conversation_history")
             .select("id,name", not_.is_("name", "null"))
             .eq("user_id", f"channel:{ROOM}")
             .eq("role", "user")
             .limit(2000).execute().data)
    print()
    print(f"the record now has {len(check)} person's messages with a name")


main()
