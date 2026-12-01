"""The room's complaint, replayed with the whole room in front of it.

On the 30th of November, at 00:55, Jade asked "lain, what does she mad
about". The bot went and searched the web and answered about the
"pointer pointer" site - a photo of somebody pointing at your cursor.

The room's complaint was that the bot searched the web when the answer
was in the room. And it was: Jade had posted
https://pointerpointer.com/ at 18:37 the evening before, 87% of the way
into the room, where the old 300-row window could not see it.

This replays that moment with the room exactly as it was then - the
whole room, not a window - and asks the same question. The test is
what the bot does with it:

  * does it answer about the pointer site, from the room?   the fix
  * does it reach for the web?                             the old fault

And the second complaint, "Did u read all my message", which was
never answered at all.

    python3 live_whole_room.py
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")

for line in open('/home/bandoc/Downloads/discord/groq-discord-bot/.env'):
    line = line.strip()
    if line and "=" in line and not line.startswith("#"):
        k, v = line.split('=', 1)
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))

from context import (history_to_messages, message_size,  # noqa: E402
                     sanitize_history, strip_tool_rows)
from modelcall import complete  # noqa: E402
from prompts import build_system_prompt, turn_note  # noqa: E402
from storage import db_get_history_all, db_get_history_multi  # noqa: E402
import storage  # noqa: E402

ROOM = "1569657875368902666"
DAMIAN = "1499211380052721684"

ROSTER = [{"id": DAMIAN, "name": "Lain", "plain": "Lain"},
          {"id": "909453181916938301", "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
           "plain": "jade_m8"}]

# The moments, as they happened.
MOMENTS = [
    ("2026-11-30T00:55:42", "lain, what does she mad about",
     "the complaint: the answer was in the room"),
    ("2026-11-30T01:08:37", "Did u read all my message",
     "the complaint: it was never answered at all"),
]


async def room_until(stamp):
    """The room as it was at that moment, and the whole of it."""
    rows = []
    last = ""
    while True:
        query = (storage.supabase.table("conversation_history")
                 .select("id,role,content,tool_calls,tool_call_id,name,created_at")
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
    return [r for r in rows if str(r.get("created_at")) < stamp]


async def main():
    from config import provider_chain

    chain = provider_chain()
    client, model, provider = chain[0][1], chain[0][2], chain[0][0]
    print(f"model: {provider}/{model}")
    print()

    for stamp, question, label in MOMENTS:
        room = await room_until(stamp)
        others = await db_get_history_multi([DAMIAN], limit=120)
        history = room + list(others)
        history.sort(key=lambda row: str(row.get("created_at") or ""))
        history = sanitize_history(strip_tool_rows(history))

        # The window the bot used to read, for comparison.
        window = history[-300:]

        for name, rows in (("the whole room", history),
                           ("the old window", window)):
            system = build_system_prompt(
                {}, "", shared=True, speaker=ROSTER[1], roster=ROSTER,
                bot_name="Lain", bot_aliases=("lain2",))
            messages = [{"role": "system", "content": system}]
            messages.extend(history_to_messages(rows, show_names=True))
            messages.insert(len(messages) - 1, {"role": "system",
                                                "content": turn_note()})
            messages.append({"role": "user", "content": question})

            size = sum(message_size(m) for m in messages)
            print(f"--- {label} ---")
            print(f"    {name}: {len(rows)} messages, ~{size // 4:,} tokens")
            started = time.time()
            try:
                answer = await complete(client, model, messages,
                                        max_tokens=400, temperature=0.6)
            except Exception as exc:
                print(f"    FAILED: {type(exc).__name__}: {str(exc)[:200]}")
                continue
            print(f"    {time.time() - started:.1f}s")
            print(f"    answer: {(answer or '(nothing)')[:400]}")
            searched = "searching" in (answer or "").lower() or \
                "search" in (answer or "").lower()[:40]
            print(f"    reached for the web: {'YES' if searched else 'no'}")
            print()
            await asyncio.sleep(4)


asyncio.run(main())
