"""The room's complaint, four ways, with the whole room in it.

On the 30th of November, at 00:55, somebody asked "lain, what does she
mad about". The bot searched the web and answered about the "pointer
pointer" site - and the answer WAS in the room: https://pointerpointer.com/
had been posted six hours earlier, 87% of the way into the room, where
the old 300-row window could not see it.

With the whole room in the context the bot no longer reaches for the
web, but it answered about the WRONG thing: it found an older thread
("i have to wait 10+ hours like usual", four hours before the link) and
said she was mad about being left waiting. And "whats that smirking" got
a dictionary definition, when the room was talking about a thing the
BOT had said.

The whole room is 38,000 tokens and the model has to know which part of
it is NOW, and that the room beats a dictionary. Four ways of giving it
that:

  1. the whole room, as it is - the baseline;
  2. plus a note saying which end of it is now;
  3. plus the rule that a question about the room is answered from the
     room;
  4. plus a FOCUS written by a separate model - the "chat context"
     model, the way Neuro-sama does it: a small model reads the room
     and says what is being talked about, and that is put in front of
     the answering model.

    python3 live_focus.py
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
from storage import db_get_history_multi  # noqa: E402
import storage  # noqa: E402

ROOM = "1569657875368902666"
DAMIAN = "1499211380052721684"

ROSTER = [{"id": DAMIAN, "name": "Lain", "plain": "Lain"},
          {"id": "909453181916938301", "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
           "plain": "jade_m8"}]

MOMENTS = [
    ("2026-11-30T00:55:42", "lain, what does she mad about",
     "the answer was in the room: the pointer site"),
    ("2026-11-30T01:08:37", "Did u read all my message",
     "it was never answered at all"),
    ("2026-11-30T01:19:02", "whats that smirking",
     "answered from a dictionary instead of the room"),
]

RECENCY_NOTE = (
    "The room above is the whole room, oldest first. The conversation "
    "RIGHT NOW is at the end of it - the last few messages. Read those "
    "last. Everything before them is background: it is there so you know "
    "the people, the running jokes and what has been going on, not "
    "because it is what is being talked about at this moment."
)

ROOM_RULE = (
    "If the question is about something in this room - what somebody "
    "said, what somebody posted, what somebody is angry about, what YOU "
    "said - then the answer is in the room above, and that is the answer "
    "you give. Do not define a word or explain a concept from general "
    "knowledge when the room is talking about one particular thing."
)

FOCUS_PROMPT = """You are reading a chat room to work out what is being talked about at this very moment.

Write two or three sentences and nothing else:
- what the conversation is about right now;
- who is talking to whom;
- what has just happened - especially anything that was posted and not answered, or asked and not answered.

Say what the people actually said. If somebody posted a link, say that they posted a link and what it is about if the room says so. Do not answer anything, do not guess what anybody feels, and do not mention that you are reading a chat."""


async def room_until(stamp):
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


async def write_focus(client, model, rows, provider):
    """The focus: what the room is talking about, written by its own model."""
    messages = [{"role": "system", "content": FOCUS_PROMPT}]
    for row in rows[-40:]:
        who = "the bot" if row.get("role") == "assistant" else "someone"
        messages.append({"role": "user",
                         "content": f"{who}: {row.get('content') or ''}"})
    try:
        text = await complete(client, model, messages, provider=provider,
                              thinking=False, max_tokens=400, temperature=0.3)
    except Exception as exc:
        print(f"    the focus model failed: {str(exc)[:150]}")
        return ""
    return (text or "").strip()


async def ask(client, model, provider, rows, question, note):
    system = build_system_prompt(
        {}, "", shared=True, speaker=ROSTER[1], roster=ROSTER,
        bot_name="Lain", bot_aliases=("lain2",))
    messages = [{"role": "system", "content": system}]
    messages.extend(history_to_messages(rows, show_names=True))
    if note:
        messages.insert(len(messages) - 1, {"role": "system", "content": note})
    messages.append({"role": "user", "content": question})
    size = sum(message_size(m) for m in messages)
    started = time.time()
    try:
        answer = await complete(client, model, messages, provider=provider,
                                thinking=False, max_tokens=400, temperature=0.6)
    except Exception as exc:
        return f"FAILED {str(exc)[:120]}", 0
    return (answer or "(nothing)"), time.time() - started


async def main():
    from config import provider_chain

    chain = provider_chain()
    client, model, provider = chain[0][1], chain[0][2], chain[0][0]
    print(f"the answering model: {provider}/{model}")
    print()

    for stamp, question, label in MOMENTS:
        print("=" * 74)
        print(f"--- {label} ---")
        print(f"    the message: {question!r}")
        room = await room_until(stamp)
        others = await db_get_history_multi([DAMIAN], limit=120)
        history = room + list(others)
        history.sort(key=lambda row: str(row.get("created_at") or ""))
        history = sanitize_history(strip_tool_rows(history))

        focus = await write_focus(client, model, history, provider)
        print(f"    the focus: {focus[:260]}")
        await asyncio.sleep(4)

        variants = (
            ("the whole room", ""),
            ("plus the recency note", RECENCY_NOTE),
            ("plus the recency note and the room rule",
             f"{RECENCY_NOTE}\n{ROOM_RULE}"),
            ("plus the focus", f"WHAT IS HAPPENING IN THE ROOM RIGHT NOW:\n"
                               f"{focus}\n{RECENCY_NOTE}\n{ROOM_RULE}"),
        )
        for name, note in variants:
            answer, took = await ask(client, model, provider, history,
                                     question, note)
            await asyncio.sleep(4)
            print(f"    [{name}] {took:.1f}s")
            print(f"        {answer[:320]}")
        print()


asyncio.run(main())
