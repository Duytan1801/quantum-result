"""The chat context model, with a room it can actually read.

Neuro-sama does not answer out of the conversation alone. A separate
model reads the chat and writes what is happening in it - who is
talking to whom, what was just said, what is being asked - and that is
put in front of the model that answers. It is the mechanism behind the
way the bot knows what the room is about.

It was measured once before, against the room the bot actually had, and
it was not worth the extra call: the room it was reading was missing
72% of what had been said in it, and every speaker in it was anonymous.
A context model cannot summarise a room that is not there.

The room is whole now, and everybody in it is named. So the mechanism
gets its proper measurement:

  1. the whole room, as it is;
  2. the whole room, plus a context written by a separate model - the
     chat context model, reading the same room.

and the question is whether the second one gets the right thread and
answers from the room.

    python3 live_context_model.py
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")

for line in open('/home/bandoc/Downloads/discord/groq-discord-bot/.env'):
    line = line.strip()
    if line and "=" in line and not line.startswith("#"):
        key, value = line.split("=", 1)
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))

from agent import is_silence  # noqa: E402
from context import (history_to_messages, message_size,  # noqa: E402
                     sanitize_history, strip_tool_rows)
from modelcall import complete  # noqa: E402
from prompts import build_system_prompt, turn_note  # noqa: E402
import storage  # noqa: E402

ROOM = "1569657875368902666"

ROSTER = [{"id": "1499211380052721684", "name": "Lain", "plain": "Lain"},
          {"id": "909453181916938301", "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
           "plain": "jade_m8"}]

# The moments, as they happened: the time, what was said, who said it,
# and whether the model is the one deciding.
MOMENTS = [
    ("2026-11-30T00:55:38", "lain, what does she mad about", "Lain", False,
     "the answer was in the room: the pointer site Jade posted"),
    ("2026-11-30T01:08:37", "Did u read all my message", "jade_m8", True,
     "never answered at all"),
    ("2026-11-30T01:19:02", "whats that smirking", "Lain", True,
     "answered from a dictionary instead of the room"),
]

# The chat context model. It reads the room and writes what is going on
# in it. It does not answer anything.
CONTEXT_PROMPT = """You are reading a chat room to work out what is happening in it at this very moment.

Write three or four sentences and nothing else:
- what the conversation is about right now;
- who is talking to whom, using the names as they appear;
- what has just happened - especially anything that was posted and not answered, or asked and not answered;
- what the last message in the room is asking for, and what in the room answers it.

The room is long. The most recent thing matters most: if an older thread and a newer thing both fit, say the newer one. Say what the people actually said - if somebody posted a link, say that they posted a link and what it is about if the room says so. Do not answer the question yourself, do not guess what anybody feels, and do not mention that you are reading a chat."""


async def room_until(stamp):
    rows = await storage.db_get_history_all([f"channel:{ROOM}"])
    return [r for r in rows if str(r.get("created_at") or "") < stamp]


async def write_context(client, model, provider, rows):
    """The chat context: what the room is doing, written by its own model."""
    rows = sanitize_history(strip_tool_rows(rows))
    messages = [{"role": "system", "content": CONTEXT_PROMPT}]
    for row in rows:
        who = row.get("name") or ("the bot" if row.get("role") == "assistant"
                                  else "someone")
        content = (row.get("content") or "").strip()
        if not content:
            continue
        messages.append({"role": "user", "content": f"{who}: {content}"})
    try:
        text = await complete(client, model, messages, provider=provider,
                              thinking=False, max_tokens=400, temperature=0.3)
    except Exception as exc:
        return f"(the context model failed: {str(exc)[:120]})"
    return (text or "").strip()


async def ask(client, model, provider, rows, question, speaker, decides, context):
    system = build_system_prompt(
        {}, "", shared=True, speaker=ROSTER[0], roster=ROSTER,
        bot_name="Lain", bot_aliases=("lain2",))
    # The room as the bot gives it: the tool machinery out, the
    # near-identical answers cleaned. A probe that skips this sends the
    # search results to the model as though they were conversation, and
    # measures ten times the room.
    rows = sanitize_history(strip_tool_rows(rows))
    messages = [{"role": "system", "content": system}]
    messages.extend(history_to_messages(rows, show_names=True))
    if context:
        messages.insert(len(messages) - 1, {
            "role": "system",
            "content": f"WHAT IS HAPPENING IN THIS ROOM RIGHT NOW:\n{context}"})
    messages.append({"role": "user", "content": f"{speaker}: {question}"})
    messages.insert(len(messages) - 1, {
        "role": "system", "content": turn_note(decides, "", reply="")})
    size = sum(message_size(m) for m in messages)
    started = time.time()
    try:
        answer = await complete(client, model, messages, provider=provider,
                                thinking=True, max_tokens=8192, temperature=0.6)
    except Exception as exc:
        return f"FAILED {type(exc).__name__}: {str(exc)[:150]}", size, 0
    return (answer or ""), size, time.time() - started


async def main():
    from config import provider_chain

    chain = provider_chain()
    client, model, provider = chain[0][1], chain[0][2], chain[0][0]
    print(f"the answering model: {provider}/{model}")
    print()

    for stamp, question, speaker, decides, label in MOMENTS:
        print("=" * 76)
        print(f"--- {label}")
        print(f"    {stamp}   {speaker}: {question!r}")
        room = await room_until(stamp)

        context = await write_context(client, model, provider, room)
        print(f"    the chat context model says:")
        print(f"        {context[:500]}")
        await asyncio.sleep(4)

        for name, note_context in (("the whole room", ""),
                                   ("with the chat context", context)):
            answer, size, took = await ask(client, model, provider, room,
                                            question, speaker, decides,
                                            note_context)
            await asyncio.sleep(4)
            quiet = is_silence(answer)
            print(f"    [{name}] {size // 4:,} tokens, {took:.1f}s")
            print(f"        {'(said nothing)' if quiet else answer[:500]}")
        print()


asyncio.run(main())
