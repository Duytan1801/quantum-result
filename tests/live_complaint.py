"""The room's complaint, replayed through the production path.

The room asked three things the bot got wrong:

  * "lain, what does she mad about" - the answer was a link the room
    had posted six hours earlier, 35% of the way into the room;
  * "Did u read all my message" - never answered at all, and then the
    bot stayed quiet for fifteen minutes;
  * "whats that smirking" - answered from a dictionary, when the room
    was talking about a thing the bot itself had said.

The room's record has been filled in from Discord's own history of the
channel, and every message now carries the name of who said it. Before
that, 72% of what had been said in the room was in no scope at all, and
not one message named its speaker - so "she" could not be resolved to
anybody.

This replays each moment exactly as it happened - the room as it was
then, the same way the bot builds it, with the same note the bot would
use - and asks the same question:

  * with the names, which is what the room is now;
  * without them, which is what it was.

The answer that matters: does it come from the room, or from the web,
and does it get the right thread?

    python3 live_complaint.py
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
DAMIAN = "1499211380052721684"

ROSTER = [{"id": DAMIAN, "name": "Lain", "plain": "Lain"},
          {"id": "909453181916938301", "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
           "plain": "jade_m8"}]

# The moments, as they happened: the time, what was said, who said it,
# what the room wanted, and whether the model is the one deciding.
#
# "lain, what does she mad about" names Lain, so the cheap scanner
# catches it and the bot answers without asking itself whether to. The
# other two do not name Lain, so they reach the deciding model, which
# may say NO_REPLY.
MOMENTS = [
    ("2026-11-30T00:55:38", "lain, what does she mad about", "Lain", False,
     "the answer was in the room: the pointer site Jade posted"),
    ("2026-11-30T01:08:37", "Did u read all my message", "jade_m8", True,
     "it was never answered at all"),
    ("2026-11-30T01:19:02", "whats that smirking", "Lain", True,
     "answered from a dictionary instead of the room"),
]


async def room_until(stamp):
    """The room as it was at that moment, and the whole of it."""
    rows = await storage.db_get_history_all([f"channel:{ROOM}"])
    return [r for r in rows if str(r.get("created_at") or "") < stamp]


async def ask(client, model, provider, rows, question, speaker, decides):
    """The production request, as close as it can be from outside."""
    history = sanitize_history(strip_tool_rows(rows))
    system = build_system_prompt(
        {}, "", shared=True, speaker=ROSTER[1], roster=ROSTER,
        bot_name="Lain", bot_aliases=("lain2",))
    messages = [{"role": "system", "content": system}]
    messages.extend(history_to_messages(history, show_names=True))
    content = f"{speaker}: {question}"
    messages.append({"role": "user", "content": content})
    messages.insert(len(messages) - 1, {
        "role": "system",
        "content": turn_note(decides, "", reply="")})
    size = sum(message_size(m) for m in messages)
    started = time.time()
    try:
        # The production allowance. The reasoning and the answer share
        # it, and with a 40,000-token room the reasoning is not short -
        # a smaller budget here answers nothing at all, and that is a
        # fault in the probe, not in the bot.
        answer = await complete(client, model, messages, provider=provider,
                                thinking=True, max_tokens=8192,
                                temperature=0.6)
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
        print(f"    the model decides whether to answer: {decides}")
        room = await room_until(stamp)

        for name, rows in (("with the names", room),
                           ("without the names",
                            [{**r, "name": None} for r in room])):
            answer, size, took = await ask(client, model, provider, rows,
                                            question, speaker, decides)
            await asyncio.sleep(4)
            quiet = is_silence(answer)
            print(f"    [{name}] {size // 4:,} tokens, {took:.1f}s")
            print(f"        {'(said nothing)' if quiet else answer[:420]}")
        print()


asyncio.run(main())
