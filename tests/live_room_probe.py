"""A live turn with the whole room in it.

Does the model take a 32k-token context, and does it actually stay
quiet when the message is not for it?

    python live_room_probe.py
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

MODEL = "1569657875368902666"
DAMIAN = "1499211380052721684"

ROSTER = [{"id": DAMIAN, "name": "Lain", "plain": "Lain"},
          {"id": "909453181916938301", "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
           "plain": "jade_m8"}]


async def build():
    scopes = [DAMIAN, f"channel:{MODEL}"]
    room = await db_get_history_all([f"channel:{MODEL}"])
    others = await db_get_history_multi([DAMIAN], limit=120)
    history = room + list(others)
    history.sort(key=lambda row: str(row.get("created_at") or ""))
    history = sanitize_history(strip_tool_rows(history))

    system = build_system_prompt(
        {}, "", shared=True,
        speaker=ROSTER[1], roster=ROSTER,
        bot_name="Lain", bot_aliases=("lain2",))
    messages = [{"role": "system", "content": system}]
    messages.extend(history_to_messages(history))
    messages.append({"role": "system", "content": turn_note()})
    return messages


async def ask(client, model, messages, text, label):
    ask_messages = messages + [{"role": "user", "content": text}]
    size = sum(message_size(m) for m in ask_messages)
    print(f"\n--- {label} ---")
    print(f"    context: {size} chars (~{size // 4} tokens)")
    started = time.time()
    try:
        answer = await complete(client, model, ask_messages, max_tokens=400,
                                 temperature=0.6)
    except Exception as exc:
        print(f"    FAILED: {type(exc).__name__}: {str(exc)[:400]}")
        return ""
    took = time.time() - started
    print(f"    {took:.1f}s")
    print(f"    answer: {(answer or '(nothing)')[:400]}")
    return answer or ""


async def main():
    from config import provider_chain

    messages = await build()
    chain = provider_chain()
    client, model, provider = chain[0][1], chain[0][2], chain[0][0]
    print(f"model: {model}")

    # A message that is not for the bot: Jade talking to Damian.
    quiet = await ask(client, model, messages,
                      "mệt quá đi, hôm nay học nhiều quá",
                      "a message that is not for the bot")

    # A message that is for the bot.
    reply = await ask(client, model, messages,
                      "lai ơi, hôm nay là thứ ba đúng không?",
                      "a message that is for the bot")

    print("\n" + "=" * 70)
    print(f"stayed quiet for the message that was not for it: "
          f"{'yes' if quiet.strip().upper().startswith('NO_REPLY') else 'NO'}")
    print(f"answered the message that was for it: "
          f"{'yes' if reply.strip() and not reply.strip().upper().startswith('NO_REPLY') else 'NO'}")
    print("=" * 70)


asyncio.run(main())
