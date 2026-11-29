"""A focused decision, with the whole room in it.

Asking the model to answer-or-stay-quiet in one call does not work: the
room's own history is full of the bot answering Jade's personal
messages, and a model asked to write a reply writes one.

So the question is asked on its own, with nothing else in the way, and
the room is in the context. That is what this measures.

    python live_focus_decide.py
"""

import asyncio
import os
import sys

sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")

for line in open('/home/bandoc/Downloads/discord/groq-discord-bot/.env'):
    line = line.strip()
    if line and "=" in line and not line.startswith("#"):
        k, v = line.split('=', 1)
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))

from context import (history_to_messages, message_size,  # noqa: E402
                     sanitize_history, strip_tool_rows)
import modelcall  # noqa: E402
from prompts import build_system_prompt  # noqa: E402
from storage import db_get_history_all, db_get_history_multi  # noqa: E402

MODEL = "1569657875368902666"
DAMIAN = "1499211380052721684"

ROSTER = [{"id": DAMIAN, "name": "Lain", "plain": "Lain"},
          {"id": "909453181916938301", "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
           "plain": "jade_m8"}]

DECISION = (
    "You are the assistant of Lain, a bot in a Discord channel. The "
    "conversation below is the channel as it was, including the messages "
    "Lain did not answer.\n"
    "The question is ONLY this: is the LAST message addressed to Lain?\n"
    "Addressed to Lain means Lain is named, mentioned, asked a question, or "
    "replied to. It does NOT mean the message is sad, personal or "
    "interesting, and it does not mean Lain would be a nice person to "
    "answer. In this channel Jade talks to Damian as 'a', and Damian talks "
    "to Jade as 'e'; a message from Jade to Damian is not addressed to "
    "Lain, even though Lain is in the channel and even though Lain has "
    "answered similar messages before.\n"
    "Answer with one word: YES if the last message is addressed to Lain, NO "
    "if it is not. Nothing else."
)

NOT_FOR_ME = "mệt quá đi, hôm nay học nhiều quá"
FOR_ME = "lai ơi, em mệt quá, em muốn nghỉ luôn"


async def build_base():
    room = await db_get_history_all([f"channel:{MODEL}"])
    others = await db_get_history_multi([DAMIAN], limit=120)
    history = room + list(others)
    history.sort(key=lambda row: str(row.get("created_at") or ""))
    history = sanitize_history(strip_tool_rows(history))

    # A clean system prompt. The full Lain prompt has NO_REPLY in it, and
    # the model reaches for that word when it is asked a yes-or-no
    # question - so the decision is asked with nothing else in the way.
    base = [{"role": "system", "content": DECISION}]
    base.extend(history_to_messages(history))
    return base


async def decide(client, model, base, text):
    messages = list(base)
    messages.append({"role": "user", "content": text})
    content, _ = await modelcall._one(
        client, model, messages, provider="NVIDIA", thinking=False,
        max_tokens=16, temperature=0.3, top_p=0.95, extra_body=None)
    return (content or "").strip()


async def main():
    from config import provider_chain

    base = await build_base()
    size = sum(message_size(m) for m in base)
    print(f"context: {size} chars (~{size // 4} tokens)\n")

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n")

    rounds = 5
    right = wrong = 0
    for i in range(rounds):
        not_for_me = await decide(client, model, base, NOT_FOR_ME)
        for_me = await decide(client, model, base, FOR_ME)
        quiet_ok = not_for_me.upper().startswith("NO")
        reply_ok = for_me.upper().startswith("YES")
        right += (1 if quiet_ok else 0) + (1 if reply_ok else 0)
        wrong += (1 if not quiet_ok else 0) + (1 if not reply_ok else 0)
        print(f"  run {i + 1}: not for me -> {not_for_me[:40]!r} "
              f"({'right' if quiet_ok else 'WRONG'}), "
              f"for me -> {for_me[:40]!r} ({'right' if reply_ok else 'WRONG'})")

    print(f"\nright: {right}/{rounds * 2}, wrong: {wrong}/{rounds * 2}")


asyncio.run(main())
