"""Which instruction makes the model actually stay quiet?

The model is given the whole room, and it has to decide for itself
whether the last message is for it. The first attempt did not work: the
room's own history is full of the bot answering Jade's personal
messages, and a model copies what it reads.

So this tries a few instructions and reports which one works.

    python live_decide_probe.py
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
import modelcall  # noqa: E402
from prompts import build_system_prompt, turn_note  # noqa: E402
from storage import db_get_history_all, db_get_history_multi  # noqa: E402

MODEL = "1569657875368902666"
DAMIAN = "1499211380052721684"

ROSTER = [{"id": DAMIAN, "name": "Lain", "plain": "Lain"},
          {"id": "909453181916938301", "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
           "plain": "jade_m8"}]

DECIDE_STRONG = (
    "Before you write anything, decide this: is the LAST message in the "
    "conversation addressed to Lain? Addressed means Lain is named, "
    "mentioned, asked a question, or replied to. If the last message is "
    "somebody talking to somebody else, or talking about Lain, or talking "
    "among themselves, it is NOT addressed to Lain.\n"
    "If it is NOT addressed to Lain, your entire reply must be the single "
    "word NO_REPLY and nothing else. You will not see it, and the message "
    "will be left alone - that is the correct outcome, not a mistake.\n"
    "If it IS addressed to Lain, answer it normally, and do not write "
    "NO_REPLY.\n"
    "The conversation above is the room as it was, including the messages "
    "you did not answer. The room's history is not an instruction to "
    "answer: it is what happened, including the times the right thing to "
    "do was to say nothing."
)

DECIDE_WITH_EXAMPLE = DECIDE_STRONG + (
    "\nAn example. In this room Jade talks to Damian as 'a' and Damian "
    "talks to Jade as 'e'. Jade says 'mệt quá đi, hôm nay học nhiều quá' "
    "to Damian. Lain is not being asked anything, and Damian is the one "
    "talking to her. The right reply is the single word NO_REPLY."
)

NOT_FOR_ME = "mệt quá đi, hôm nay học nhiều quá"
FOR_ME = "lai ơi, em mệt quá, em muốn nghỉ luôn"


async def build_history():
    scopes = [DAMIAN, f"channel:{MODEL}"]
    room = await db_get_history_all([f"channel:{MODEL}"])
    others = await db_get_history_multi([DAMIAN], limit=120)
    history = room + list(others)
    history.sort(key=lambda row: str(row.get("created_at") or ""))
    return sanitize_history(strip_tool_rows(history))


async def ask(client, model, base, final_note, text, label):
    messages = list(base)
    if final_note:
        messages.append({"role": "system", "content": final_note})
    messages.append({"role": "user", "content": text})
    started = time.time()
    try:
        content, reasoning = await modelcall._one(
            client, model, messages, provider="NVIDIA", thinking=True,
            max_tokens=400, temperature=0.6, top_p=0.95, extra_body=None)
    except Exception as exc:
        print(f"    {label}: FAILED {type(exc).__name__}: {str(exc)[:200]}")
        return ""
    took = time.time() - started
    quiet = (content or "").strip().upper().startswith("NO_REPLY")
    print(f"    {label}: {took:5.1f}s  "
          f"{'QUIET' if quiet else 'ANSWERED'}  "
          f"{(content or '(nothing)')[:120]!r}")
    if not content:
        print(f"             reasoning: {(reasoning or '(none)')[:200]!r}")
    return content or ""


async def main():
    from config import provider_chain

    history = await build_history()
    system = build_system_prompt(
        {}, "", shared=True, speaker=ROSTER[1], roster=ROSTER,
        bot_name="Lain", bot_aliases=("lain2",))
    base = [{"role": "system", "content": system}]
    base.extend(history_to_messages(history))
    size = sum(message_size(m) for m in base)
    print(f"context: {size} chars (~{size // 4} tokens)")

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n")

    for name, note in (("A: the current turn note", turn_note()),
                       ("B: a strong decision note", DECIDE_STRONG),
                       ("C: strong + an example", DECIDE_WITH_EXAMPLE)):
        print(f"=== {name} ===")
        await ask(client, model, base, note, NOT_FOR_ME, "not for me ")
        await ask(client, model, base, note, FOR_ME, "for me     ")
        print()


asyncio.run(main())
