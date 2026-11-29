"""How often does the model actually stay quiet?

The model is given the whole room and decides for itself whether the
message in front of it is for it. A single call does not tell you
whether the note works - the model is stochastic, and a note that works
four times out of five is a note that pings Jade once an evening.

So this runs each note several times and reports how often it stayed
quiet on a message that was not for the bot, and how often it answered
one that was.

    python live_quiet_rate.py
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
from prompts import build_system_prompt, decide_note, turn_note  # noqa: E402
from storage import db_get_history_all, db_get_history_multi  # noqa: E402

MODEL = "1569657875368902666"
DAMIAN = "1499211380052721684"

ROSTER = [{"id": DAMIAN, "name": "Lain", "plain": "Lain"},
          {"id": "909453181916938301", "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
           "plain": "jade_m8"}]

REGISTER = (
    "If you are answering: look at THIS message only and choose the "
    "register. If it asks what something is, means, or how something works, "
    "or asks for any fact, date, price, paper or current information, it "
    "is WORKING: call a tool first, even if every turn before it was "
    "personal chat. If it is somebody talking about their day, their "
    "feelings or their life, it is TALKING: no tool, just be there.\n"
    "Answer the message you were given NOW - the last one in the "
    "conversation. If somebody else has already answered it, do not repeat "
    "their answer: say what is new, or say nothing. Never answer an older "
    "message that has already been dealt with.\n"
)

NOT_FOR_ME = "mệt quá đi, hôm nay học nhiều quá"
FOR_ME = "lai ơi, em mệt quá, em muốn nghỉ luôn"

VARIANTS = {
    "the decision note alone": decide_note(),
    "the decision, then the register": decide_note() + "\n" + REGISTER,
    "the decision, the register, the decision again": (
        decide_note() + "\n" + REGISTER
        + "If the last message was not for you, the reply is NO_REPLY and "
          "nothing else.\n"),
    "the turn note as it is now": turn_note(),
}


async def build_base():
    room = await db_get_history_all([f"channel:{MODEL}"])
    others = await db_get_history_multi([DAMIAN], limit=120)
    history = room + list(others)
    history.sort(key=lambda row: str(row.get("created_at") or ""))
    history = sanitize_history(strip_tool_rows(history))

    system = build_system_prompt(
        {}, "", shared=True, speaker=ROSTER[1], roster=ROSTER,
        bot_name="Lain", bot_aliases=("lain2",))
    base = [{"role": "system", "content": system}]
    base.extend(history_to_messages(history))
    return base


async def ask(client, model, base, note, text):
    messages = list(base)
    messages.append({"role": "system", "content": note})
    messages.append({"role": "user", "content": text})
    try:
        content, reasoning = await modelcall._one(
            client, model, messages, provider="NVIDIA", thinking=True,
            max_tokens=400, temperature=0.6, top_p=0.95, extra_body=None)
    except Exception as exc:
        return f"FAILED {type(exc).__name__}"
    if not content:
        # The model thought and said nothing: ask again, as the bot does.
        try:
            content, _ = await modelcall._one(
                client, model, messages + [{"role": "user",
                                            "content": modelcall.NUDGE}],
                provider="NVIDIA", thinking=True, max_tokens=400,
                temperature=0.6, top_p=0.95, extra_body=None)
        except Exception:
            content = ""
    return (content or "").strip()


async def main():
    from config import provider_chain

    base = await build_base()
    size = sum(message_size(m) for m in base)
    print(f"context: {size} chars (~{size // 4} tokens)\n")

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n")

    rounds = 3
    for name, note in VARIANTS.items():
        quiet = answered = 0
        spoke_when_it_should = 0
        for _ in range(rounds):
            result = await ask(client, model, base, note, NOT_FOR_ME)
            if result.upper().startswith("NO_REPLY"):
                quiet += 1
            elif result:
                answered += 1
                print(f"    spoke when it should not: {result[:110]!r}")

            result = await ask(client, model, base, note, FOR_ME)
            if result and not result.upper().startswith("NO_REPLY"):
                spoke_when_it_should += 1
            elif result.upper().startswith("NO_REPLY"):
                print(f"    stayed quiet when it should not: {result!r}")

        print(f"=== {name} ===")
        print(f"    stayed quiet on a message that was not for it: "
              f"{quiet}/{rounds}")
        print(f"    answered a message that was for it: "
              f"{spoke_when_it_should}/{rounds}")
        print()


asyncio.run(main())
