"""Does the model decide better when the room has names on it?

The stored rows have no speaker: every human message is a bare "user"
row, so the model cannot tell Jade from Damian - and it cannot tell
whether a message was said to it or to the person next to it. It also
cannot tell that the bot is called Lain while a human in the room is
called Lain as well.

This builds the room as it actually is - every message with the name of
who said it - and measures the decision on real messages from the room:
messages that were for the bot, and messages that were for the other
person.

    python live_named_decide.py
"""

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")

for line in open('/home/bandoc/Downloads/discord/groq-discord-bot/.env'):
    line = line.strip()
    if line and "=" in line and not line.startswith("#"):
        k, v = line.split('=', 1)
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))

import modelcall  # noqa: E402
from prompts import build_system_prompt, decide_note  # noqa: E402

BOT_ID = "1569644550899630112"

ROSTER = [
    {"id": "1499211380052721684", "name": "Lain", "plain": "Lain"},
    {"id": "909453181916938301", "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
     "plain": "jade_m8"},
]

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


def load_room():
    messages = json.load(open("/tmp/opencode/model_discord.json"))
    return [m for m in messages if m["timestamp"] >= "2026-11-21T04:00"]


def build_transcript(messages, names=True):
    lines = []
    for m in messages:
        if m["bot"]:
            who = "Lain (you)"
        else:
            who = m["author"]
            if names:
                who = ("Jade" if m["author_id"] == "909453181916938301"
                       else "Damian")
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            continue
        lines.append(f"{who}: {content[:400]}")
    return "\n".join(lines)


async def ask(client, model, base, note, text, label):
    messages = list(base)
    messages.append({"role": "system", "content": note})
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
    print(f"    {label}: {took:5.1f}s  {'QUIET' if quiet else 'ANSWERED'}  "
          f"{(content or '(nothing)')[:130]!r}")
    return content or ""


async def main():
    from config import provider_chain

    room = load_room()
    transcript = build_transcript(room)
    print(f"the room: {len(room)} messages, {len(transcript)} chars "
          f"(~{len(transcript) // 4} tokens)\n")

    system = build_system_prompt(
        {}, "", shared=True, speaker=ROSTER[1], roster=ROSTER,
        bot_name="Lain", bot_aliases=("lain2",))
    base = [{"role": "system", "content": system},
            {"role": "user", "content":
             "The transcript of #model so far (every message, with who said "
             "it):\n\n" + transcript}]

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n")

    # Real messages from the room, not invented ones.
    NOT_FOR_ME = [
        ("Jade", "E ăn lúc 10h"),
        ("Jade", "Là brunch r đk"),
        ("Jade", "xong òy"),
        ("Jade", "hay á a, k cần lệnh luôn"),
    ]
    FOR_ME = [
        ("Jade", "lai ơi, hôm nay là thứ ba đúng không?"),
        ("Damian", "yo lain how can jade felt better in her period now pls help me im so noob"),
    ]

    note = decide_note() + "\n" + REGISTER + (
        "If the last message was not for you, the reply is NO_REPLY and "
        "nothing else.\n")

    print("=== messages that were for the other person ===")
    quiet = 0
    for who, text in NOT_FOR_ME:
        result = await ask(client, model, base, note, f"{who}: {text}", text[:40])
        if result.strip().upper().startswith("NO_REPLY"):
            quiet += 1
    print(f"\n=== messages that were for the bot ===")
    spoke = 0
    for who, text in FOR_ME:
        result = await ask(client, model, base, note, f"{who}: {text}", text[:40])
        if result.strip() and not result.strip().upper().startswith("NO_REPLY"):
            spoke += 1

    print(f"\nstayed quiet on the ones for the other person: "
          f"{quiet}/{len(NOT_FOR_ME)}")
    print(f"answered the ones for the bot: {spoke}/{len(FOR_ME)}")


asyncio.run(main())
