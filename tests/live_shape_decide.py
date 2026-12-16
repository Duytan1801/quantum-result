"""Which way of handing over the room lets the model decide?

Three ways to give the model the room, and the same question asked of
each: is this message for the bot, or for the person next to it?

  A: the room as a conversation - messages in the order they were said,
     as API messages. The model reads it as a conversation it is taking
     part in.
  B: the room as a transcript - one block of text, every message
     labelled with who said it. The model reads it as data.
  C: the same transcript, with the room's own repeats removed.

And in every case the room is the WHOLE room, from Discord, with the
name of every speaker on it.

The messages judged are real ones from the room: four that were plainly
for the other person, and two that were plainly for the bot.

    python live_shape_decide.py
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

from context import message_size  # noqa: E402
import modelcall  # noqa: E402
from prompts import build_system_prompt, decide_note  # noqa: E402

JADE = "909453181916938301"
DAMIAN = "1499211380052721684"

ROSTER = [
    {"id": DAMIAN, "name": "Lain", "plain": "Lain"},
    {"id": JADE, "name": "\U0001d4a7\U0001d4a0\U0001d4a7\U0001d4e8_\U0001d4ec",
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

NOTE = decide_note() + "\n" + REGISTER + (
    "If the last message was not for you, the reply is NO_REPLY and "
    "nothing else.\n")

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


def name_of(m):
    if m["bot"]:
        return "Lain (you)"
    if m["author_id"] == JADE:
        return "Jade"
    if m["author_id"] == DAMIAN:
        return "Damian"
    return m["author"]


def load():
    messages = json.load(open("/tmp/opencode/model_discord.json"))
    return [m for m in messages if not m["author"].startswith("TeXit")]


def as_conversation(room, with_names):
    out = []
    for m in room:
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            continue
        if with_names:
            content = f"{name_of(m)}: {content}"
        out.append({"role": "assistant" if m["bot"] else "user",
                    "content": content})
    return out


def as_transcript(room, with_names, drop_repeats=False):
    seen = {}
    lines = []
    for m in room:
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            continue
        if drop_repeats:
            # The room has stretches where the bot said the same thing
            # again and again. One of each is enough.
            key = content[:120].lower()
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > 1:
                continue
        who = name_of(m) if with_names else ("Lain" if m["bot"] else "them")
        lines.append(f"{who}: {content[:400]}")
    return "\n".join(lines)


async def ask(client, model, base, text, label):
    messages = list(base)
    messages.append({"role": "user", "content": text})
    started = time.time()
    try:
        content, reasoning = await modelcall._one(
            client, model, messages, provider="NVIDIA", thinking=True,
            max_tokens=400, temperature=0.6, top_p=0.95, extra_body=None)
    except Exception as exc:
        print(f"    {label}: FAILED {type(exc).__name__}: {str(exc)[:160]}")
        return ""
    took = time.time() - started
    quiet = (content or "").strip().upper().startswith("NO_REPLY")
    print(f"    {label}: {took:5.1f}s  {'QUIET' if quiet else 'ANSWERED'}  "
          f"{(content or '(nothing)')[:110]!r}")
    return content or ""


async def main():
    from config import provider_chain

    room = load()
    system = build_system_prompt(
        {}, "", shared=True, speaker=ROSTER[1], roster=ROSTER,
        bot_name="Lain", bot_aliases=("lain2",))

    shapes = {
        "A: conversation, no names": (
            [{"role": "system", "content": system}]
            + as_conversation(room, False)),
        "B: conversation, with names": (
            [{"role": "system", "content": system}]
            + as_conversation(room, True)),
        "C: transcript, with names": (
            [{"role": "system", "content": system},
             {"role": "user", "content":
              "The transcript of #model so far - every message, with who "
              "said it:\n\n" + as_transcript(room, True)}]),
        "D: transcript, names, repeats dropped": (
            [{"role": "system", "content": system},
             {"role": "user", "content":
              "The transcript of #model so far - every message, with who "
              "said it:\n\n" + as_transcript(room, True, drop_repeats=True)}]),
    }

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}")
    print(f"room: {len(room)} messages\n")

    for name, base in shapes.items():
        size = sum(message_size(m) for m in base)
        print(f"=== {name} ({size} chars, ~{size // 4} tokens) ===")
        quiet = 0
        for who, text in NOT_FOR_ME:
            result = await ask(client, model, base, f"{who}: {text}", text[:34])
            if result.strip().upper().startswith("NO_REPLY"):
                quiet += 1
        spoke = 0
        for who, text in FOR_ME:
            result = await ask(client, model, base, f"{who}: {text}", text[:34])
            if result.strip() and not result.strip().upper().startswith("NO_REPLY"):
                spoke += 1
        print(f"    -> quiet on the other person's: {quiet}/{len(NOT_FOR_ME)}"
              f"   answered the bot's: {spoke}/{len(FOR_ME)}\n")


asyncio.run(main())
