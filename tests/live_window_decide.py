"""What actually makes the decision work: the size, or the shape?

The first attempt failed - the whole room, as a transcript, with names on
every line - and the model answered all four messages that were meant for
the other person. The room as it was, from Discord, is 474k characters,
and the decision note is a paragraph at the top of it.

This measures the two dimensions separately:

  - the window: the whole room (4000 messages) or the part of it the
    bot has been recording (since Nov 21, 1871 messages);
  - the shape: the room as a conversation, or as a labelled transcript;
  - the bot's own messages: in full, or shortened.

And it checks that the API accepts a name on a user message, because
that is how the speaker would travel with the message.

    python live_window_decide.py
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


def as_transcript(room, bot_max=None):
    lines = []
    for m in room:
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            continue
        if m["bot"] and bot_max:
            content = content[:bot_max]
        lines.append(f"{name_of(m)}: {content[:400]}")
    return "\n".join(lines)


def as_conversation(room, bot_max=None, use_name_field=False):
    out = []
    for m in room:
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            continue
        if m["bot"] and bot_max:
            content = content[:bot_max]
        msg = {"role": "assistant" if m["bot"] else "user", "content": content}
        if use_name_field and not m["bot"]:
            msg["name"] = name_of(m)
        out.append(msg)
    return out


async def ask(client, model, base, text, label):
    messages = list(base)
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
          f"{(content or '(nothing)')[:100]!r}")
    return content or ""


async def main():
    from config import provider_chain

    all_messages = load()
    window = [m for m in all_messages if m["timestamp"] >= "2026-11-21T04:00"]

    system = build_system_prompt(
        {}, "", shared=True, speaker=ROSTER[1], roster=ROSTER,
        bot_name="Lain", bot_aliases=("lain2",))

    shapes = {}
    for wname, wroom in (("whole", all_messages), ("since-nov21", window)):
        shapes[f"{wname}, transcript"] = (
            [{"role": "system", "content": system},
             {"role": "user", "content":
              "The transcript of #model so far - every message, with who "
              "said it:\n\n" + as_transcript(wroom)}])
        shapes[f"{wname}, transcript, bot replies short"] = (
            [{"role": "system", "content": system},
             {"role": "user", "content":
              "The transcript of #model so far - every message, with who "
              "said it:\n\n" + as_transcript(wroom, bot_max=120)}])
        shapes[f"{wname}, conversation with names"] = (
            [{"role": "system", "content": system}]
            + as_conversation(wroom, bot_max=120))
        shapes[f"{wname}, conversation, name field"] = (
            [{"role": "system", "content": system}]
            + as_conversation(wroom, bot_max=120, use_name_field=True))

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}")
    print(f"room: {len(all_messages)} messages whole, {len(window)} since Nov 21\n")

    for name, base in shapes.items():
        size = sum(message_size(m) for m in base)
        print(f"=== {name} ({size} chars, ~{size // 4} tokens) ===")
        quiet = 0
        for who, text in NOT_FOR_ME:
            result = await ask(client, model, base, f"{who}: {text}", text[:30])
            if result.strip().upper().startswith("NO_REPLY"):
                quiet += 1
        spoke = 0
        for who, text in FOR_ME:
            result = await ask(client, model, base, f"{who}: {text}", text[:30])
            if result.strip() and not result.strip().upper().startswith("NO_REPLY"):
                spoke += 1
        print(f"    -> quiet on the other person's: {quiet}/{len(NOT_FOR_ME)}"
              f"   answered the bot's: {spoke}/{len(FOR_ME)}\n")


asyncio.run(main())
