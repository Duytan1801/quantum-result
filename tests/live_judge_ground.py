"""Ground truth from the room, and a judge measured against it.

The earlier probes picked their own examples, and a model asked to
judge is stochastic - so the numbers moved around. This builds the
answer key from the room's own record instead:

  - a message that opens with the bot's name (lain, lain2, lain-chan)
    was for the bot;
  - a message that the OTHER person picks up two messages later - and
    that does not name the bot - was for that person.

Then the judge is measured against that key, over a real sample, with
the room in the context and every line labelled with who said it.

    python live_judge_ground.py
"""

import asyncio
import json
import os
import re
import sys
import time

sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")

for line in open('/home/bandoc/Downloads/discord/groq-discord-bot/.env'):
    line = line.strip()
    if line and "=" in line and not line.startswith("#"):
        k, v = line.split('=', 1)
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))

import modelcall  # noqa: E402

JADE = "909453181916938301"
DAMIAN = "1499211380052721684"

# The names the bot answers to, and the names the two humans use for
# each other.
BOT_NAMES = ("lain2", "lain-chan", "lain", "lai")
_TO_HUMAN = ("a", "anh", "e", "em")

JUDGE = (
    "You are the assistant of Lain, a bot in a Discord channel. You are "
    "given the channel's transcript below and you are asked ONE question "
    "about it.\n"
    "QUESTION: should Lain reply to the last line of the transcript?\n"
    "How this room talks:\n"
    "- People call the bot by name: lain, lain2, lain-chan, or Lain at the "
    "start of a line. A line that starts with one of those is for the bot.\n"
    "- The two people call each other 'a' (or 'anh') and 'e' (or 'em'). "
    "A line that opens with 'a' is for Damian, and one that opens with 'e' "
    "is for Jade. Nobody in this room calls a human 'Lain' - Lain is the "
    "bot.\n"
    "- A line that mentions Lain in the middle of a sentence is usually "
    "somebody talking ABOUT the bot, not to it - unless it is a question.\n"
    "- A line with no name in it is a conversation between the two of them, "
    "unless it is plainly a question to the bot.\n"
    "Answer with one word: YES if the bot should reply, NO if it should "
    "stay quiet. Nothing else."
)


def name_of(m):
    if m["bot"]:
        return "Lain (the bot)"
    if m["author_id"] == JADE:
        return "Jade"
    if m["author_id"] == DAMIAN:
        return "Damian"
    return m["author"]


def opens_with_bot_name(text):
    stripped = (text or "").strip().lower()
    for name in BOT_NAMES:
        if stripped.startswith(name):
            rest = stripped[len(name):].lstrip()
            if not rest or rest[0] in " ,.:!?-":
                return True
    return False


def build_key(messages):
    """The answer key, taken from the room's own record."""
    key = []
    for i, m in enumerate(messages):
        if m["bot"]:
            continue
        text = (m["content"] or "").strip()
        if not text:
            continue
        if opens_with_bot_name(text):
            key.append((m, True, "opens with the bot's name"))
            continue
        # The other person picks it up.
        picked_up = False
        for later in messages[i + 1:i + 4]:
            if later["bot"]:
                break
            if later["author_id"] == m["author_id"]:
                break
            picked_up = True
            break
        if picked_up:
            key.append((m, False, "the other person picked it up"))
    return key


def transcript(messages, limit=400):
    lines = []
    for m in messages:
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            continue
        lines.append(f"{name_of(m)}: {content[:limit]}")
    return "\n".join(lines)


async def judge(client, model, room_text, line):
    messages = [
        {"role": "system", "content": JUDGE},
        {"role": "user", "content": (
            "The transcript of #model so far:\n\n"
            f"{room_text}\n{line}\n\n"
            "The last line of the transcript is the message to judge. "
            "Answer YES or NO.")},
    ]
    try:
        # No thinking: the answer is one word, and the reasoning would eat
        # the whole budget and leave nothing.
        content = await modelcall.complete(
            client, model, messages, provider="NVIDIA", thinking=False,
            max_tokens=8, temperature=0.2, top_p=0.95, extra_body=None,
            retries=2)
    except Exception as exc:
        return ""
    return (content or "").strip()


async def main():
    from config import provider_chain

    messages = json.load(open("/tmp/opencode/model_discord.json"))
    messages = [m for m in messages if not m["author"].startswith("TeXit")]
    key = build_key(messages)
    for_me = [(m, why) for m, is_for, why in key if is_for]
    not_for = [(m, why) for m, is_for, why in key if not is_for]
    print(f"the answer key: {len(for_me)} for the bot, {len(not_for)} for the "
          f"other person\n")

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n")

    for window_name, window in (
            ("since Nov 21", [m for m in messages
                              if m["timestamp"] >= "2026-11-21T04:00"]),
            ("the last 600 messages", messages[-600:])):
        room_text = transcript(window)
        print(f"=== the room: {window_name} "
              f"({len(room_text)} chars, ~{len(room_text) // 4} tokens) ===")

        # A sample of each, so this finishes.
        sample_for = for_me[-12:]
        sample_not = not_for[-12:]

        right = wrong = 0
        for m, why in sample_for:
            line = f"{name_of(m)}: {(m['content'] or '').strip()[:200]}"
            answer = await judge(client, model, room_text, line)
            ok = answer.upper().startswith("YES")
            right += 1 if ok else 0
            wrong += 0 if ok else 1
            if not ok:
                print(f"    quiet when it should not: {line[:70]!r} "
                      f"-> {answer[:20]!r} ({why})")
        for m, why in sample_not:
            line = f"{name_of(m)}: {(m['content'] or '').strip()[:200]}"
            answer = await judge(client, model, room_text, line)
            ok = answer.upper().startswith("NO")
            right += 1 if ok else 0
            wrong += 0 if ok else 1
            if not ok:
                print(f"    spoke when it should not: {line[:70]!r} "
                      f"-> {answer[:20]!r} ({why})")
        total = len(sample_for) + len(sample_not)
        print(f"    right: {right}/{total}, wrong: {wrong}/{total}\n")


asyncio.run(main())
