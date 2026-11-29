"""The decisive experiment: what room context lets the model decide?

Three things have to be settled at once, and they were being settled
separately before:

  1. Does the judge still work when the room in front of it is the WHOLE
     room - not a window of it? Earlier probes with the whole room failed,
     but they were reading a conversation-shaped context at 900k chars,
     which is over the model's window anyway.

  2. Which shape carries the room? The transcript - one line per message
     with the speaker's name on it - measured far better than a
     conversation, and the reason is plain: a stored row has no speaker
     on it, so as a conversation the model cannot tell Jade from Damian,
     and cannot tell the bot's own replies from anybody else's.

  3. How much of the room fits? The room is 1.25M characters and 95% of
     it is the bot's own past answers. The people only say 57k characters
     in 1400 messages. So the question is which part of the bot's output
     has to be there for the decision to be right.

The answer key is the room's own record, and it is built here with both
of the rules the room supports: a message that names the bot (by name or
by tag) was for the bot, and a message the OTHER person picks up two
lines later was for that person.

    python live_room_design.py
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

JADE = "909453181916938301"
DAMIAN = "1499211380052721684"
BOT = "1569644550899630112"

BOT_NAMES = ("lain2", "lain-chan", "lain", "lai")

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
    """The answer key, from the room's own record.

    Two rules, and the room supports both:
      * a message that names the bot - by name at the start of the line,
        or by its tag anywhere in it - was for the bot;
      * a message the OTHER person picks up within the next two lines,
        and which does not name the bot, was for that person.
    """
    key = []
    for i, m in enumerate(messages):
        if m["bot"]:
            continue
        text = (m["content"] or "").strip()
        if not text:
            continue
        names_bot = opens_with_bot_name(text) or f"<@{BOT}>" in text
        if names_bot:
            key.append((m, True, "names the bot"))
            continue
        picked_up = False
        for later in messages[i + 1:i + 3]:
            if later["bot"]:
                break
            if later["author_id"] == m["author_id"]:
                break
            picked_up = True
            break
        if picked_up:
            key.append((m, False, "the other person picked it up"))
    return key


def transcript(messages, human_max=400, bot_max=400, skip_empty=True):
    lines = []
    for m in messages:
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            if skip_empty:
                continue
            content = "(nothing)"
        cap = bot_max if m["bot"] else human_max
        lines.append(f"{name_of(m)}: {content[:cap]}")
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
        content = await modelcall.complete(
            client, model, messages, provider="NVIDIA", thinking=False,
            max_tokens=8, temperature=0.2, top_p=0.95, extra_body=None,
            retries=2)
    except Exception as exc:
        return f"FAILED {type(exc).__name__}: {str(exc)[:120]}"
    return (content or "").strip()


async def main():
    from config import provider_chain

    messages = json.load(open("/tmp/opencode/model_discord.json"))
    messages = [m for m in messages if not m["author"].startswith("TeXit")]
    key = build_key(messages)
    for_me = [(m, why) for m, is_for, why in key if is_for]
    not_for = [(m, why) for m, is_for, why in key if not is_for]
    print(f"the answer key: {len(for_me)} for the bot, "
          f"{len(not_for)} for the other person")
    print(f"  for-me by author: "
          f"{ {a: sum(1 for m, _ in for_me if m['author'] == a) for a in {m['author'] for m, _ in for_me}} }\n")

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n")

    humans = [m for m in messages if not m["bot"]]
    bots = [m for m in messages if m["bot"]]

    candidates = {
        "1: the whole room, everything at full length":
            transcript(messages, 400, 400),
        "2: the whole room, the bot's own answers short":
            transcript(messages, 400, 120),
        "3: the whole room, the people only":
            transcript(humans, 400, 400),
        "4: the people only, plus the bot's last 40 replies":
            transcript(humans + bots[-40:], 400, 200),
        "5: the last 600 messages, as it is":
            transcript(messages[-600:], 400, 400),
    }

    # A decent sample of each, and always the same one.
    sample_for = for_me[-10:]
    sample_not = not_for[-15:]

    for name, room_text in candidates.items():
        print(f"=== {name} ({len(room_text)} chars, "
              f"~{len(room_text) // 4} tokens) ===")
        right = wrong = 0
        for m, why in sample_for:
            line = f"{name_of(m)}: {(m['content'] or '').strip()[:200]}"
            answer = await judge(client, model, room_text, line)
            ok = answer.upper().startswith("YES")
            right += 1 if ok else 0
            wrong += 0 if ok else 1
            if not ok:
                print(f"    quiet when it should not: {line[:64]!r} "
                      f"-> {answer[:24]!r}")
        for m, why in sample_not:
            line = f"{name_of(m)}: {(m['content'] or '').strip()[:200]}"
            answer = await judge(client, model, room_text, line)
            ok = answer.upper().startswith("NO")
            right += 1 if ok else 0
            wrong += 0 if ok else 1
            if not ok:
                print(f"    spoke when it should not: {line[:64]!r} "
                      f"-> {answer[:24]!r}")
        total = len(sample_for) + len(sample_not)
        print(f"    right: {right}/{total}\n")


asyncio.run(main())
