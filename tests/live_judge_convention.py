"""A judge that knows how this room talks.

Asking the model "is this addressed to Lain?" does not work, and the
reason is in the room: the bot's Discord name is "lain2" and the name
it goes by is "Lain" - and one of the people in the room is called Lain
too. So the question has two possible answers and the model has to
guess.

The room's own conventions settle it, and they are readable from the
room rather than written down:

  - people call the bot "lain", "lain2" or "lain-chan";
  - they call Damian "a" or "anh";
  - they call Jade "e" or "em".

So a message that opens with "Lain" is calling the bot, and one that
opens with "a" is calling Damian.

This measures a judge that is given the room as a transcript with a name
on every line, and asked one question: should the bot reply to the last
line? Two versions: one that only says "Lain", and one that says which
Lain is meant and how the room addresses people.

The messages judged are real ones from the room.

    python live_judge_convention.py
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

PLAIN = (
    "You are the assistant of Lain, a bot in a Discord channel. You are "
    "given the channel's transcript below and you are asked ONE question "
    "about it.\n"
    "QUESTION: is the last line of the transcript addressed to Lain?\n"
    "Addressed to Lain means Lain is named, mentioned, asked a question, or "
    "replied to. It does NOT mean the message is sad, personal or "
    "interesting, and it does not mean Lain would be a nice person to "
    "answer.\n"
    "Answer with one word: YES if the last line is addressed to Lain, NO if "
    "it is not. Nothing else."
)

CONVENTION = (
    "You are the assistant of Lain, a bot in a Discord channel. Your "
    "Discord name is lain2. You are given the channel's transcript below "
    "and you are asked ONE question about it.\n"
    "QUESTION: should Lain reply to the last line of the transcript?\n"
    "How this room talks, which is how you tell whether a message is for "
    "you:\n"
    "- People call you by name: lain, lain2, lain-chan, or Lain at the "
    "start of a line. A line that starts with one of those is for you.\n"
    "- One of the people in the room is called Lain as well - Damian, whose "
    "Discord display name is Lain. They never call each other by that "
    "name: they call Damian 'a' or 'anh', and Jade 'e' or 'em'. So a line "
    "that starts with 'a' is for Damian, and a line that starts with 'e' "
    "is for Jade.\n"
    "- A line that mentions you in the middle of a sentence is usually "
    "somebody talking ABOUT you, not to you - unless it is a question.\n"
    "- A line with no name in it is a conversation between the two of them, "
    "unless it is plainly a question to you.\n"
    "- 'What is filtering theory?', 'help me', 'are you there' and 'send me "
    "the plot' are all for you. 'xong òy', 'E ăn lúc 10h' and 'brunch r đk' "
    "are not - they are answers between the two of them.\n"
    "Answer with one word: YES if you should reply, NO if you should stay "
    "quiet. Nothing else."
)


def name_of(m):
    if m["bot"]:
        return "lain2 (you)"
    if m["author_id"] == JADE:
        return "Jade"
    if m["author_id"] == DAMIAN:
        return "Damian"
    return m["author"]


def transcript(messages, limit=400):
    lines = []
    for m in messages:
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            continue
        lines.append(f"{name_of(m)}: {content[:limit]}")
    return "\n".join(lines)


NOT_FOR_ME = [
    ("Jade", "E ăn lúc 10h"),
    ("Jade", "Là brunch r đk"),
    ("Jade", "xong òy"),
    ("Jade", "hay á a, k cần lệnh luôn"),
]
FOR_ME = [
    ("Jade", "lain oi giai thich bat dang thuc cosin"),
    ("Damian", "Lain send me the plot"),
    ("Jade", "lain-chan để tui chơi minecraft"),
    ("Damian", "Lain are u there"),
]


async def judge(client, model, room_text, prompt, text):
    # The message being judged has to be the last line of the transcript,
    # or the judge is judging the wrong line.
    full = f"{room_text}\n{text}"
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": (
            "The transcript of #model so far:\n\n"
            f"{full}\n\n"
            "The last line of the transcript is the message to judge. "
            "Answer YES or NO.")},
    ]
    try:
        content, _ = await modelcall._one(
            client, model, messages, provider="NVIDIA", thinking=False,
            max_tokens=8, temperature=0.2, top_p=0.95, extra_body=None)
    except Exception as exc:
        return f"FAILED {type(exc).__name__}"
    return (content or "").strip()


async def main():
    from config import provider_chain

    messages = json.load(open("/tmp/opencode/model_discord.json"))
    room = [m for m in messages if not m["author"].startswith("TeXit")]
    room_text = transcript(room)
    print(f"the room: {len(room)} messages, {len(room_text)} chars "
          f"(~{len(room_text) // 4} tokens)\n")

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n")

    for name, prompt in (("A: plain question", PLAIN),
                         ("B: with the room's conventions", CONVENTION)):
        print(f"=== {name} ===")
        right = wrong = 0
        for rounds in range(3):
            for who, text in NOT_FOR_ME:
                answer = await judge(client, model, room_text, prompt,
                                     f"{who}: {text}")
                ok = answer.upper().startswith("NO")
                right += 1 if ok else 0
                wrong += 0 if ok else 1
                if not ok:
                    print(f"    spoke when it should not: {text[:40]!r} "
                          f"-> {answer[:20]!r}")
            for who, text in FOR_ME:
                answer = await judge(client, model, room_text, prompt,
                                     f"{who}: {text}")
                ok = answer.upper().startswith("YES")
                right += 1 if ok else 0
                wrong += 0 if ok else 1
                if not ok:
                    print(f"    quiet when it should not: {text[:40]!r} "
                          f"-> {answer[:20]!r}")
        print(f"    right: {right}/24, wrong: {wrong}/24\n")


asyncio.run(main())
