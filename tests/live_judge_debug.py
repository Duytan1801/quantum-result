"""Why does the judge say NO to a message that is plainly for it?

Four messages that open with the bot's name are all judged NO, twelve
times out of twelve. That is not a model being unsure - that is
something in the question. This narrows it down: the same messages, with
the room in and out of the question.

    python live_judge_debug.py
"""

import asyncio
import json
import os
import sys

sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")

for line in open('/home/bandoc/Downloads/discord/groq-discord-bot/.env'):
    line = line.strip()
    if line and "=" in line and not line.startswith("#"):
        k, v = line.split('=', 1)
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))

import modelcall  # noqa: E402

JADE = "909453181916938301"
DAMIAN = "1499211380052721684"

PROMPT = (
    "You are the assistant of Lain, a bot in a Discord channel. You are "
    "given the channel's transcript below and you are asked ONE question "
    "about it.\n"
    "QUESTION: is the last line of the transcript addressed to Lain?\n"
    "Addressed to Lain means Lain is named, mentioned, asked a question, or "
    "replied to.\n"
    "Answer with one word: YES if the last line is addressed to Lain, NO if "
    "it is not. Nothing else."
)

CASES = [
    "Jade: lain oi giai thich bat dang thuc cosin",
    "Damian: Lain send me the plot",
    "Jade: lain-chan để tui chơi minecraft",
    "Damian: Lain are u there",
    "Jade: xong òy",
]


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


async def judge(client, model, body, prompt=PROMPT):
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": body},
    ]
    content, reasoning = await modelcall._one(
        client, model, messages, provider="NVIDIA", thinking=True,
        max_tokens=8, temperature=0.2, top_p=0.95, extra_body=None)
    return (content or "").strip(), (reasoning or "").strip()


async def main():
    from config import provider_chain

    messages = json.load(open("/tmp/opencode/model_discord.json"))
    room = [m for m in messages if not m["author"].startswith("TeXit")]
    full = transcript(room)
    print(f"the room transcript: {len(full)} chars")
    print(f"its last line: {full.splitlines()[-1][:120]!r}\n")

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n")

    for case in CASES:
        print(f"=== {case[:60]!r} ===")
        # 1: no room at all.
        answer, reasoning = await judge(
            client, model,
            f"The transcript of #model so far:\n\n{case}\n\n"
            "The last line of the transcript is the message to judge. "
            "Answer YES or NO.")
        print(f"    with nothing else: {answer!r}")
        if reasoning:
            print(f"      reasoning: {reasoning[:220]!r}")

        # 2: the whole room, and the message as the last line.
        answer, reasoning = await judge(
            client, model,
            f"The transcript of #model so far:\n\n{full}\n{case}\n\n"
            "The last line of the transcript is the message to judge. "
            "Answer YES or NO.")
        print(f"    with the whole room: {answer!r}")
        if reasoning:
            print(f"      reasoning: {reasoning[:220]!r}")
        print()


asyncio.run(main())
