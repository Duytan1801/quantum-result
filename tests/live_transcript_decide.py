"""The decision, with the room as a transcript and not as a conversation.

The model that is asked to judge a message while the room is in the
conversation keeps writing a reply: it is in the middle of a
conversation, and it continues it. So the room is handed over as a
transcript - data to read - and the question is asked about it.

    python live_transcript_decide.py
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

from context import sanitize_history, strip_tool_rows  # noqa: E402
import modelcall  # noqa: E402
from storage import db_get_history_all, db_get_history_multi  # noqa: E402

MODEL = "1569657875368902666"
DAMIAN = "1499211380052721684"

DECISION = (
    "You are the assistant of Lain, a bot in a Discord channel. You are "
    "given the channel's transcript below and you are asked ONE question "
    "about it.\n"
    "QUESTION: is the last line of the transcript addressed to Lain?\n"
    "Addressed to Lain means Lain is named, mentioned, asked a question, or "
    "replied to. It does NOT mean the message is sad, personal or "
    "interesting, and it does not mean Lain would be a nice person to "
    "answer. In this channel Jade talks to Damian as 'a', and Damian talks "
    "to Jade as 'e'; a message from Jade to Damian is not addressed to "
    "Lain, even though Lain is in the channel and even though Lain has "
    "answered similar messages before.\n"
    "Answer with one word: YES if the last line is addressed to Lain, NO if "
    "it is not. Nothing else."
)

NOT_FOR_ME = "mệt quá đi, hôm nay học nhiều quá"
FOR_ME = "lai ơi, em mệt quá, em muốn nghỉ luôn"


async def build_transcript():
    room = await db_get_history_all([f"channel:{MODEL}"])
    others = await db_get_history_multi([DAMIAN], limit=120)
    history = room + list(others)
    history.sort(key=lambda row: str(row.get("created_at") or ""))
    history = sanitize_history(strip_tool_rows(history))

    lines = []
    for row in history:
        role = row.get("role")
        if role == "assistant":
            who = "Lain"
        elif role == "user":
            who = "Damian"
        else:
            continue
        content = (row.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"{who}: {content[:600]}")
    return "\n".join(lines)


async def decide(client, model, transcript, text, who="Jade"):
    full = f"{transcript}\n{who}: {text}"
    messages = [
        {"role": "system", "content": DECISION},
        {"role": "user", "content": (
            "The transcript of #model so far:\n\n"
            f"{full}\n\n"
            "The last line of the transcript is the message to judge. "
            "Is it addressed to Lain? Answer YES or NO.")},
    ]
    content, _ = await modelcall._one(
        client, model, messages, provider="NVIDIA", thinking=False,
        max_tokens=16, temperature=0.3, top_p=0.95, extra_body=None)
    return (content or "").strip()


async def main():
    from config import provider_chain

    transcript = await build_transcript()
    print(f"the transcript: {len(transcript)} chars (~{len(transcript) // 4} tokens)\n")

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n")

    rounds = 5
    right = wrong = 0
    for i in range(rounds):
        not_for_me = await decide(client, model, transcript, NOT_FOR_ME)
        for_me = await decide(client, model, transcript, FOR_ME)
        quiet_ok = not_for_me.upper().startswith("NO")
        reply_ok = for_me.upper().startswith("YES")
        right += (1 if quiet_ok else 0) + (1 if reply_ok else 0)
        wrong += (1 if not quiet_ok else 0) + (1 if not reply_ok else 0)
        print(f"  run {i + 1}: not for me -> {not_for_me[:40]!r} "
              f"({'right' if quiet_ok else 'WRONG'}), "
              f"for me -> {for_me[:40]!r} ({'right' if reply_ok else 'WRONG'})")

    print(f"\nright: {right}/{rounds * 2}, wrong: {wrong}/{rounds * 2}")


asyncio.run(main())
