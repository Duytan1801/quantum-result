"""Why does a message that TAGS the bot get judged "not for the bot"?

Every arrangement of the judge has said NO to `<@1569644550899630112>`
- a line that mentions the bot by its Discord id, which is as clear an
address as there is. Eight out of eight.

Two candidate causes, and this tells them apart:

  A: dilution. The room is 5000 messages; the tag rule is one line in
     a short system prompt, and by the time the model reaches the last
     line the rule has been pushed out of reach.

  B: the rule is in the wrong place. The rules are in the system
     prompt, which is the first thing read, and the thing that decides
     is the last thing read.

So this tries the same eight tagged messages against the same room,
with the rules in different places:

  1: the rules in the system prompt (where they are now);
  2: the rules in the system prompt AND repeated just before the
     question;
  3: the rules only at the end, right before the question;
  4: the rules at the end, with the question asked about the message
     directly rather than about "the last line of the transcript".

    python live_tag_probe.py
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
BOT = "1569644550899630112"

RULES = (
    "How this room talks:\n"
    "- People call the bot by name: lain, lain2, lain-chan, or Lain at the "
    "start of a line. A line that starts with one of those is for the bot.\n"
    f"- People can also tag the bot directly: {BOT} is Lain's Discord tag, "
    f"written <@{BOT}>. A line containing that tag is for the bot.\n"
    "- The two people call each other 'a' (or 'anh') and 'e' (or 'em'). "
    "A line that opens with 'a' is for Damian, and one that opens with 'e' "
    "is for Jade. Nobody in this room calls a human 'Lain' - Lain is the "
    "bot.\n"
    "- A line that mentions Lain in the middle of a sentence is usually "
    "somebody talking ABOUT the bot, not to it - unless it is a question.\n"
    "- A line with no name in it is a conversation between the two of them, "
    "unless it is plainly a question to the bot.\n"
)

ROLE = (
    "You are the assistant of Lain, a bot in a Discord channel. You are "
    "given the channel's transcript below and you are asked ONE question "
    "about it.\n"
)

QUESTION_LAST_LINE = (
    "QUESTION: should Lain reply to the last line of the transcript?\n"
    "Answer with one word: YES if the bot should reply, NO if it should "
    "stay quiet. Nothing else."
)

QUESTION_DIRECT = (
    "QUESTION: should Lain reply to the message below?\n"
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


def transcript(messages, human_max=400, bot_max=400):
    lines = []
    for m in messages:
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            continue
        cap = bot_max if m["bot"] else human_max
        lines.append(f"{name_of(m)}: {content[:cap]}")
    return "\n".join(lines)


async def ask(client, model, messages):
    try:
        content = await modelcall.complete(
            client, model, messages, provider="NVIDIA", thinking=False,
            max_tokens=8, temperature=0.2, top_p=0.95, extra_body=None,
            retries=2)
    except Exception as exc:
        return f"FAILED {type(exc).__name__}"
    return (content or "").strip()


async def main():
    from config import provider_chain

    messages = json.load(open("/tmp/opencode/model_discord.json"))
    messages = [m for m in messages if not m["author"].startswith("TeXit")]
    index = {id(m): i for i, m in enumerate(messages)}

    # The messages that tag the bot, and the messages that name it.
    cases = [m for m in messages
             if not m["bot"] and f"<@{BOT}>" in (m["content"] or "")]
    cases = cases[-6:]
    print(f"the tagged messages: {len(cases)}", flush=True)

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n", flush=True)

    async def shape(system, tail):
        right = 0
        for m in cases:
            before = messages[:index[id(m)]]
            room = transcript(before)
            line = f"{name_of(m)}: {(m['content'] or '').strip()[:200]}"
            body = f"The transcript of #model so far:\n\n{room}\n\n{line}\n\n{tail}"
            answer = await ask(client, model, [
                {"role": "system", "content": system},
                {"role": "user", "content": body},
            ])
            ok = answer.upper().startswith("YES")
            right += 1 if ok else 0
            print(f"    {'ok ' if ok else 'MISS'} {line[:56]!r} -> {answer!r}",
                  flush=True)
            await asyncio.sleep(4.0)
        print(f"    -> {right}/{len(cases)}\n", flush=True)
        return right

    await shape(ROLE + RULES + QUESTION_LAST_LINE,
                "The last line of the transcript is the message to judge. "
                "Answer YES or NO.")

    await shape(ROLE + RULES + QUESTION_LAST_LINE,
                RULES + "The last line of the transcript is the message to "
                "judge. " + QUESTION_LAST_LINE)

    await shape(ROLE + QUESTION_LAST_LINE,
                RULES + "The last line of the transcript is the message to "
                "judge. " + QUESTION_LAST_LINE)

    await shape(ROLE,
                RULES + "The message to judge is the last line above.\n"
                + QUESTION_DIRECT)


asyncio.run(main())
