"""The final measurement: judge call against inline decision.

Everything before this was measured either against a broken answer key
(three samples, all from one day), or with the room out of order (the
message being judged was appended after messages from later), or without
telling the model that `<@1569644550899630112>` is the bot's own tag -
which is why every tagged message was judged "not for the bot".

This fixes all three:

  * the key has ten messages for the bot, from both people, and the
    "not for me" sample is spread evenly across the room rather than
    taken from the end;
  * every message is judged against the room as it was BEFORE it was
    said, so the model sees the past and not the future;
  * the judge is told what the bot's Discord tag is, and the question
    is asked in the room's own terms.

And the two ways of letting the model decide are compared head to head:

  A: a dedicated judge call - the room, one question, one word.
  B: no judge at all - the answering model itself says NO_REPLY, with
     the real system prompt and the real turn note.

The calls are paced, because the endpoint rate-limits back-to-back
requests and a burst of them comes back 429.

    python live_paced.py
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

BOT_NAMES = ("lain2", "lain-chan", "lain", "lai")

# The judge. It knows the room's terms, and it knows what the bot's tag
# is - the tag is a number to the model otherwise, and a message that
# carries one was being judged "not for the bot", which is backwards.
JUDGE = (
    "You are the assistant of Lain, a bot in a Discord channel. You are "
    "given the channel's transcript below and you are asked ONE question "
    "about it.\n"
    "QUESTION: should Lain reply to the last line of the transcript?\n"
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
    "Answer with one word: YES if the bot should reply, NO if it should "
    "stay quiet. Nothing else."
)

PAUSE = float(os.getenv("PROBE_PAUSE", "3.0"))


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
    """The answer key, from the room's own record."""
    key = []
    for i, m in enumerate(messages):
        if m["bot"]:
            continue
        text = (m["content"] or "").strip()
        if not text:
            continue
        if opens_with_bot_name(text) or f"<@{BOT}>" in text:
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


def transcript(messages, human_max=400, bot_max=400):
    lines = []
    for m in messages:
        content = (m["content"] or "").replace("\n", " ").strip()
        if not content:
            continue
        cap = bot_max if m["bot"] else human_max
        lines.append(f"{name_of(m)}: {content[:cap]}")
    return "\n".join(lines)


def spread(rows, count):
    """A sample spread evenly across the room, not taken from the end."""
    if len(rows) <= count:
        return list(rows)
    step = len(rows) / count
    return [rows[int(i * step)] for i in range(count)]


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
        return f"FAILED {type(exc).__name__}"
    return (content or "").strip()


async def inline(client, model, room_text, line):
    """The answering model itself, deciding while it answers."""
    from prompts import build_system_prompt, turn_note

    roster = [
        {"id": DAMIAN, "name": "Lain", "plain": "Lain"},
        {"id": JADE, "name": "Jade", "plain": "jade_m8"},
    ]
    system = build_system_prompt({}, "", shared=True, speaker=roster[1],
                                 roster=roster, bot_name="Lain",
                                 bot_aliases=("lain2",))
    messages = [
        {"role": "system", "content": system},
        {"role": "system", "content": turn_note()},
        {"role": "user", "content": (
            "The transcript of #model so far:\n\n" + room_text)},
        {"role": "user", "content": line},
    ]
    try:
        content = await modelcall.complete(
            client, model, messages, provider="NVIDIA", thinking=True,
            max_tokens=300, temperature=0.6, top_p=0.95, extra_body=None,
            retries=1)
    except Exception as exc:
        return f"FAILED {type(exc).__name__}"
    return (content or "").strip()


async def main():
    from config import provider_chain

    messages = json.load(open("/tmp/opencode/model_discord.json"))
    messages = [m for m in messages if not m["author"].startswith("TeXit")]
    index = {id(m): i for i, m in enumerate(messages)}
    key = build_key(messages)
    for_me = [(m, why) for m, is_for, why in key if is_for]
    not_for = [(m, why) for m, is_for, why in key if not is_for]
    print(f"the answer key: {len(for_me)} for the bot, "
          f"{len(not_for)} for the other person", flush=True)

    sample_for = for_me
    sample_not = spread(not_for, 12)
    print(f"the sample: {len(sample_for)} for the bot, "
          f"{len(sample_not)} for the other person\n", flush=True)

    chain = provider_chain()
    client, model = chain[0][1], chain[0][2]
    print(f"model: {model}\n", flush=True)

    async def run(name, ask):
        right = wrong = 0
        misses = []
        for want_for_me, sample in ((True, sample_for), (False, sample_not)):
            for m, why in sample:
                before = messages[:index[id(m)]]
                line = f"{name_of(m)}: {(m['content'] or '').strip()[:200]}"
                answer = await ask(before, line)
                upper = answer.upper()
                if want_for_me:
                    ok = upper.startswith("YES") or (
                        upper.startswith("NO_REPLY") is False
                        and not upper.startswith("NO")
                        and not upper.startswith("FAILED"))
                else:
                    ok = upper.startswith("NO")
                right += 1 if ok else 0
                wrong += 0 if ok else 1
                if not ok:
                    misses.append((line, answer[:60], why))
                print(f"    {'ok ' if ok else 'MISS'} {line[:58]!r} "
                      f"-> {answer[:50]!r}", flush=True)
                await asyncio.sleep(PAUSE)
        total = right + wrong
        print(f"\n=== {name}: right {right}/{total} ===", flush=True)
        for line, answer, why in misses:
            print(f"    {line[:62]!r} -> {answer!r}  ({why})")
        print(flush=True)
        return right, total

    async def judge_whole(before, line):
        return await judge(client, model, transcript(before), line)

    async def inline_whole(before, line):
        return await inline(client, model, transcript(before), line)

    await run("A: the whole room, a dedicated judge call", judge_whole)
    await run("B: the whole room, the answering model decides (NO_REPLY)",
              inline_whole)


asyncio.run(main())
