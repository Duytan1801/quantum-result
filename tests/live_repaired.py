"""The whole pipeline, with the room repaired and with it not.

The room's record has been filled in from Discord's own history of the
channel: 72% of what had been said in it was in no scope at all, and
not one message named its speaker.

This measures the pipeline that decides and answers - Discord's own
structure first, then the cheap scanner, then the gate, then the
deciding model - against the labels the room's own log carries, twice:

  * with the names, which is what the room is now;
  * without them, which is what it was.

Three sets, and all three through the same path:

  * the fifteen messages the log can label;
  * the three messages the room complained about;
  * the thirty messages with no reply target - the answer there must not
    explode, or the bot starts answering every laugh again.

    python3 measure_repaired.py
"""

import asyncio
import json
import random
import sys

sys.path.insert(0, "/tmp/opencode")
sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")

import context  # noqa: E402
import os as _os  # noqa: E402
import sys as _sys  # noqa: E402
import modelcall  # noqa: E402
import presence  # noqa: E402
import prompts  # noqa: E402
import storage  # noqa: E402
from config import provider_chain  # noqa: E402

LOG = "/tmp/opencode/model_now.json.json"
ROOM = "1569657875368902666"
BOT_ID = "1569644550899630112"
BOT_NAMES = ("lain", "lain2")
BOT_NAME = "Lain"
ROSTER = [
    {"id": "909453181916938301", "name": "\U0001d6a3\U0001d629_\U0001d4be\U0001d4b8",
     "plain": "jade_m8"},
    {"id": "1499211380052721684", "name": "Lain", "plain": "Lain"},
]
ROSTER_TEXT = "jade_m8, Lain"


class Msg:
    def __init__(self, index, content, author="someone"):
        self.id = f"rep-{index}"
        self.content = content
        self.author = type("A", (), {"bot": False, "id": "1",
                                      "name": author,
                                      "display_name": author})()
        self.reference = None


async def scanner(text, recent, author_name="someone", index=0):
    return await presence.decide(
        Msg(index, text, author_name),
        is_dm=False,
        shared=True,
        bot_user_id=BOT_ID,
        bot_names=BOT_NAMES,
        bot_message_ids=set(),
        chat_on=True,
        roster=ROSTER,
        author_name=author_name,
        roster_line=ROSTER_TEXT,
        bot_name=BOT_NAME,
        recent=recent,
        reply_to="",
        bot_spoke_seconds=None,
        awaiting_reply_seconds=None,
        final=True,
        cache_extra=f"rep{index}",
    )


async def deciding_model(text, history, speaker_name):
    system = prompts.build_system_prompt(
        {}, "", shared=True, speaker=ROSTER[0], roster=ROSTER,
        bot_name=BOT_NAME, bot_aliases=("lain", "lain2"), news=None)
    messages = [{"role": "system", "content": system}]
    messages.extend(context.history_to_messages(history, show_names=True))
    content = f"{speaker_name}: {text}" if speaker_name else text
    messages.append({"role": "user", "content": content})
    messages.insert(len(messages) - 1, {"role": "system",
                                        "content": prompts.turn_note(True, "")})
    for name, client, chosen in provider_chain():
        try:
            out = await modelcall.complete(
                client, chosen, messages, provider=name, thinking=True,
                temperature=0.6, max_tokens=8192)
        except Exception as exc:
            print(f"  {name}/{chosen} failed: {str(exc)[:80]}")
            continue
        if not out:
            continue
        from agent import is_silence

        if is_silence(out):
            return "QUIET", ""
        return "ANSWER", out.strip()[:90]
    return "FAILED", ""


def load_log():
    rows = json.load(open(LOG))
    by_id = {r["id"]: r for r in rows}
    bot_ids = {r["id"] for r in rows if r["bot"]}
    return rows, by_id, bot_ids


def label(rows, by_id, bot_ids):
    for_bot, for_person = [], []
    for i, row in enumerate(rows):
        if row["bot"]:
            continue
        text = (row.get("content") or "").strip()
        if not text or text.startswith("!"):
            continue
        ref = row.get("reply_to")
        if ref and (ref in bot_ids or ref in by_id):
            continue
        for later in rows[i + 1:]:
            if later.get("reply_to") == row["id"]:
                (for_bot if later["bot"] else for_person).append((i, row))
                break
    return for_bot, for_person


def ambiguous(rows, by_id, bot_ids):
    out = []
    for i, row in enumerate(rows):
        if row["bot"]:
            continue
        text = (row.get("content") or "").strip()
        if not text or text.startswith("!"):
            continue
        ref = row.get("reply_to")
        if ref and (ref in bot_ids or ref in by_id):
            continue
        out.append((i, row))
    return out


def structure(row, by_id, bot_ids):
    """What Discord says: the reply target, or the mention."""
    text = row.get("content") or ""
    if f"<@{BOT_ID}>" in text or f"<@!{BOT_ID}>" in text:
        return "you mentioned"
    ref = row.get("reply_to")
    if ref and ref in bot_ids:
        return "you"
    if ref and ref in by_id:
        return "somebody else"
    import re

    for match in re.findall(r"<@!?(\d+)>", text):
        if match != BOT_ID:
            return "somebody else mentioned"
    return ""


async def room_until(all_rows, stamp):
    """The room as it was at that moment, and the whole of it."""
    return [r for r in all_rows
            if str(r.get("created_at") or "") < stamp]


def names_on(off):
    return [] if off else None


async def main():
    rows, by_id, bot_ids = load_log()
    for_bot, for_person = label(rows, by_id, bot_ids)
    pool = ambiguous(rows, by_id, bot_ids)
    random.seed(11)

    # How many of each group to measure. Fifteen in total could not
    # separate a real change from the scanner moving one message either
    # way - which is exactly the size of the movement it makes between
    # runs - so the sample is bigger by default and the size is on the
    # command line.
    per_group = int(_os.environ.get("PER_GROUP", "15"))
    labelled = ([("for the bot", i, r) for i, r in random.sample(
        for_bot, min(per_group, len(for_bot)))]
        + [("for somebody else", i, r) for i, r in random.sample(
            for_person, min(per_group, len(for_person)))])
    loose = random.sample(pool, 30)

    # The room, whole, straight from the record.
    all_rows = await storage.db_get_history_all([f"channel:{ROOM}"])
    all_rows = context.sanitize_history(context.strip_tool_rows(all_rows))
    print(f"the room's record: {len(all_rows)} messages")

    # The complaints, with their moments.
    complaints = []
    for target, stamp in (("lain, what does she mad about",
                           "2026-11-30T00:55:38"),
                          ("tell me pls", "2026-11-30T01:03:34"),
                          ("Did u read all my message", "2026-11-30T01:08:37")):
        for row in all_rows:
            if (row.get("content") or "").strip() == target:
                complaints.append((target, stamp, row))
                break
    if not complaints:
        for target, stamp in (("lain, what does she mad about",
                               "2026-11-30T00:55:38"),
                              ("Did u read all my message",
                               "2026-11-30T01:08:37")):
            complaints.append((target, stamp, None))

    print(f"the labelled messages: {len(labelled)} "
          f"({per_group} of each group)")
    print(f"the complaints: {len(complaints)}")
    print(f"the messages with no reply target: {len(loose)}")
    print()

    # Four arms, and the kinship rule is one of them. The rule is a
    # deterministic settling in front of the scanner, so its effect can
    # only be told apart from the scanner's own run-to-run movement by
    # running the same sets with it and without it, interleaved, in the
    # same process.
    # Four arms, so the two variables can be told apart: the names in
    # the history, and the kinship rule. A run with two arms that differ
    # in both cannot say which of them did it.
    #
    # `ARMS=rule` runs only the rule arms, `ARMS=names` only the names
    # ones - so the cell that is missing can be run on its own.
    wanted = _os.environ.get("ARMS", "").strip().lower()
    every = [("with the names, with the rule", True, True),
             ("without the names, without the rule", False, False),
             ("with the names, without the rule", True, False),
             ("without the names, with the rule", False, True)]
    if wanted == "rule":
        arms = [a for a in every if a[2]]
    elif wanted == "names":
        arms = [a for a in every if not a[2]]
    elif wanted == "only":
        arms = every[:1] if every else []
    else:
        arms = every
    for title, with_names, with_rule in arms:
        print("=" * 74)
        print(title)
        print("=" * 74)
        _os.environ["KINSHIP_RULE"] = "1" if with_rule else "0"

        right = 0
        for want, i, row in labelled:
            text = (row.get("content") or "").strip()
            recent = [(("the bot" if r["bot"] else (r.get("author") or "someone")),
                       (r.get("content") or "")) for r in rows[max(0, i - 10):i]]
            fact = structure(row, by_id, bot_ids)
            if fact in ("you", "you mentioned"):
                got, how = True, "the structure"
            elif fact in ("somebody else", "somebody else mentioned"):
                got, how = False, "the structure"
            else:
                scan = await scanner(text, recent, row.get("author") or "someone", i)
                await asyncio.sleep(3)
                if scan.reply:
                    got, how = True, "the scanner"
                elif not presence.question_shaped(text):
                    got, how = False, "the gate"
                else:
                    stamp = str(row.get("timestamp") or "")
                    room = await room_until(all_rows, stamp)
                    if not with_names:
                        room = [{**r, "name": None} for r in room]
                    answer, _ = await deciding_model(
                        text, room, row.get("author") or "")
                    await asyncio.sleep(4)
                    got, how = answer == "ANSWER", "the model"

            ok = (want == "for the bot") == got
            right += ok
            print(f"   {'ok  ' if ok else 'WRONG'} [{want:>18}] {text[:40]:<42} "
                  f"{'ANSWER' if got else 'quiet':<7} ({how})")
        print(f"the labelled messages: {right} right of {len(labelled)}")
        print()

        caught = 0
        for target, stamp, row in complaints:
            recent = []
            for row2 in all_rows:
                if str(row2.get("created_at") or "") >= stamp:
                    break
                recent.append((row2.get("name") or "the bot",
                               (row2.get("content") or "")))
            recent = recent[-10:]
            scan = await scanner(target, recent, "jade_m8", abs(hash(target)) % 9999)
            await asyncio.sleep(3)
            if scan.reply:
                got, how = True, "the scanner"
            elif not presence.question_shaped(target):
                got, how = False, "the gate"
            else:
                room = await room_until(all_rows, stamp)
                if not with_names:
                    room = [{**r, "name": None} for r in room]
                answer, _ = await deciding_model(target, room, "jade_m8")
                await asyncio.sleep(4)
                got, how = answer == "ANSWER", "the model"
            caught += got
            print(f"   the complaint: {target[:40]:<42} "
                  f"{'ANSWER' if got else 'quiet':<7} ({how})")
        print(f"the complaints answered: {caught} of {len(complaints)}")
        print()

        loose_yes = 0
        for i, row in loose:
            text = (row.get("content") or "").strip()
            recent = [(("the bot" if r["bot"] else (r.get("author") or "someone")),
                       (r.get("content") or "")) for r in rows[max(0, i - 10):i]]
            fact = structure(row, by_id, bot_ids)
            if fact in ("you", "you mentioned"):
                got = True
            elif fact in ("somebody else", "somebody else mentioned"):
                got = False
            else:
                scan = await scanner(text, recent, row.get("author") or "someone", i)
                await asyncio.sleep(3)
                if scan.reply:
                    got = True
                elif not presence.question_shaped(text):
                    got = False
                else:
                    stamp = str(row.get("timestamp") or "")
                    room = await room_until(all_rows, stamp)
                    if not with_names:
                        room = [{**r, "name": None} for r in room]
                    answer, _ = await deciding_model(
                        text, room, row.get("author") or "")
                    await asyncio.sleep(4)
                    got = answer == "ANSWER"
            loose_yes += got
        print(f"the messages with no reply target it answers: {loose_yes} "
              f"of {len(loose)}")
        print()


asyncio.run(main())

