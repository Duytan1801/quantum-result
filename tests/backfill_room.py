"""Fill the room's record from Discord's own history of the channel.

The bot's record of the room was missing 577 of the room's 806 human
messages - the ones said while it was asleep, restarting or deploying -
and not one of the rows it did have carried the name of who said it.

This puts the room back together:

  * every message the room said is matched against the record;
  * a message that is there but nameless gets its name, and is moved
    back to the moment it was said;
  * a message that is not there at all is added, with its name and time;
  * a message that is there twice is kept once.

    python3 backfill_room.py [--dry]

It reads the pull in /tmp/opencode/room_full.json, which is Discord's
own history of the channel, and it uses the same code the bot itself
uses when it comes online - catchup.py - so the two cannot disagree.
"""

import asyncio
import json
import os
import sys

sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")

for line in open('/home/bandoc/Downloads/discord/groq-discord-bot/.env'):
    line = line.strip()
    if line and "=" in line and not line.startswith("#"):
        key, value = line.split("=", 1)
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))

import catchup  # noqa: E402

ROOM = "1569657875368902666"
SCOPE = f"channel:{ROOM}"
PULL = "/tmp/opencode/room_full.json"


def from_pull():
    """The room as Discord has it."""
    rows = json.load(open(PULL))
    said = []
    for row in rows:
        if row.get("bot"):
            continue
        content = (row.get("content") or "").strip()
        if not content:
            continue
        try:
            when = catchup._stamp(row.get("timestamp"))
        except Exception:
            when = None
        if when is None:
            continue
        said.append({
            "content": content,
            "key": catchup.normalise(content),
            "when": when,
            "name": catchup.plain_name(row.get("author") or ""),
        })
    return said


async def census():
    import storage

    rows = await storage.db_get_history_all([SCOPE])
    people = [r for r in rows if r.get("role") == "user"]
    named = [r for r in people if r.get("name")]
    print(f"the record: {len(rows)} rows")
    print(f"   the people's messages: {len(people)}")
    print(f"   of those, with a name: {len(named)}")
    if named:
        names = {}
        for row in named:
            names[row.get("name")] = names.get(row.get("name"), 0) + 1
        for name, count in sorted(names.items(), key=lambda kv: -kv[1]):
            print(f"      {name!r}: {count}")
    return people


async def main():
    dry = "--dry" in sys.argv[1:]

    said = from_pull()
    print(f"the pull: {len(said)} messages from people")
    print()
    before = await census()
    print()

    if dry:
        the_plan = await catchup.plan(SCOPE, said)
        print(f"dry run - nothing was written")
        print(f"   the pull has {the_plan['seen']} messages from people")
        print(f"   the record has {the_plan['people_rows']} people's rows")
        print(f"   it would add {len(the_plan['missing'])} messages")
        print(f"   it would remove {len(the_plan['doubles'])} duplicates")
        print(f"   it would repair {len(the_plan['to_patch'])} rows")
        print(f"   {the_plan['unmatched']} rows match nothing in the pull")
        return

    report = await catchup.fill_in(SCOPE, said)
    print(f"the catch-up: {report}")
    print()
    await census()


asyncio.run(main())
