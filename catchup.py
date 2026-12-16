"""Fill the holes in a room's record.

The bot stores every message it sees. But it does not *see* every
message: when it is asleep, restarting or deploying, the room keeps
talking and the bot is not there. Those messages were simply never
written down.

Measured on the live room on the 30th of November: the room had 806
messages from people inside the record's own window, and the record
held 229 of them. 577 messages - 72% of what had been said - were in no
scope at all. Not one of the 283 rows that were there carried the name
of who said it, so "she" could not be resolved to Jade either.

The model was being asked to answer "what was she mad about" out of a
room that was missing most of what had been said in it, and with every
speaker anonymous. That is the whole-room machinery failing, and it was
not the machinery's fault.

So the room's record is filled in from Discord's own history of the
channel:

  * a message that is in the record but has no name gets the name of
    the person who said it, and is moved back to the moment it was said
    - the bot wrote some of them down minutes or, in the worst case,
    half an hour late, because it was busy;
  * a message that is not in the record at all is added, with its name
    and its time;
  * a message that is in the record twice - the room used to keep both
    the raw message and the same message with the bot's mention taken
    out of it - is kept once.

This is the same thing the bot does when it is there: it writes down
what the room says. This is it doing that for the part of the room it
was not there for.
"""

import re

import storage
from people import plain_name

# A mention is not part of what somebody said, and the room's record
# used to keep both the raw message and the same message with the bot's
# mention taken out of it. Comparing the words without the mentions is
# what makes those two the same message.
_MENTION = re.compile(r"<@!?\d+>")
# The room's record marks an attachment like this.
_ATTACHMENT = re.compile(r"\[attached:[^\]]*\]")

# How far apart a message in Discord and the row in the record may be and
# still be the same message. The row is written when the bot handles the
# message, so it is normally a moment later - a second or two, sometimes
# more if the bot was busy. In the early days the bot was very busy: it
# wrote some rows down twenty minutes late. The window is wide enough
# for those, and the closest match wins.
TOLERANCE_SECONDS = 1800

# Whether the catch-up is allowed to write to the record.
#
# The catch-up touches the live rooms, so a test must never reach it:
# the tests' own environment turns this off, and the plan can still be
# made and printed without anything being written.
ALLOW_WRITES = True


def normalise(text: str) -> str:
    """The words of a message, without the mentions and the attachment marks."""
    body = _ATTACHMENT.sub(" ", _MENTION.sub(" ", text or ""))
    return " ".join(body.split()).strip()


def _stamp(value):
    """A comparable moment out of whatever the source gives.

    Discord gives a datetime, the database gives an ISO string, and a
    script may give a number. All three mean the same thing.
    """
    if value is None:
        return None
    if hasattr(value, "timestamp"):
        try:
            return float(value.timestamp())
        except (TypeError, ValueError, OSError):
            return None
    if isinstance(value, str):
        try:
            from datetime import datetime

            return datetime.fromisoformat(
                value.replace("Z", "+00:00")).timestamp()
        except (TypeError, ValueError):
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _iso(when: float) -> str:
    """A moment, the way the record writes them."""
    from datetime import datetime, timezone

    return datetime.fromtimestamp(when, tz=timezone.utc).isoformat()


async def _record_rows(scope: str) -> list:
    """Every row the room's record holds, oldest first."""
    return await storage.db_get_history_all([scope])


async def catch_up_room(channel, scope: str, *, limit: int = 300) -> dict:
    """Make the room's record match what the room actually said.

    `channel` is the Discord channel, `scope` is where the room's
    messages belong in the database. Returns what it did, so the caller
    can say so out loud.
    """
    report = {"seen": 0, "added": 0, "repaired": 0, "removed": 0,
              "unmatched": 0, "error": ""}

    # What the room actually said.
    said = []
    try:
        async for message in channel.history(limit=limit):
            if getattr(message.author, "bot", False):
                # The bot's own lines are already in the record: they were
                # written down by the turn that sent them.
                continue
            content = (message.content or "").strip()
            if not content:
                continue
            when = _stamp(getattr(message, "created_at", None))
            if when is None:
                continue
            said.append({
                "content": content,
                "key": normalise(content),
                "when": when,
                "name": plain_name(
                    getattr(message.author, "display_name", "")
                    or getattr(message.author, "name", "") or ""),
            })
    except Exception as exc:
        report["error"] = f"could not read the channel: {exc}"
        return report

    if not said:
        return report

    return await fill_in(scope, said, report)


async def plan(scope: str, said: list) -> dict:
    """What would have to be done for the record to match the room.

    Nothing is written. This is the plan the dry run prints and the
    real run follows, so the two can never disagree about what the
    catch-up does.
    """
    said = sorted(said, key=lambda item: item["when"])

    rows = await _record_rows(scope)
    people = []
    for row in rows:
        if row.get("role") != "user":
            continue
        content = (row.get("content") or "").strip()
        if not content:
            continue
        people.append({
            "id": row.get("id"),
            "content": content,
            "key": normalise(content),
            "when": _stamp(row.get("created_at")),
            "name": row.get("name") or "",
        })

    # Match them: the same words, and close enough in time.
    #
    # Each row in the record belongs to the Discord message it is
    # CLOSEST to - not to every message that could be it. That matters:
    # people say "ok" twice in a quarter of an hour, and if the first
    # "ok" claimed both rows in the record then the second "ok" would
    # find no row at all and be written down again, and the room would
    # have one "ok" too many.
    #
    # A row may still belong to a message that is already there - the
    # room used to keep both the raw message and the same message with
    # the bot's mention taken out of it - and those are the duplicates.
    by_key: dict[str, list] = {}
    for row in people:
        by_key.setdefault(row["key"], []).append(row)
    messages_by_key: dict[str, list] = {}
    for message in said:
        messages_by_key.setdefault(message["key"], []).append(message)

    matched_rows: dict[int, list] = {}
    used: set = set()
    for key, rows_for_key in by_key.items():
        candidates = messages_by_key.get(key) or []
        for row in rows_for_key:
            if row["when"] is None:
                continue
            best = None
            best_gap = None
            for message in candidates:
                gap = abs(row["when"] - message["when"])
                if gap > TOLERANCE_SECONDS:
                    continue
                if best_gap is None or gap < best_gap:
                    best = message
                    best_gap = gap
            if best is None:
                continue
            used.add(row["id"])
            matched_rows.setdefault(best["when"], []).append(row)

    # Repair: the name, and the moment it was said.
    to_patch = []
    for message in said:
        for row in matched_rows.get(message["when"]) or []:
            changes = {}
            if message["name"] and not row["name"]:
                changes["name"] = message["name"]
            if row["when"] is not None and abs(row["when"] - message["when"]) > 2:
                changes["created_at"] = _iso(message["when"])
            if changes:
                to_patch.append((row["id"], changes))

    # Add: the messages the record never had.
    missing = [message for message in said
               if message["when"] not in matched_rows]

    # Remove: a message the record kept twice.
    #
    # The room used to keep both the raw message and the same message
    # with the bot's mention taken out of it, and a room with every
    # message in it twice is a room the model reads as if everybody said
    # everything twice. The one that matches Discord's own text exactly
    # is the one that is kept.
    doubles = []
    for message in said:
        rows_for = matched_rows.get(message["when"]) or []
        if len(rows_for) < 2:
            continue
        exact = [row for row in rows_for
                 if row["content"] == message["content"]]
        keeper = (exact or rows_for)[0]
        for row in rows_for:
            if row["id"] != keeper["id"]:
                doubles.append(row["id"])

    return {
        "seen": len(said),
        "people_rows": len(people),
        "to_patch": to_patch,
        "missing": missing,
        "doubles": doubles,
        # The rows that match nothing in Discord: a message that was
        # deleted, or one the record has and Discord does not. They are
        # left alone - a word somebody said is still a word somebody
        # said - but they are counted, because a lot of them means the
        # two histories have drifted apart.
        "unmatched": len(people) - len(used),
    }


async def apply_plan(scope: str, the_plan: dict) -> dict:
    """Carry out the plan, and say what was done."""
    report = {"seen": the_plan.get("seen", 0), "added": 0, "repaired": 0,
              "removed": 0, "unmatched": the_plan.get("unmatched", 0),
              "error": "", "errors": 0}

    if not ALLOW_WRITES:
        # The plan was made, and nothing is written. This is how the
        # tests see it: the live rooms' records are not the tests' to
        # change.
        report["written"] = False
        return report

    def _fail(message):
        report["errors"] += 1
        # Every failure is counted and the first one is kept. Keeping
        # only the last one hid two hundred of them at once.
        if not report["error"]:
            report["error"] = message

    for row_id, changes in the_plan.get("to_patch") or []:
        try:
            await storage.db_patch_message(row_id, **changes)
            report["repaired"] += 1
        except Exception as exc:
            _fail(f"could not repair row {row_id}: {exc}")

    for message in the_plan.get("missing") or []:
        try:
            await storage.db_add_message_at(
                scope, "user", message["content"],
                name=message["name"] or None,
                created_at=_iso(message["when"]))
            report["added"] += 1
        except Exception as exc:
            _fail(f"could not add a message: {exc}")

    doubles = the_plan.get("doubles") or []
    if doubles:
        try:
            await storage.db_delete_messages(doubles)
            report["removed"] = len(doubles)
        except Exception as exc:
            _fail(f"could not remove the duplicates: {exc}")

    return report


async def fill_in(scope: str, said: list, report: dict = None) -> dict:
    """Put what the room said into the room's record.

    `said` is the list of messages, oldest first, each one a dict with
    `content`, `key`, `when` and `name`. This is the part that writes to
    the database, so it can be run from anywhere - from the bot when it
    comes online, or from a script that has pulled the room's history
    from Discord's API.
    """
    report = report or {"seen": 0, "added": 0, "repaired": 0, "removed": 0,
                         "unmatched": 0, "error": ""}
    if not said:
        return report
    try:
        the_plan = await plan(scope, said)
    except Exception as exc:
        report["error"] = f"could not read the record: {exc}"
        return report
    done = await apply_plan(scope, the_plan)
    done["error"] = done["error"] or report.get("error", "")
    return done
