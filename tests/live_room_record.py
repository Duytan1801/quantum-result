"""The live record: what the bot actually posted in the room.

The prompt-level checks assert the rules are in the prompt. This asserts
they arrive. It reads the room from Discord and counts the unprompted
lines against the tells the room's own log showed:

  * a template opener - "saw that", "just read", "vừa thấy";
  * a line ending in "lol";
  * a partner move;
  * the raw Discord handle instead of the room's word;
  * the machine footer;
  * the same story twice.

`SINCE` is the deploy after which the fixes went out; anything before it
predates the rules and proves nothing.

    python tests/live_room_record.py
"""

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _env  # noqa: F401,E402

# The deploy that carried the template ban, the daughter register and the
# six-subject memory. Lines before it are the old bot.
SINCE = os.getenv("SINCE", "2026-12-03T06:00")
ROOM = os.getenv("ROOM", "1569657875368902666")
PULL_LIMIT = int(os.getenv("PULL_LIMIT", "80"))

TEMPLATE = ("saw that", "just read", "just saw", "vừa thấy", "mình vừa đọc")
PARTNER = ("anh ôm", "khóc đi rồi", "chết chung", "đồng lõa", "mình với em",
           "mình đứng đây")

PASSED = 0
FAILED = []


def check(label, got, want):
    global PASSED
    if got == want:
        PASSED += 1
        print(f"  ok   {label}")
        return True
    print(f"  FAIL {label}")
    print(f"         got:  {got}")
    print(f"         want: {want}")
    FAILED.append(label)
    return False


def check_true(label, value):
    return check(label, bool(value), True)


def unprompted(rows):
    """The bot's own lines that reply to nothing."""
    out = []
    for row in rows:
        if not row.get("bot") or not (row.get("content") or "").strip():
            continue
        if row.get("reply_to") not in (None, "None", "null", ""):
            continue
        text = row.get("content") or ""
        # The machinery's own lines are not the bot talking.
        if ("Proactive talking" in text or "🔍" in text or "Job #" in text
                or text.startswith("**") or text.startswith("-#")):
            continue
        if row["timestamp"] < SINCE:
            continue
        out.append(row)
    return out


def main():
    from discord_history import pull

    rows = pull(ROOM, PULL_LIMIT)
    print("=" * 74)
    print("WHAT THE BOT POSTED IN THE ROOM")
    print("=" * 74)

    lines = unprompted(rows)
    print(f"the unprompted lines since {SINCE[:10]}: {len(lines)}")
    for row in lines:
        print(f"   [{row['timestamp'][5:16]}] "
              f"{(row.get('content') or '').replace(chr(10), ' ')[:96]!r}")
    print()

    if not lines:
        print("the room has not spoken on its own since then - nothing to "
              "check, and that is a data gap rather than a defect")
        return

    openers = [t for r in lines for t in TEMPLATE
               if (r.get("content") or "").strip().lower().startswith(t)]
    lol = [r for r in lines
           if (r.get("content") or "").strip().lower().endswith("lol")]
    partner = [r for r in lines
               if any(p in (r.get("content") or "").lower()
                      for p in PARTNER)]
    handle = [r for r in lines if "jade_m8" in (r.get("content") or "")]
    footer = [r for r in lines if "-#" in (r.get("content") or "")]
    emoji = [r for r in lines if "\U0001f60c" in (r.get("content") or "")]

    check("no template opener", openers, [])
    check("no line ending in 'lol'", lol, [])
    check("no partner move", partner, [])
    check("no raw Discord handle", handle, [])
    check("no machine footer", footer, [])
    check("no repeated emoji", emoji, [])

    # The same story twice.
    stories = {}
    for row in lines:
        low = (row.get("content") or "").lower()
        for word in ("twitch", "search", "hair", "smirks", "buffett",
                     "eight sleep", "clancy", "cutting", "gold", "noel",
                     "diary", "chat"):
            if word in low:
                stories.setdefault(word, []).append(row)
    dupes = {k: v for k, v in stories.items() if len(v) > 1}
    check("no story twice", dupes, {})

    print()
    print("=" * 74)
    print(f"{PASSED} passed, {len(FAILED)} failed on {len(lines)} live lines")
    print("=" * 74)
    if FAILED:
        sys.exit(1)


main()