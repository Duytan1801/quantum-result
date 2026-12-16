"""The environment the tests run in.

The tests need real keys - the bot talks to a real model and a real
database - but a key does not belong in a file that goes up to GitHub.
So they are read from the environment, and the .env file is loaded if
there is one, the same way the bot loads it.

    export NVIDIA_API_KEY=... SUPABASE_KEY=... KAGGLE_API_TOKEN=...
    python tests/regress.py

A test that needs a key and cannot find it says so and stops, rather
than failing in a way that looks like a bug in the bot.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_dotenv() -> None:
    """Read the .env file, if there is one. Nothing is overwritten."""
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def need(*names: str) -> None:
    """Stop with a clear message if a key the test needs is missing."""
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        sys.exit(
            "these environment variables are not set: "
            + ", ".join(missing)
            + "\nSet them, or put them in a .env file next to the bot, and "
            "run the test again."
        )


def isolate_proactive_state() -> None:
    """Keep the tests away from the bot's live record of its own behaviour.

    That record lives in the live database, under a scope of its own, and
    a test that writes it writes over what the live bot is doing: the
    language somebody asked for, the count of lines nobody answered, the
    time of the last line, the subjects it has already had.

    It happened. The room's own record had a language from 1970 and a
    counter of one, both of them a test's values, and the bot's behaviour
    followed the test instead of the room - the count of lines nobody
    answered was the test's, the language was the test's, and the day
    counter was the test's.

    So the tests get a store of their own, in memory. The real functions
    are kept as `storage._real_db_get_proactive_state` and
    `storage._real_db_set_proactive_state` for a test that wants to check
    them against the real database.
    """
    import storage

    if getattr(storage, "_proactive_state_isolated", False):
        return
    storage._real_db_get_proactive_state = storage.db_get_proactive_state
    storage._real_db_set_proactive_state = storage.db_set_proactive_state
    store: dict[str, dict] = {}

    async def _get(channel_id):
        return dict(store.get(str(channel_id)) or {})

    async def _set(channel_id, fields):
        store[str(channel_id)] = {str(k): str(v)
                                  for k, v in (fields or {}).items()}

    storage.db_get_proactive_state = _get
    storage.db_set_proactive_state = _set
    storage._proactive_state_isolated = True


def isolate_room_record() -> None:
    """Keep the tests away from the live rooms' records.

    The catch-up fills a room's record in from Discord's own history of
    the channel, and it writes to the live database when it does it. A
    test that reached it would rewrite the room's own memory - putting
    messages back that the room has moved on from, and taking the names
    off rows the live bot has just written.

    So the plan can still be made and printed - which is what a test
    wants to look at - and nothing is written.
    """
    import catchup

    catchup.ALLOW_WRITES = False


load_dotenv()
isolate_proactive_state()
isolate_room_record()
