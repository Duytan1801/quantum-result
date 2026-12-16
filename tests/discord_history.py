"""Pull a channel's history from Discord, for reading."""

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = "/home/bandoc/Downloads/discord/groq-discord-bot"
for line in open(os.path.join(ROOT, ".env")):
    line = line.strip()
    if line and "=" in line and not line.startswith("#"):
        key, value = line.split("=", 1)
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))

TOKEN = os.environ["DISCORD_TOKEN"]
API = "https://discord.com/api/v10"


def get(path, tries=6):
    url = f"{API}{path}"
    for attempt in range(tries):
        request = urllib.request.Request(url)
        request.add_header("Authorization", f"Bot {TOKEN}")
        request.add_header("User-Agent", "room-reader/1.0")
        try:
            with urllib.request.urlopen(request) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                time.sleep(float(exc.headers.get("Retry-After") or 2) + 0.5)
                continue
            if exc.code in (403, 404):
                raise SystemExit(f"Discord said {exc.code}: {exc.reason}")
            raise
        except urllib.error.URLError:
            time.sleep(2 + attempt)
    raise SystemExit("Discord did not answer")


def pull(channel_id, limit):
    out = []
    before = None
    while len(out) < limit:
        page = min(100, limit - len(out))
        query = {"limit": page}
        if before:
            query["before"] = before
        rows = get(f"/channels/{channel_id}/messages?"
                   + urllib.parse.urlencode(query))
        if not rows:
            break
        for row in rows:
            author = row.get("author") or {}
            out.append({
                "id": str(row.get("id")),
                "timestamp": row.get("timestamp"),
                "author": author.get("global_name") or author.get("username") or "",
                "author_id": str(author.get("id") or ""),
                "bot": bool(author.get("bot")),
                "content": row.get("content") or "",
                "reply_to": str((row.get("message_reference") or {}).get("message_id")
                                or "None"),
                "mentions": [str(u.get("id")) for u in (row.get("mentions") or [])],
            })
        before = rows[-1].get("id")
        if len(rows) < page:
            break
    out.reverse()
    return out


if __name__ == "__main__":
    channel_id = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    name = sys.argv[3] if len(sys.argv) > 3 else "room_full"
    rows = pull(channel_id, limit)
    with open(f"/tmp/opencode/{name}.json", "w") as handle:
        json.dump(rows, handle, ensure_ascii=False)
    humans = sum(1 for row in rows if not row.get("bot"))
    print(f"{len(rows)} messages ({humans} human) -> /tmp/opencode/{name}.json")
    if rows:
        print(f"from {rows[0]['timestamp']} to {rows[-1]['timestamp']}")