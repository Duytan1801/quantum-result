"""Does the bot recognise its own unprompted line when asked about it?

The fix is small: a line the bot starts by itself is now written into the
room's record, so it is there when somebody asks "what did you just
say?". This checks the whole path against the real database and the real
model:

  1. the line is written the way the proactive tick writes it;
  2. it comes back when the room is read;
  3. it reaches the model as part of the conversation; and
  4. the model, asked what it said, says it - instead of saying it does
     not remember.

The room used for this is a scratch scope, so the real room is not
touched.

    python tests/live_recall.py
"""

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import ROOT  # noqa: E402

sys.path.insert(0, ROOT)

for line in open(os.path.join(ROOT, ".env")):
    line = line.strip()
    if line and "=" in line and not line.startswith("#"):
        key, value = line.split("=", 1)
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))

import modelcall  # noqa: E402
from config import provider_chain  # noqa: E402
from context import history_to_messages, sanitize_history, strip_tool_rows  # noqa: E402
from prompts import turn_note  # noqa: E402
from storage import db_add_message, db_get_history_all  # noqa: E402

SCOPE = "channel:recall-test"

# A line the bot might start by itself, and a question about it later.
SAID = ("để cái gemini đổi tên liên hồi thế này thật sự là mất tập trung quá")
BEFORE = "ê mày lại đổi tên gemini nữa hả, cứ đổi hoài"
ASKED = "mày vừa nói gì vậy?"


async def main():
    from proactive import remember_said

    # 1. The line is written the way the proactive tick writes it.
    await remember_said(SCOPE.split(":", 1)[1], SAID)
    print(f"wrote the line into {SCOPE}")

    # 2. It comes back when the room is read.
    rows = await db_get_history_all([SCOPE])
    rows = sanitize_history(strip_tool_rows(rows))
    contents = [r.get("content") for r in rows]
    print(f"the scope holds {len(rows)} rows")
    if SAID not in contents:
        print("FAIL: the line is not in the record")
        return
    print("ok: the line is in the record")

    # 3. It reaches the model as part of the conversation.
    await db_add_message(SCOPE, "user", BEFORE)
    rows = await db_get_history_all([SCOPE])
    rows = sanitize_history(strip_tool_rows(rows))
    messages = history_to_messages(rows)
    roles = [m.get("role") for m in messages]
    print(f"the conversation the model sees: {roles}")
    if "assistant" not in roles:
        print("FAIL: the model would not see the line as its own")
        return
    print("ok: the model sees the line as something it said")

    # 4. The model is asked what it said.
    client, model = provider_chain()[0][1], provider_chain()[0][2]
    print(f"model: {model}\n")

    request = [{"role": "system", "content": (
        "You are Lain, a bot in a Discord channel. The conversation below is "
        "the room as it was, including the messages you posted on your own, "
        "without anybody asking. You speak the way this room speaks: short, "
        "casual Vietnamese, no greeting and no sign-off.")}]
    request.extend(messages)
    request.append({"role": "system", "content": turn_note()})
    request.append({"role": "user", "content": ASKED})

    answer = ""
    for _name, _client, _model in provider_chain():
        try:
            answer = await modelcall.complete(
                _client, _model, request, provider=_name, thinking=True,
                max_tokens=600, temperature=0.6, top_p=0.95, extra_body=None,
                retries=2)
        except Exception as exc:
            print(f"  {_name} failed: {exc}")
            continue
        if answer:
            break

    print()
    print("the question:", ASKED)
    print("the answer:  ", (answer or "").strip()[:600])
    print()

    # The test: does the answer contain the line the bot said? A few
    # words of it are enough - the model does not have to quote it word
    # for word.
    words = [w for w in SAID.lower().split() if len(w) > 3]
    hit = sum(1 for w in words if w in (answer or "").lower())
    print(f"{hit} of {len(words)} of the words of the line are in the answer")
    if hit >= 2:
        print("PASS: the bot recognised its own line")
    else:
        print("FAIL: the bot did not recognise its own line")

    # The control: the same question, without the line in the record. A
    # model that answers this one just as well is not reading the room -
    # it is being agreeable, and the test above would prove nothing.
    without = [m for m in messages
               if "gemini đổi tên liên hồi" not in (m.get("content") or "")]
    control_request = list(request)
    control_request = [control_request[0]] + without + control_request[-2:]
    control = ""
    for _name, _client, _model in provider_chain():
        try:
            control = await modelcall.complete(
                _client, _model, control_request, provider=_name,
                thinking=True, max_tokens=600, temperature=0.6, top_p=0.95,
                extra_body=None, retries=2)
        except Exception as exc:
            print(f"  {_name} failed: {exc}")
            continue
        if control:
            break

    print()
    print("the control (the line is not in the record):")
    print("the answer:  ", (control or "").strip()[:600])
    control_hit = sum(1 for w in words if w in (control or "").lower())
    print(f"{control_hit} of {len(words)} of the words of the line are in it")
    if control_hit < hit:
        print("PASS: the line in the record is what made the difference")
    else:
        print("INCONCLUSIVE: the model would have said it anyway")

    # The scratch rows go, so the test leaves nothing behind.
    await clean_up()


async def clean_up():
    import urllib.parse
    import urllib.request

    url = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1/conversation_history"
    key = os.environ["SUPABASE_KEY"]
    query = urllib.parse.urlencode({"user_id": "eq." + SCOPE})
    request = urllib.request.Request(f"{url}?{query}", method="DELETE")
    request.add_header("apikey", key)
    request.add_header("Authorization", f"Bearer {key}")
    request.add_header("Prefer", "return=representation")
    with urllib.request.urlopen(request) as response:
        gone = json.loads(response.read().decode())
    print(f"\nremoved the {len(gone)} scratch rows")


asyncio.run(main())
