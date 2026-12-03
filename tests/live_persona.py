"""The daughter register, generated rather than asserted.

Asserting the rules are in the prompt is not the same as the rules
working. The template ban was in the prompt and it produced "saw that"
sixteen times out of thirty-five - because the ban arrived beside the
news source only, and most of those lines came off a path that never saw
it.

So this builds the line the way `write_line` builds it - the same
`build_proactive_prompt` for the system, the same `build_proactive_turn`
for the user, the same model on the same chain - and asks the questions
that matter about what came back:

  * is it in the daughter register, or one of the partner moves;
  * does it open by announcing that something was read;
  * does it end with "lol".

Run it as part of the live suite:

    python tests/live_persona.py
"""

import asyncio
import os
import sys

sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot")
sys.path.insert(0, "/home/bandoc/Downloads/discord/groq-discord-bot/tests")

import _env  # noqa

import modelcall  # noqa
import prompts  # noqa
from config import provider_chain  # noqa

ROSTER = [{"id": "909453181916938301", "name": "jade_m8", "plain": "jade_m8"},
          {"id": "1499211380052721684", "name": "Lain", "plain": "Lain"}]

# The moments that produced partner lines in the room's own log, and the
# moment the template ban was written for. Each is the room as it was.
CASES = [
    ("Jade being upset - the log's partner line",
     "Jade's feeling of being left waiting",
     [("jade_m8", "i have to wait 10+ hours like usual =)))"),
      ("jade_m8", "im just used to his active message, now im dependant on it")],
     "follow_up"),
    ("Jade working too late - the log's other warm line",
     "Jade has been up all night studying",
     [("jade_m8", "sao deadline nó lùi hoài vậy"),
      ("jade_m8", "năm nay học nhiều quá trời luon")],
     "check_in"),
    ("Something she read - the line the template ban was written for",
     "the Eight Sleep smart bed firmware story",
     [("jade_m8", "ngu it qua mai con thi nua")],
     "join"),
]

# The partner moves the room's log actually produced, and the shapes the
# ban names. A line with one of these in it is the bug, not a judgement
# call.
PARTNER = ("anh ôm", "khóc đi rồi", "chết chung", "đồng lõa", "mình với em",
           "mình đứng đây", "om em", "ô em")
TEMPLATE = ("saw that", "just read", "just saw", "vừa thấy", "mình vừa đọc")

PASSED = 0
TOTAL = 0


def check(label, got, want):
    global PASSED, TOTAL
    TOTAL += 1
    if got == want:
        PASSED += 1
        print(f"  ok   {label}")
        return True
    print(f"  FAIL {label}")
    print(f"         got:  {got}")
    print(f"         want: {want}")
    return False


async def write(kind, target, lines, client, model, provider):
    """One unprompted line, exactly as write_line writes it."""
    system = prompts.build_proactive_prompt(
        {}, shared=True, roster=ROSTER, bot_name="Lain",
        bot_aliases=("lain2",),
        voice_lines=[said for who, said in lines if who != "the bot"],
        kind=kind, target=target, news=None, found="",
        language="", said_before=[])
    turn = prompts.build_proactive_turn(
        bot_name="Lain", news=None, found="", target=target, lines=lines,
        avoid="")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": turn}]
    try:
        out = await modelcall.complete(client, model, messages,
                                       provider=provider, thinking=False,
                                       temperature=0.8, max_tokens=300)
    except Exception as exc:
        return f"(the call failed: {str(exc)[:110]})"
    return (out or "").strip()


async def main():
    chain = provider_chain()
    client, model, provider = chain[0][1], chain[0][2], chain[0][0]
    print("=" * 74)
    print("THE DAUGHTER REGISTER, GENERATED")
    print(f"the model: {provider}/{model}")
    print("=" * 74)

    for label, target, lines, kind in CASES:
        print()
        print(label)
        for who, said in lines:
            print(f"   {who:>10}: {said[:56]!r}")

        text = await write(kind, target, lines, client, model, provider)
        await asyncio.sleep(4)
        first = (text or "").splitlines()[0].strip() if text else "(nothing)"
        low = first.lower()

        print(f"   the line: {first!r}")
        partner = [p for p in PARTNER if p in low]
        template = [t for t in TEMPLATE if low.startswith(t)]
        check("no partner move in it", partner, [])
        check("no template opener on it", template, [])
        check("it does not end with 'lol'",
              low.rstrip().endswith("lol"), False)
        check("and something came back at all",
              bool(first) and first != "(nothing)", True)

    print()
    print("=" * 74)
    print(f"{PASSED}/{TOTAL} checks passed")
    print("=" * 74)


asyncio.run(main())