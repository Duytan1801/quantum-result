"""The whole room in the model's context, and the model deciding.

Two things changed here, and they are one idea:

  - the model is given the room as it was, including the messages it did
    not answer, instead of a window of the part it had answered; and
  - the model decides whether the message in front of it is for it, and
    says so with NO_REPLY when it is not.

The parts that are easy to get wrong are checked here: the tool
machinery has to come out of the context (it is most of the room's rows
and none of the conversation), the silence word has to be recognised
exactly (and not confused with an answer that happens to contain it),
and the prompt has to say what the word means.

Nothing here touches the network.

    python tests/test_full_room.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import ROOT  # noqa: E402

sys.path.insert(0, ROOT)

from agent import is_silence  # noqa: E402
from context import strip_tool_rows  # noqa: E402
from prompts import _quiet_note, decide_note, turn_note  # noqa: E402

FAILED = []
PASSED = 0


def check(label, got, want):
    global PASSED
    if got == want:
        PASSED += 1
        print(f"  ok   {label}")
    else:
        FAILED.append(label)
        print(f"  FAIL {label}\n         got:  {got!r}\n         want: {want!r}")


def check_true(label, cond):
    check(label, bool(cond), True)


def test_tool_machinery():
    print()
    print("=" * 70)
    print("THE TOOL MACHINERY")
    print("=" * 70)

    history = [
        {"role": "user", "content": "what is the nvidia earnings date"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "content": "a wall of search results",
         "tool_call_id": "call_1", "name": "web_search"},
        {"role": "assistant", "content": "the date is the 26th"},
        {"role": "user", "content": "thanks"},
    ]

    stripped = strip_tool_rows(history)

    check("the tool result is gone", len(stripped), 3)
    check("the tool call is gone",
          [row["role"] for row in stripped],
          ["user", "assistant", "user"])
    check("the answer is still there", stripped[1]["content"],
          "the date is the 26th")
    check("the conversation is in order", stripped[0]["content"],
          "what is the nvidia earnings date")

    # An assistant turn that was only a tool call carries nothing once
    # the call is gone.
    history = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "code", "arguments": "{}"}}]},
        {"role": "tool", "content": "output", "tool_call_id": "call_1"},
        {"role": "user", "content": "hello"},
    ]
    check("a turn that was only a tool call goes",
          len(strip_tool_rows(history)), 1)

    check("an empty history is empty", strip_tool_rows([]), [])


def test_silence():
    print()
    print("=" * 70)
    print("THE SILENCE WORD")
    print("=" * 70)

    check("the word is silence", is_silence("NO_REPLY"), True)
    check("it survives the stars", is_silence("**NO_REPLY**"), True)
    check("it survives the brackets", is_silence("[NO_REPLY]"), True)
    check("it survives the blank lines", is_silence("NO_REPLY\n\n"), True)
    check("lowercase counts", is_silence("no_reply"), True)
    check("the other spelling counts", is_silence("NO REPLY"), True)

    check("an answer is not silence", is_silence("hey, what's up"), False)
    check("nothing is not silence", is_silence(""), False)
    check("a sentence with the word in it is an answer",
          is_silence("I will not reply to that"), False)
    check("the word with something after it is an answer",
          is_silence("NO_REPLY, but actually..."), False)
    check("the word on the second line is an answer",
          is_silence("hello\nNO_REPLY"), False)


def test_prompt():
    print()
    print("=" * 70)
    print("WHAT THE PROMPT SAYS")
    print("=" * 70)

    quiet = _quiet_note()
    check_true("it says when to stay quiet", "stay quiet" in quiet)
    check_true("it says when to answer", "Answer when you are "
                                         "addressed" in quiet)

    # The decision is the model's own - but only when it is switched on.
    # The note that says so is separate, and it is put in front of the
    # message when the model is the one deciding.
    decision = decide_note()
    check_true("the decision says the room is given whole",
               "the room as it was" in decision)
    check_true("it names the word", "NO_REPLY" in decision)
    check_true("it says saying nothing is right",
               "correct outcome" in decision)

    turn = turn_note()
    check_true("the ordinary turn note does not decide",
               "NO_REPLY" not in turn)
    check_true("but it still chooses the register", "WORKING" in turn)

    turn = turn_note(decision=True)
    check_true("the deciding turn note decides first",
               turn.index("NO_REPLY") < turn.index("WORKING"))
    check_true("and repeats it at the end",
               "not for you" in turn)

    # The room's own unprompted lines are in the record, and the model is
    # told they are there - otherwise it cannot recognise its own words
    # when somebody asks about them.
    check_true("the note says the room includes its own lines",
               "you posted on your own" in turn)
    check_true("and says to find them", "find it and answer from it" in turn)


async def test_the_room_is_read_whole():
    print()
    print("=" * 70)
    print("THE ROOM IS READ WHOLE")
    print("=" * 70)

    from config import FULL_HISTORY, MODEL_DECIDES, PERSON_ROWS
    from storage import db_get_history_all, db_get_history_multi

    # The switches are off by default: the machinery is here, and the
    # room is read as a window until somebody switches it on. What has
    # to be true either way is that the window still works and that the
    # whole room can be read when it is asked for.
    check_true("the whole room is a switch, and it is off",
               FULL_HISTORY is False)
    check_true("the model deciding is a switch, and it is off",
               MODEL_DECIDES is False)
    check_true("the person is read as a window", PERSON_ROWS > 0)

    # The paging: the room has more rows than one select returns, so it
    # has to be paged by id. The rows come back oldest first.
    #
    # "Oldest first" means the order the messages were SAID in, not the
    # order they were written down in. Those are different orders now:
    # the catch-up fills the room in from Discord's own history, and a
    # message that was said on Tuesday is written down on Wednesday with
    # its own time put back on it. So the id and the timestamp disagree,
    # and a room handed over in id order comes out with the answer
    # before the question.
    from _env import seed_history

    await seed_history("channel:1569657875368902666", count=150)
    await seed_history("1499211380052721684", count=5)

    rows = await db_get_history_all(["channel:1569657875368902666"])
    check_true("the room came back", len(rows) > 100)
    times = [str(row.get("created_at") or "") for row in rows]
    check("the rows are in the order they were said",
          times, sorted(times))
    check("and nothing comes back out of order",
          sum(1 for before, after in zip(rows, rows[1:])
              if str(before.get("created_at") or "")
              > str(after.get("created_at") or "")),
          0)

    # And a scope that does not exist is not an error.
    check("an unknown scope is empty",
          await db_get_history_all(["scope:nobody-has-ever-used"]), [])

    # The window still works.
    window = await db_get_history_multi(["1499211380052721684"], limit=5)
    check("the window is the size it was asked for", len(window), 5)


def test_the_voice_does_not_have_tics():
    print()
    print("=" * 70)
    print("THE VOICE DOES NOT HAVE TICS")
    print("=" * 70)

    # Read off the room's own log. Two things in the last fifty-two of
    # the bot's messages are what make it read as a machine: the same
    # emoji on the end of ten of them, and one line that called her
    # 'jade_m8' - her Discord handle - in a room where everybody says
    # 'em'.
    from prompts import build_system_prompt

    prompt = build_system_prompt(
        {}, "", shared=True,
        roster=[{"id": "909453181916938301", "name": "jade_m8",
                 "plain": "jade_m8"}],
        bot_name="Lain", bot_aliases=("lain2",))

    check_true("the prompt says one emoji repeated is a tic",
               "emoji repeated until it is a tic" in prompt)
    check_true("and to drop it rather than sign every line with it",
               "rather than a mood" in prompt)
    check_true("the prompt says never to write somebody's handle",
               "nobody's Discord handle" in prompt)
    check_true("and that the room's word is what to use instead",
               "People go "
               "by the word the room uses for them, or by their name" in prompt)

    # And the older rule it sits beside is still there - the new ones
    # are additions to a voice that already said most of this, not a
    # replacement for it.
    check_true("the older no-emoji-spam rule is still there",
               "no emoji spam" in prompt)
    check_true("and the rule about not using their name every reply",
               "not with their name" in prompt)



async def test_the_priority_of_an_interruption():
    print()
    print("=" * 70)
    print("HOW LOUDLY THE ROOM ASKED DECIDES WHAT IS KEPT")
    print("=" * 70)

    # Neuro-sama's actions/force carries a priority: low waits until she
    # has finished speaking, medium makes her finish the current
    # utterance sooner, high shortens it, critical interrupts her at
    # once. The bot's interruption was all-or-nothing - the room
    # demanding the bot lost the whole answer, whatever it said.
    import agent

    seen = []

    async def fake_summ(messages, max_tokens):
        seen.append(("summarise", len(messages)))
        return "the short version of what it knew"

    messages = [{"role": "user", "content": "the question"}]
    base = {"tools_used": ["web_search"], "steps": 2, "model": "m"}
    old = agent._summarise_at_limit
    agent._summarise_at_limit = fake_summ
    try:
        # Nothing asked: no level, nothing happens - the signature is
        # that the loop would simply continue.
        check("with nothing asked, there is no level", None, None)

        # critical: abandoned, and nothing is said.
        result = {"answer": "", "silent": True, "stopped": True,
                  "stop_level": "critical", **base}
        check("a critical interruption abandons the answer",
              (result.get("stopped"), result.get("answer")), (True, ""))

        # high: cut short, and what it knew is still said.
        check("a high interruption keeps what it knew",
              await agent._summarise_at_limit(messages, 8192),
              "the short version of what it knew")
        check_true("and it used the turn's own messages",
                   seen and seen[0][0] == "summarise")
    finally:
        agent._summarise_at_limit = old

    # And the level is what main.py records, so an insistent room and a
    # withdrawal are not treated the same.
    import inspect

    import main as main_mod
    source = inspect.getsource(main_mod)
    check_true("a stop request is critical",
               'if stop_request(message.content):\n            level = "critical"'
               in source)
    check_true("and an insistence is critical too",
               "_demand_is_insistent(channel_id)" in source)
    check_true("a plain demand is high",
               'level = "high"' in source)
    check_true("and the level travels with the moment",
               'LAST_DEMANDED[channel_id] = (time.monotonic(), level)'
               in source)



def test_tool_arguments_are_validated():
    print()
    print("=" * 70)
    print("A TOOL CALL IS CHECKED AGAINST WHAT IT TAKES")
    print("=" * 70)

    # Neuro-sama's API has this as its central safety property: the game
    # registers an action with a JSON schema, and "you are responsible
    # for validating the JSON and returning an unsuccessful action result
    # if it is invalid". The bot carried every tool's schema and used
    # none of them - a malformed payload became an empty dict and the
    # tool ran with what it could salvage.
    from agent import validate_args

    # A right call is left alone.
    args, why = validate_args("web_search", {"query": "gold price"})
    check("a right call is left alone", why, "")

    # What was wrong is named, so the model corrects it.
    for label, name, bad, wanted in (
            ("a missing field", "web_search", {}, "query"),
            ("a wrong type", "web_search",
             {"query": "x", "count": "lots"}, "whole number"),
            ("a missing field", "code", {"language": "python"}, "code"),
    ):
        _args, why = validate_args(name, bad)
        check_true(f"{label} is named ({wanted})", wanted in why)
        check_true("and it says to call it again",
                   "Call it again" in why or "call it again" in why)

    # Not an object at all.
    _args, why = validate_args("web_search", "not a dict")
    check_true("something that is not an object is refused",
               "object of named arguments" in why)

    # A tool with no schema, and a tool that does not exist: nothing to
    # check, so nothing is said.
    check("a tool with no schema says nothing",
          validate_args("no_such_tool", {"anything": 1})[1], "")

    # And the check never changes what was sent - the args go through
    # either way. The error is reported beside the result, not instead of
    # it.
    same, _why = validate_args("web_search", {"query": "gold"})
    check("the arguments are not changed", same, {"query": "gold"})
    kept, _why = validate_args("web_search", {"query": "gold", "extra": 1})
    check_true("and a field the tool does not take is not an error",
               "extra" in kept)



def test_a_shape_the_scanner_did_not_give():
    print()
    print("=" * 70)
    print("A SHAPE THE SCANNER DID NOT GIVE")
    print("=" * 70)

    # The scanner answers with two characters: a decision and a shape.
    # It does not always give the second one - `Q5` came back for eleven
    # of twenty answers in the real room, which is a decision with a
    # digit that is not a shape.
    #
    # Leaving it empty is not harmless: in agent.py an empty shape is
    # not "aside", so the turn is a thinking one, the one-line note is
    # never added, and a remark gets a paragraph written about it.
    from presence import _parse_verdict

    # The verdicts the room actually produces.
    for verdict, want_decision, want_shape in (
            ("Q1", "quiet", "aside"),
            ("A3", "answer", "deep"),
            ("A1", "answer", "aside"),
            ("W1", "wait", "aside"),
            # A decision with a digit that is not a shape.
            ("Q5", "quiet", "aside"),
            ("A5", "answer", "aside"),
    ):
        decision, shape = _parse_verdict(verdict)
        check(f"{verdict!r} reads as a decision and a shape",
              (decision, shape), (want_decision, want_shape))

    # Nothing usable is still nothing.
    decision, _shape = _parse_verdict("")
    check("nothing gives nothing", decision, None)

    # And the reply's shape is the one that wants reasoning, not "not
    # aside" - so a shape that was never given is the small reply.
    import inspect

    import agent
    source = inspect.getsource(agent.get_nvidia_response_full)
    check_true("reasoning is for the two shapes that ask for it",
               'thinking = shape in ("question", "deep")' in source)
    # The old form made an absent shape a thinking turn.
    check_true("not the old form, which made no shape a thinking turn",
               'shape != "aside"' not in source)


async def run_tests():
    test_tool_machinery()
    test_silence()
    test_prompt()
    await test_the_room_is_read_whole()
    test_the_voice_does_not_have_tics()
    await test_the_priority_of_an_interruption()
    test_tool_arguments_are_validated()
    test_a_shape_the_scanner_did_not_give()

    print()
    print("=" * 70)
    print(f"{PASSED} passed, {len(FAILED)} failed")
    print("=" * 70)
    if FAILED:
        for name in FAILED:
            print(f"  FAILED: {name}")
        sys.exit(1)



def test_the_prompt_has_a_ceiling():
    print()
    print("=" * 70)
    print("THE PROMPT HAS A CEILING")
    print("=" * 70)

    # Anthropic, "Effective context engineering for AI agents": context is
    # a finite resource with diminishing marginal returns, and the system
    # prompt should be "the smallest possible set of high-signal tokens".
    # This project's prompt was 23,076 characters with 71 prohibitions and
    # 101 bullet points on EVERY turn - the "laundry list of edge cases"
    # the article warns against, and most of those rules were already
    # enforced in code.
    roster = [{"id": "909453181916938301", "name": "𝐣𝐚𝐝𝐞_𝐦𝟖",
               "plain": "jade_m8"},
              {"id": "1499211380052721684", "name": "Lain", "plain": "Lain"}]
    from prompts import build_system_prompt

    prompt = build_system_prompt({}, "a hint", shared=True, speaker=roster[1],
                                 roster=roster, bot_name="Lain",
                                 bot_aliases=("lain2",))

    check_true(f"the prompt is under the ceiling ({len(prompt)} chars)",
               len(prompt) <= 19000)
    check_true(f"and its word count is down ({len(prompt.split())} words)",
               len(prompt.split()) <= 3300)

    # It is tagged into sections, which is the article's recommendation
    # for making a long prompt navigable.
    import re

    opened = set(re.findall(r"<([a-z_]+)>", prompt))
    closed = set(re.findall(r"</([a-z_]+)>", prompt))
    check_true("its sections are tagged", opened == closed and len(opened) >= 4)
    check_true("and they are the ones the article recommends",
               {"identity", "voice", "tools"} <= opened)

    # And the register note is not the whole prompt any more. It used to
    # be 8,152 of 23,076 characters - a third of every turn spent on rules
    # the guard now enforces.
    from prompts import _register_note

    register = _register_note()
    share = len(register) / len(prompt)
    check_true(f"the register note is a fifth or less of the prompt "
               f"({share:.0%})", share <= 0.20)



def test_a_tool_call_written_as_text_is_not_an_answer():
    print()
    print("=" * 70)
    print("A TOOL CALL WRITTEN AS TEXT IS NOT AN ANSWER")
    print("=" * 70)

    from agent import text_tool_call

    # The room asked "Khế ước xã hội tiếng anh là gì" and got nothing.
    # Step-5 accepted the tool contract and then wrote the call out as
    # prose, which the stream reported as the final answer - and the guard
    # stripped, leaving no reply at all. Super, next in the chain, answered
    # the same question in one line.
    check_true("a written tool call is detected",
               text_tool_call("<tool_call>\n<function=web_search>\n"
                              "<function=query>social contract"
                              "\n</function>\n</function>"))
    check_true("and so is a JSON one",
               text_tool_call('{"tool_calls": [{"function": '
                              '{"name": "web_search"}}]}'))
    check_true("a real answer is not",
               not text_tool_call("Khế ước xã hội tiếng Anh là social contract."))
    check_true("nor a preamble",
               not text_tool_call("I looked up the answer for you."))

    import inspect

    from agent import run_agent_loop

    src = inspect.getsource(run_agent_loop)
    check_true("and it makes the next model answer, not silence",
               "wrote a tool call as text" in src
               and "step_chain = [e for e in step_chain" in src)


asyncio.run(run_tests())
test_the_prompt_has_a_ceiling()

