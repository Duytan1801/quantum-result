"""Isolated experiment story game: offline tests, no live DB or API calls."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiments as exp  # noqa: E402
from experiments import store, story  # noqa: E402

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


class FakeChannel:
    def __init__(self, cid):
        self.id = cid
        self.sent = []

    async def send(self, content, **kw):
        self.sent.append(content)

    async def typing(self):
        class _Ctx:
            async def __aenter__(self_inner):
                return None

            async def __aexit__(self_inner, *a):
                return None
        return _Ctx()


class FakeAuthor:
    def __init__(self, name="Damian", is_bot=False):
        self.display_name = name
        self.name = name
        self.bot = is_bot


class FakeMessage:
    def __init__(self, cid, content, who="Damian", is_bot=False):
        self.channel = FakeChannel(cid)
        self.author = FakeAuthor(who, is_bot)
        self.content = content
        self.attachments = []


class _noop_ctx:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *a):
        return None


def main():
    print("=" * 70)
    print("story state and prompts")
    print("=" * 70)
    check_true("no-choice rule in opening prompt",
               "NEVER list options/menus/trades" in story.OPENING_PROMPT)
    check_true("exact-words-are-the-bit rule present",
               "THE PLAYER'S EXACT WORDS ARE THE BIT" in story.CONTINUATION_PROMPT)
    check_true("incongruity rule present",
               "INCONGRUITY-RESOLUTION" in story.CONTINUATION_PROMPT)
    check_true("room voice baked into prompts",
               "DUMBEST" in story.REWRITE_PROMPT.upper() or "callback" in story.REWRITE_PROMPT.lower())
    check_true("canon rule in continuation prompt",
               "canon" in story.CONTINUATION_PROMPT.lower())
    check_true("no helper voice / no handles in continuation",
               "raw Discord handles" in story.CONTINUATION_PROMPT
               and "no assistant/helper voice" in story.CONTINUATION_PROMPT)
    check_true("rewrite keeps every choice",
               "keep ALL of them literally" in story.REWRITE_PROMPT)

    title, body = story.strip_title(
        "Title: The Glass Orchard\n\nThe trees here grow keys instead of fruit.")
    check("title parsed", title, "The Glass Orchard")
    check_true("body kept", "keys instead of fruit" in body)

    s = story.Story(active=True, title="The Glass Orchard")
    s.scenes.append("The trees grow keys.")
    s.choices.append({"who": "Damian", "choice": "eat a key"})
    s.scenes.append("The key unlocks your own memory.")
    s.choices.append({"who": "jade_m8", "choice": "trade it to a cat"})
    log = s.full_log()
    check_true("log is chronological",
               log.index("The trees grow keys.") < log.index("a player chose: eat a key")
               < log.index("unlocks your own memory")
               < log.index("a player chose: trade it to a cat"))
    reloaded = story.Story.from_dict(s.to_dict())
    check("state roundtrip", reloaded.choices, s.choices)

    print()
    print("=" * 70)
    print("start / continue / rewrite with fake model")
    print("=" * 70)

    async def check_flow():
        seen = []

        async def fake_complete(messages):
            seen.append(messages)
            system = messages[0]["content"]
            if "funniest possible version" in system:
                return "Title: The Glass Orchard\n\nThe trees grow keys. One of them is yours."
            if "Rewrite the whole collaborative story" in system:
                return "Title: The Glass Orchard (Final)\n\n" + (
                    "They ate a key and traded another to a cat, and the "
                    "orchard remembered everything.")
            return "The key you ate unlocks a door in your own chest, and a cat demands a toll."

        opened = await story.start_story("keys in an orchard",
                                         complete_fn=fake_complete)
        check("opening title", opened.title, "The Glass Orchard")
        check_true("premise passed to model", "keys in an orchard" in seen[0][0]["content"])
        check("opening scene has no title line",
              opened.scenes[0].startswith("Title:"), False)

        cont = await story.continue_story(opened, "Damian", "eat a key",
                                          complete_fn=fake_complete)
        check("choice recorded", cont.choices[-1]["who"], "Damian")
        check_true("continuation sees the exact choice",
                   "a player chose: eat a key" in seen[1][1]["content"])
        check_true("continuation sees earlier scene",
                   "The trees grow keys" in seen[1][1]["content"])

        rewritten = await story.rewrite_story(cont, complete_fn=fake_complete)
        check_true("rewrite returns polished prose", "Final" in rewritten)
        check_true("rewrite prompt receives every choice",
                   "eat a key" in seen[2][1]["content"])

    asyncio.run(check_flow())

    print()
    print("=" * 70)
    print("channel isolation and command flow (fake store, no DB writes)")
    print("=" * 70)

    async def check_handler():
        memory = {}
        real_load, real_save = store.load, store.save
        real_lm, real_sm = store.load_model, store.save_model
        chosen = {}
        async def fake_load(cid):
            return memory.get(cid)
        async def fake_save(cid, state):
            memory[cid] = state
        async def fake_lm(cid):
            return chosen.get(cid, "")
        async def fake_sm(cid, mid):
            chosen[cid] = mid
        store.load, store.save = fake_load, fake_save
        store.load_model, store.save_model = fake_lm, fake_sm
        real_start, real_continue, real_rewrite = (
            story.start_story, story.continue_story, story.rewrite_story)

        async def fake_start(premise="", **kw):
            return story.Story(active=True, title="Demo",
                               scenes=["Opening scene."], premise=premise)
        async def fake_continue(s, who, choice, **kw):
            s.choices.append({"who": who, "choice": choice})
            s.scenes.append(f"Because {who} chose '{choice}', the world bends.")
            return s
        async def fake_rewrite(s, **kw):
            return "Title: Demo\n\n" + "; ".join(
                c["choice"] for c in s.choices) + "."

        story.start_story, story.continue_story = fake_start, fake_continue
        story.rewrite_story = fake_rewrite
        # Avoid real HTTP typing calls.
        import experiments
        real_typing = experiments.typing_while
        experiments.typing_while = lambda ch: _noop_ctx()
        try:
            cid = "1587699017410682890"
            outside = FakeMessage("1569657875368902666", "!start")
            check("other channel untouched", await exp.handle_experiment(outside, None), False)

            bot_msg = FakeMessage(cid, "!start", is_bot=True)
            check("other bots ignored", await exp.handle_experiment(bot_msg, None), True)
            check("bot message produced nothing", len(bot_msg.channel.sent), 0)

            start = FakeMessage(cid, "!start a clockwork sea")
            check("!start consumed", await exp.handle_experiment(start, None), True)
            check_true("opening posted", "Opening scene." in start.channel.sent[0])

            choice = FakeMessage(cid, "I ride a submarine made of cheese", who="jade_m8")
            check("player choice consumed", await exp.handle_experiment(choice, None), True)
            check_true("choice treated as canon",
                       "submarine made of cheese" in choice.channel.sent[0])
            check("choice persisted", len(memory[cid]["choices"]), 1)

            status = FakeMessage(cid, "!story")
            await exp.handle_experiment(status, None)
            check_true("!story reports choice count", "1 choices" in status.channel.sent[0])

            end = FakeMessage(cid, "!end")
            check("!end consumed", await exp.handle_experiment(end, None), True)
            check_true("rewrite contains player's choice",
                       "submarine made of cheese" in end.channel.sent[0])
            check("story marked inactive", memory[cid]["active"], False)

            after = FakeMessage(cid, "random chat after end")
            check("channel stays isolated after end",
                  await exp.handle_experiment(after, None), True)
            check("no response without an active story",
                  len(after.channel.sent), 0)

            # Model picker: list, choose, and pass the choice to the story.
            import models
            real_avail, real_resolve = models.available, models.resolve
            models.available = lambda: ["nvidia/nemotron-3.5-super-vl-120b-a12b",
                                        "qwen/qwen4-35b-a3b"]
            models.resolve = lambda s: "qwen/qwen4-35b-a3b"
            seen_models = []

            async def fstart2(premise="", model="", **kw):
                seen_models.append(model)
                return story.Story(active=True, title="Picked",
                                   scenes=["Scene with chosen model."])
            story.start_story = fstart2
            try:
                lst = FakeMessage(cid, "!model")
                await exp.handle_experiment(lst, None)
                check_true("!model lists numbered models",
                           "`!model 1`" in lst.channel.sent[0])
                pick = FakeMessage(cid, "!model 2")
                await exp.handle_experiment(pick, None)
                check_true("!model <n> confirms the choice",
                           "qwen/qwen4-35b-a3b" in pick.channel.sent[0])
                st2 = FakeMessage(cid, "!start again")
                await exp.handle_experiment(st2, None)
                check("chosen model passed to story generation",
                      seen_models, ["qwen/qwen4-35b-a3b"])
            finally:
                models.available, models.resolve = real_avail, real_resolve

        finally:
            store.load, store.save = real_load, real_save
            store.load_model, store.save_model = real_lm, real_sm
            story.start_story, story.continue_story = real_start, real_continue
            story.rewrite_story = real_rewrite
            experiments.typing_while = real_typing

    asyncio.run(check_handler())


main()

print()
print("=" * 70)
print(f"{PASSED}/{PASSED + len(FAILED)} checks passed")
if FAILED:
    for f in FAILED:
        print(f"  FAILED: {f}")
    sys.exit(1)
print("ALL GREEN")
