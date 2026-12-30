"""Isolated experiment games for #experimenting.

Everything the game needs lives in this folder. To remove or migrate it:
delete `experiments/` and the single hook in `main.py` marked
`# experiments: single hook`. No other bot behaviour depends on it.
"""

import asyncio

from discord_utils import send_long, typing_while

from . import store, story

# Only this channel runs the story game. It is deliberately outside the
# proactive chat-channel list so the detector never touches it.
EXPERIMENT_CHANNEL_IDS = frozenset({"1587699017410682890"})
COMMANDS = ("!start", "!end", "!story", "!model")

_LOCKS: dict[str, asyncio.Lock] = {}


def _lock(channel_id: str) -> asyncio.Lock:
    return _LOCKS.setdefault(channel_id, asyncio.Lock())


async def handle_experiment(message, bot) -> bool:
    """Handle a message in an experiment channel. Returns True if consumed."""
    cid = str(getattr(message.channel, "id", "") or "")
    if cid not in EXPERIMENT_CHANNEL_IDS:
        return False
    if getattr(message.author, "bot", False):
        return True

    content = (message.content or "").strip()
    who = (getattr(message.author, "display_name", None)
           or getattr(message.author, "name", "player"))

    async with _lock(cid):
        state = story.Story.from_dict(await store.load(cid))
        model = await store.load_model(cid)

        if content.startswith("!model"):
            import models

            arg = content[len("!model"):].strip()
            if not arg or arg.lower() == "list":
                ids = models.available()
                lines = [f"`!model {i}` - {models.describe(m)}"
                         for i, m in enumerate(ids, start=1)]
                current = model or "default (Super VL)"
                await send_long(
                    message.channel,
                    "Story model: " + current + "\n\n"
                    + "\n".join(lines) + "\n\n"
                    + "Pick one with `!model <number>`, or a slug like "
                      "`!model super`.",
                    render_math=False)
                return True
            chosen = models.resolve(arg)
            if not chosen:
                await send_long(message.channel,
                                "no live model matches that - !model to see "
                                "the list", render_math=False)
                return True
            await store.save_model(cid, chosen)
            await send_long(message.channel,
                            f"story model set to **{chosen}**",
                            render_math=False)
            return True

        if content.startswith("!start"):
            premise = content[len("!start"):].strip()
            async with typing_while(message.channel):
                state = await story.start_story(premise, model=model)
                await store.save(cid, state.to_dict())
                head = f"**{state.title}**\n\n" if state.title else ""
                await send_long(message.channel, head + state.scenes[-1],
                                render_math=False)
            return True

        if content.startswith("!end"):
            if not state.active:
                await send_long(message.channel,
                                "there isn't a story running - !start one first",
                                render_math=False)
                return True
            async with typing_while(message.channel):
                rewritten = await story.rewrite_story(state, model=model)
                state.active = False
                await store.save(cid, state.to_dict())
                if rewritten:
                    await send_long(message.channel, rewritten,
                                    render_math=False)
                else:
                    await send_long(message.channel,
                                    "the model didn't answer - the story is "
                                    "still saved, try !end again",
                                    render_math=False)
            return True

        if content.startswith("!story"):
            if not state.active and not state.scenes:
                await send_long(message.channel,
                                "no story yet - !start one", render_math=False)
            else:
                label = "running" if state.active else "finished"
                await send_long(
                    message.channel,
                    f"**{state.title or 'untitled'}** ({label}, "
                    f"{len(state.choices)} choices, "
                    f"model: {model or 'default'})\n\n"
                    f"{state.scenes[-1][:600]}",
                    render_math=False)
            return True

        if not state.active:
            return True  # quiet until !start

        if not content:
            content = "[attachment/no words]" if message.attachments else ""
        if not content:
            return True

        async with typing_while(message.channel):
            state = await story.continue_story(state, who, content, model=model)
            await store.save(cid, state.to_dict())
            await send_long(message.channel, state.scenes[-1],
                            render_math=False)
        return True
