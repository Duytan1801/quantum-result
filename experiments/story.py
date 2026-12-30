"""Collaborative interactive fiction: players choose, the bot makes sense.

Inspired by AI Dungeon / Choose Your Own Adventure, inverted: the bot never
offers a choice menu. Players throw out any action they want, however wild,
and the story treats it as canon and finds the in-world logic that makes it
work. `!start` opens a story; `!end` rewrites the entire thing as one
coherent narrative using everything they chose.
"""

import asyncio
import json
import time
from dataclasses import dataclass, field

import config
from modelcall import complete

MAX_TURNS = 60
CONTEXT_TURNS = 10

OPENING_PROMPT = """You are opening a chaotic, meme-y collaborative story in a Discord chat.
Premise: {premise}

TONE (this is the whole point):
- Unhinged internet-comedy energy. Think cursed alternate-history, TikTok brainrot, video-game logic, sudden escalation, deadpan absurdity.
- SHORT and punchy: 1-2 small paragraphs, 60-110 words. No purple prose, no gothic metaphors, no ominous fairy-tale atmosphere, no "buttons for eyes", no "scorched sugar", no poetic waxing.
- Take the premise literally and make it stupid immediately. A wedding is a wedding, not a eldritch ritual. If the premise is 'a wedding', start with something like a bouncy castle at the reception and a suspiciously aggressive DJ.
- NEVER list options, trades, menus, or choices. No "you could X, Y, or Z". No "what do you do?".
- No OOC labels, no "TALKING —", no assistant/helper voice, no Discord handles, no flirting with the players.
- First line: Title: <a dumb, funny title>
- End on one ridiculous concrete situation that begs the players to make it worse.
"""

CONTINUATION_PROMPT = """You are continuing a chaotic, meme-y collaborative story.
Players throw out whatever nonsense they want. Whatever they chose is CANON, literally and immediately - do NOT reinterpret slang into gothic horror, do NOT refuse it, do NOT overthink it. 'im dancing popping' means they start a popping dance battle, NOT that their joints make scary noises. 'i pickup a sworrd' means they casually pull out a sword in the middle of the absurdity, and everyone treats that as normal.

Rules:
- 1-2 short paragraphs, 60-120 words. Fast jokes, deadpan escalation, punchy non-sequiturs.
- Take the player's words at face value in the funniest possible way, then escalate the chaos one ridiculous notch.
- NO purple prose, no spooky metaphors, no poetic descriptions of fabric/salt/candles, no "little did they know", no ominous stakes.
- NEVER list choices, options, or menus. Never ask "what do you do next?"
- No OOC labels, no "TALKING —", no assistant/helper voice, no Discord handles, no flirting with the players.
- Keep track of earlier dumb details and call them back when it lands the joke.
"""

REWRITE_PROMPT = """Rewrite the whole collaborative story below as one finished piece of unhinged meme comedy.
Every player choice is canon, including the dumbest and wildest ones: keep ALL of them literally, do not sanitize them into serious fantasy, and make the chaos feel like one escalating joke with a punchline ending.
Write a dumb funny title on the first line, then 300-650 words of snappy comedic prose. Short paragraphs, deadpan timing, callbacks to earlier absurdities. No choice menus, no OOC, no Discord handles, no assistant/helper voice, no flirting with the players, no purple prose.
"""


@dataclass
class Story:
    active: bool = False
    title: str = ""
    premise: str = ""
    scenes: list[str] = field(default_factory=list)      # assistant scenes
    choices: list[dict] = field(default_factory=list)    # {"who", "choice"}
    started_at: float = 0.0

    def to_dict(self) -> dict:
        return {
            "active": self.active, "title": self.title,
            "premise": self.premise, "scenes": self.scenes,
            "choices": self.choices, "started_at": self.started_at,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "Story":
        if not isinstance(data, dict):
            return cls()
        return cls(
            active=bool(data.get("active")),
            title=str(data.get("title") or ""),
            premise=str(data.get("premise") or ""),
            scenes=list(data.get("scenes") or [])[-MAX_TURNS:],
            choices=list(data.get("choices") or [])[-MAX_TURNS:],
            started_at=float(data.get("started_at") or 0.0),
        )

    def transcript(self, limit: int = CONTEXT_TURNS) -> str:
        """Interleave scenes and choices in the order they happened."""
        parts = list(self.scenes)
        for entry in self.choices:
            parts.append(f"{entry.get('who') or 'player'} chose: "
                         f"{entry.get('choice') or ''}")
        # Rebuild chronologically from the interleaved log stored separately.
        return "\n\n".join(parts[-limit:])

    def full_log(self) -> str:
        return "\n\n".join(self.log)

    @property
    def log(self) -> list[str]:
        """Chronological scene / choice log, used for the final rewrite."""
        items = []
        for i, scene in enumerate(self.scenes):
            items.append(scene)
            if i < len(self.choices):
                c = self.choices[i]
                items.append(f"a player chose: {c.get('choice') or ''}")
        if len(self.choices) > len(self.scenes):
            c = self.choices[-1]
            items.append(f"a player chose: {c.get('choice') or ''}")
        return items


async def _ask(prompt: str, history: list[dict], max_tokens: int,
               complete_fn=None, model: str = "") -> str:
    if complete_fn is None:
        chosen = model or config.NVIDIA_MODEL
        async def complete_fn(messages):
            return await complete(
                config.nvidia_client, chosen, messages,
                thinking=False, max_tokens=max_tokens, temperature=0.85,
                timeout=90)
    try:
        return (await asyncio.wait_for(
            complete_fn([{"role": "system", "content": prompt}] + history),
            timeout=100) or "").strip()
    except Exception:
        return ""


def strip_title(scene: str) -> tuple[str, str]:
    """Pull 'Title: ...' off the opening scene so it isn't repeated."""
    lines = (scene or "").splitlines()
    if lines and lines[0].strip().lower().startswith("title:"):
        return lines[0].strip()[6:].strip(), "\n".join(lines[1:]).strip()
    return "", (scene or "").strip()


async def start_story(premise: str = "", *, complete_fn=None,
                      model: str = "") -> Story:
    premise_text = (f" about: {premise.strip()[:200]}" if premise.strip() else "")
    prompt = OPENING_PROMPT.format(premise=premise_text)
    scene = await _ask(prompt, [{"role": "user", "content": "Begin."}],
                       420, complete_fn=complete_fn, model=model)
    if not scene:
        scene = ("Title: The Group Project That Ate Manhattan\n\n"
                 "The premise is fine. The bouncy castle is not. It has "
                 "drifted into the parking lot and is currently accepting "
                 "contact requests from the mayor. Someone put a DJ booth "
                 "on the roof of a bus.")
    title, body = strip_title(scene)
    return Story(active=True, title=title, premise=premise.strip()[:200],
                 scenes=[body], started_at=time.time())


async def continue_story(story: Story, who: str, choice: str, *,
                         complete_fn=None, model: str = "") -> Story:
    choice = (choice or "").strip()[:600]
    story.choices.append({"who": who, "choice": choice})
    # Never put a raw Discord handle into the story: the speaker is just
    # "a player" in the narrative and in what the model reads.
    history = [{"role": "user", "content": story.full_log()[-6000:]},
               {"role": "user", "content":
                f"Latest player chose: {choice}\n"
                "Continue the story, treating that choice as canon."}]
    scene = await _ask(CONTINUATION_PROMPT, history, 420,
                       complete_fn=complete_fn, model=model)
    if not scene:
        scene = (f"Okay, so {who} did that, and instead of everyone "
                 "freaking out, the DJ just drops a bassline for it. The "
                 "bouncy castle files a formal complaint.")
    story.scenes.append(scene.strip())
    return story


async def rewrite_story(story: Story, *, complete_fn=None,
                        model: str = "") -> str:
    history = [{"role": "user", "content":
                story.full_log()[-14000:] + "\n\nRewrite the whole story now."}]
    return await _ask(REWRITE_PROMPT, history, 1600,
                      complete_fn=complete_fn, model=model)
