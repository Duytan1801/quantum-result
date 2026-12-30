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

OPENING_PROMPT = """You are starting a collaborative interactive fiction game in a Discord room.
Write the opening scene of a strange, playful, atmospheric story{premise}.

Rules:
- Second person ("you"), vivid but brief: 2-3 short paragraphs, under 220 words.
- Give the world a rule or a mystery that makes wild choices feel possible later.
- End on a concrete situation that invites the players to act.
- NEVER offer a menu, list of options, numbered choices, or "what do you do?"
- No OOC labels, no "TALKING —", no assistant/helper voice, no Discord handles, no flirting with the players.
- First line must be the title in the form: Title: <name>
"""

CONTINUATION_PROMPT = """You are continuing a collaborative interactive fiction game.
The players make up their own actions, however absurd. Whatever they chose is CANON: never refuse it, never say "that's not possible", never offer alternatives. Instead, find the in-world logic, hidden rule, coincidence, or twist that makes their choice make sense, and show its consequences.

Rules:
- 2-3 short paragraphs, under 220 words, second person, playful and concrete.
- Advance the plot; raise the stakes or reveal something new.
- NEVER list choices, options, or a menu; never ask "what do you do next?"
- No OOC labels, no "TALKING —", no assistant/helper voice, no Discord handles, no flirting with the players.
- Keep continuity with everything that happened before.
"""

REWRITE_PROMPT = """Rewrite the whole collaborative story below as one finished piece of short fiction.
Every player choice is canon, including the craziest ones: keep all of them and make the consequences feel earned, weaving the wild ideas into a coherent arc with a beginning, middle and end.
Write a title on the first line, then 500-900 words of prose. Second person if the original was, otherwise keep its point of view. No commentary about the game, no choices/menus, no OOC, no Discord handles, no assistant/helper voice, no flirting with the players.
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
                items.append(f"{c.get('who') or 'a player'} chose: "
                             f"{c.get('choice') or ''}")
        if len(self.choices) > len(self.scenes):
            c = self.choices[-1]
            items.append(f"{c.get('who') or 'a player'} chose: "
                         f"{c.get('choice') or ''}")
        return items


async def _ask(prompt: str, history: list[dict], max_tokens: int,
               complete_fn=None) -> str:
    if complete_fn is None:
        async def complete_fn(messages):
            return await complete(
                config.nvidia_client, config.NVIDIA_MODEL, messages,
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


async def start_story(premise: str = "", *, complete_fn=None) -> Story:
    premise_text = (f" about: {premise.strip()[:200]}" if premise.strip() else "")
    prompt = OPENING_PROMPT.format(premise=premise_text)
    scene = await _ask(prompt, [{"role": "user", "content": "Begin."}],
                       420, complete_fn=complete_fn)
    if not scene:
        scene = ("Title: The Room That Remembered\n\n"
                 "The door has no handle on this side, only a brass plate "
                 "warm to the touch. Someone has been leaving notes in the "
                 "margin of the wallpaper, and the newest one is in your "
                 "handwriting, dated tomorrow.")
    title, body = strip_title(scene)
    return Story(active=True, title=title, premise=premise.strip()[:200],
                 scenes=[body], started_at=time.time())


async def continue_story(story: Story, who: str, choice: str, *,
                         complete_fn=None) -> Story:
    choice = (choice or "").strip()[:600]
    story.choices.append({"who": who, "choice": choice})
    history = [{"role": "user", "content": story.full_log()[-6000:]},
               {"role": "user", "content":
                f"Latest player ({who}) chose: {choice}\n"
                "Continue the story, treating that choice as canon."}]
    scene = await _ask(CONTINUATION_PROMPT, history, 420,
                       complete_fn=complete_fn)
    if not scene:
        scene = (f"The room bends around what {who} just did, and for a "
                 "moment everything that had seemed impossible fits "
                 "together. A new door opens where the wall used to be.")
    story.scenes.append(scene.strip())
    return story


async def rewrite_story(story: Story, *, complete_fn=None) -> str:
    history = [{"role": "user", "content":
                story.full_log()[-14000:] + "\n\nRewrite the whole story now."}]
    return await _ask(REWRITE_PROMPT, history, 1600, complete_fn=complete_fn)
