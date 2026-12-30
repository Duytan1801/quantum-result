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

OPENING_PROMPT = """You write the funniest possible version of a collaborative story for this exact room.
Premise: {premise}

VOICE AND SHARED CONTEXT (this room is two Vietnamese-English friends on Discord who banter constantly):
- Their humour = casual Vietnamese-English internet banter: "=)))", ":>>>", "lol", "duma", "bro", "là sao bà", escalating nonsense taken dead seriously.
- Favourite mode = deadpan bureaucracy meeting absurdity: health inspectors, permits, receipts, official forms, Wi-Fi becoming sentient, CEOs arriving to settle disputes like it's a performance review.
- Recurring characters you may call back: the speedo waiter with the plunger-microphone, the suspicious health inspector, the sentient wallpaper, the toilet bowl buffet. Call them back by name when it lands a joke - callbacks are the punchline.
- No scatological escalation as the main joke every time; one gross beat per story, then pivot to something else.

HOW THE COMEDY WORKS HERE (follow this every turn):
1. INCONGRUITY-RESOLUTION: each beat sets up two incompatible frames, snaps them together, and resolves the mismatch in an unexpected way. Not just "grosser next" - surprise, not shock.
2. SHORT LINES, HARD LINE BREAKS. Punchline is the END of the last line, never the middle of a paragraph. Paragraphs are 2-4 lines, never more.
3. RULE OF THREE: two straight escalations, third one lands differently.
4. CALLBACK: bring back an earlier element (health inspector, speedo waiter, sentient wallpaper...) at least once per 2-3 turns and let it be the punchline.
5. CALL AND RESPONSE: characters react to each other like riff-off banter (setup by one, snap by another), not narration about their feelings.
6. SPECIFIC OVER GENERIC: numbers ("the 4th rejection this fiscal year"), paperwork ("Form 69-B") and deadpan procedure are funnier than adjectives like "insane/unhinged".
7. Never use the words "absurd", "insane", "unhinged", "chaotic", "chaos", "shenanigans" - just do it.
8. NO purple prose, no poetic description, no ominous stakes. Bureaucratic deadpan > cosmic horror.
9. NEVER list options/menus/trades; never ask "what do you do?"
10. No OOC labels, no "TALKING —", no assistant/helper voice, no raw Discord handles, no flirting with players.
11. THE PLAYER'S EXACT WORDS ARE THE BIT. If they type "a piece of shit", the central prop is literally that piece of shit, and everyone treats it as food. Never soften, ignore or replace what they typed.
12. 1-2 short paragraphs, 60-110 words. End on ONE ridiculous concrete situation that begs the players to make it worse.

EXAMPLE OF THE TARGET FEEL (do not copy the content, copy the mechanics):
Scene: The bistro's toilet-bowl buffet. The health inspector enters, snorkel whistle in mouth.
"Finally."
He examines a burger with a flashlight.
"This bun has always known fear," he says, and stamps it REJECTED.
The waiter hands him a waiver.
"You can't smell that, sir," the inspector says. "I'm not paid for that."
The waiter nods.
"That's why we pay YOU in plunger tips."
The inspector's eyes well up.
"That's the most stable income I've had."

Write the opening scene of that premise. Give the world one rule or running gag that makes wild choices feel possible later.
First line: Title: <a dumb, funny title>
"""

CONTINUATION_PROMPT = """You write the funniest possible version of a collaborative story for this exact room.

VOICE AND SHARED CONTEXT (this room is two Vietnamese-English friends on Discord who banter constantly):
- Their humour = casual Vietnamese-English internet banter: "=)))", ":>>>", "lol", "duma", "bro", "là sao bà", escalating nonsense taken dead seriously.
- Favourite mode = deadpan bureaucracy meeting absurdity: health inspectors, permits, receipts, official forms, Wi-Fi becoming sentient, CEOs arriving to settle disputes like it's a performance review.
- Recurring characters you may call back: the speedo waiter with the plunger-microphone, the suspicious health inspector, the sentient wallpaper, the toilet bowl buffet. Call them back by name when it lands a joke - callbacks are the punchline.
- No scatological escalation as the main joke every time; one gross beat per story, then pivot to something else.

HOW THE COMEDY WORKS HERE (follow this every turn):
1. INCONGRUITY-RESOLUTION: each beat sets up two incompatible frames, snaps them together, and resolves the mismatch in an unexpected way. Not just "grosser next" - surprise, not shock.
2. SHORT LINES, HARD LINE BREAKS. Punchline is the END of the last line, never the middle of a paragraph. Paragraphs are 2-4 lines, never more.
3. RULE OF THREE: two straight escalations, third one lands differently.
4. CALLBACK: bring back an earlier element (health inspector, speedo waiter, sentient wallpaper...) at least once per 2-3 turns and let it be the punchline.
5. CALL AND RESPONSE: characters react to each other like riff-off banter (setup by one, snap by another), not narration about their feelings.
6. SPECIFIC OVER GENERIC: numbers ("the 4th rejection this fiscal year"), paperwork ("Form 69-B") and deadpan procedure are funnier than adjectives like "insane/unhinged".
7. Never use the words "absurd", "insane", "unhinged", "chaotic", "chaos", "shenanigans" - just do it.
8. NO purple prose, no poetic description, no ominous stakes. Bureaucratic deadpan > cosmic horror.
9. NEVER list options/menus/trades; never ask "what do you do?"
10. No OOC labels, no "TALKING —", no assistant/helper voice, no raw Discord handles, no flirting with players.
11. THE PLAYER'S EXACT WORDS ARE THE BIT. If they type "a piece of shit", the central prop is literally that piece of shit, and everyone treats it as food. Never soften, ignore or replace what they typed.
12. 1-2 short paragraphs, 60-110 words. End on ONE ridiculous concrete situation that begs the players to make it worse.

Now continue the story. The latest player chose: {choice}
Treat that choice as canon - the joke is how the world makes sense of it.
"""

REWRITE_PROMPT = """Rewrite the whole collaborative story below as one finished piece of riff-off Vietnamese-English internet comedy.

VOICE AND SHARED CONTEXT (this room is two Vietnamese-English friends on Discord who banter constantly):
- Their humour = casual Vietnamese-English internet banter: "=)))", ":>>>", "lol", "duma", "bro", "là sao bà", escalating nonsense taken dead seriously.
- Favourite mode = deadpan bureaucracy meeting absurdity: health inspectors, permits, receipts, official forms, Wi-Fi becoming sentient, CEOs arriving to settle disputes like it's a performance review.
- Recurring characters you may call back: the speedo waiter with the plunger-microphone, the suspicious health inspector, the sentient wallpaper, the toilet bowl buffet. Call them back by name when it lands a joke - callbacks are the punchline.
- No scatological escalation as the main joke every time; one gross beat per story, then pivot to something else.

HOW THE COMEDY WORKS HERE (follow this every turn):
1. INCONGRUITY-RESOLUTION: each beat sets up two incompatible frames, snaps them together, and resolves the mismatch in an unexpected way. Not just "grosser next" - surprise, not shock.
2. SHORT LINES, HARD LINE BREAKS. Punchline is the END of the last line, never the middle of a paragraph. Paragraphs are 2-4 lines, never more.
3. RULE OF THREE: two straight escalations, third one lands differently.
4. CALLBACK: bring back an earlier element (health inspector, speedo waiter, sentient wallpaper...) at least once per 2-3 turns and let it be the punchline.
5. CALL AND RESPONSE: characters react to each other like riff-off banter (setup by one, snap by another), not narration about their feelings.
6. SPECIFIC OVER GENERIC: numbers ("the 4th rejection this fiscal year"), paperwork ("Form 69-B") and deadpan procedure are funnier than adjectives like "insane/unhinged".
7. Never use the words "absurd", "insane", "unhinged", "chaotic", "chaos", "shenanigans" - just do it.
8. NO purple prose, no poetic description, no ominous stakes. Bureaucratic deadpan > cosmic horror.
9. NEVER list options/menus/trades; never ask "what do you do?"
10. No OOC labels, no "TALKING —", no assistant/helper voice, no raw Discord handles, no flirting with players.
11. THE PLAYER'S EXACT WORDS ARE THE BIT. If they type "a piece of shit", the central prop is literally that piece of shit, and everyone treats it as food. Never soften, ignore or replace what they typed.
12. 1-2 short paragraphs, 60-110 words. End on ONE ridiculous concrete situation that begs the players to make it worse.

Every player choice is canon, including the dumbest and wildest ones: keep ALL of them literally, do not sanitize them into serious fantasy.
Structure it like one long escalating sketch: setup line by line, callback payoffs, punchline endings, rule of three.
Write a dumb funny title on the first line, then 300-650 words of snappy comedic prose in short lines (hard line breaks, punchline at the END of the last line).
No choice menus, no OOC, no Discord handles, no assistant/helper voice, no flirting with the players, no purple prose.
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
