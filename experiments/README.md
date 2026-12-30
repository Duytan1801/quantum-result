# Experiments (`#experimenting`)

Standalone folder for playful features outside the bot's main work.

## Story game
Collaborative interactive fiction (AI Dungeon-style, inverted):

- `!start [premise]` opens a story and sets the scene.
- Any message while a story is running is a player's choice — no option
  menu from the bot, no limits on how wild the choice is. The bot treats
  every choice as canon, makes sense of it in-world, and continues.
- `!story` shows the title, choice count and latest scene.
- `!end` rewrites the whole story with all the players' choices into one
  finished piece of short fiction.

State is stored in `user_facts` under `experiment:story:<channel_id>` — no
schema change, no effect on the main detector, chat-mode or memories.

## Remove or migrate
Delete this folder and remove the single block marked
`# experiments: single hook` in `main.py`. Nothing else imports it.

## Choosing the model
`!model` in `#experimenting` lists the live models with numbers, and
`!model <number>` (or a slug like `!model super`) sets the story model for
that channel. Stored under `experiment:story:<channel_id>` key `model`,
independent of `#model`'s room setting. Defaults to `config.NVIDIA_MODEL`
(Super VL) until chosen.
