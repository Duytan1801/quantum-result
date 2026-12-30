"""Persistence for experiment games, isolated from the main bot's state.

Uses the existing user_facts table under its own scope
(`experiment:story:<channel_id>`), so no schema change is needed and
deleting an experiment is one DELETE or removing the folder.
"""

import json

import storage

KEY = "state"
MODEL_KEY = "model"


def scope(channel_id: str) -> str:
    return f"experiment:story:{channel_id}"


async def load(channel_id: str) -> dict | None:
    try:
        raw = await storage.db_get_fact(scope(channel_id), KEY)
        if not raw:
            return None
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


async def save(channel_id: str, state: dict) -> None:
    await storage.db_set_fact(scope(channel_id), KEY,
                              json.dumps(state, ensure_ascii=False))


async def clear(channel_id: str) -> None:
    await storage.db_delete_fact(scope(channel_id), KEY)


async def load_model(channel_id: str) -> str:
    try:
        return str(await storage.db_get_fact(scope(channel_id), MODEL_KEY) or "")
    except Exception:
        return ""


async def save_model(channel_id: str, model_id: str) -> None:
    await storage.db_set_fact(scope(channel_id), MODEL_KEY, str(model_id or ""))
