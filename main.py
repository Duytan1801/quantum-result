"""Discord bot entrypoint: bot setup, commands, and event handlers."""

import asyncio
import json
import logging
import os
import signal
import time
import traceback

import discord
from discord.ext import commands
from flask import Flask
from threading import Thread

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from agent import get_nvidia_response_full
from discord_utils import send_long, typing_while
from agents import AGENTS, get_agent
from jobs import cancel_job, job_label, list_jobs, start_agent_task
import people as people_registry
from people import (
    bot_canonical_name,
    bot_name_variants,
    display_name,
    person as person_entry,
    roster_from_messages,
    roster_line,
)
import algorithm
from people import mentioned_others
from presence import (ChannelTracker, WAIT_SECONDS, channel_scope,
                      decide, question_shaped)
from scopes import scope_plan
import schedule as schedule_module
from config import (ANSWER_RETRY_ATTEMPTS, ANSWER_RETRY_DELAY,
                    MODEL_DECIDES, NEWS_CHANNEL_ID, NEWS_CHANNEL_IDS,
                    NEWS_MAX_AGE_HOURS, OUTBOUND_TYPING,
                    is_detached)
import config
from sandbox import run_code_in_sandbox
from storage import (
    db_add_message,
    db_clear_room_model,
    db_delete_fact,
    db_get_room_model,
    db_get_user_facts_multi,
    db_is_chat_mode_enabled,
    db_is_proactive_enabled,
    db_scope_has_rows,
    db_set_chat_mode,
    db_set_fact,
    db_set_proactive_mode,
    db_set_room_model,
)
from tools import BASE_DIR, safe_path, web_search, wolfram_alpha

# ---------------------------------------------------------------------------
# Discord bot setup
# ---------------------------------------------------------------------------
intents = discord.Intents.default()
intents.message_content = True
intents.guilds = True
# Who is typing, live. Discord emits this per keystroke-burst and it is the
# single best signal the detector has ever been offered: the person's hands
# are on the keyboard right now, and the question is *whose* turn it is
# after they stop. The room's own log is full of half-messages answered
# mid-thought ("min e^(k(abs(X)-lambda))" arrived as a piece of a sentence)
# and of messages the bot answered while the sender was still typing the
# next one. The typing intent is not privileged in Discord's bot docs -
# it needs no special approval - so it is on.
intents.typing = True

# What the bot is allowed to ping.
#
# Discord's own default parses every mention in a message, so a message
# that quoted somebody's "@everyone" - or a role tag - would wake the
# whole server. The bot has no business doing that: it is not an
# announcement service, and the one thing it must never do is wake
# sixty people by accident.
#
# So the server-wide pings are off for every message the bot sends, and
# the only thing that can ping is a person the message is actually
# addressed to. The per-message allowed_mentions in discord_utils works
# out who that is.
# Route Discord through a clean-IP relay when one is configured. Render's
# shared egress IP gets banned by Cloudflare because of other tenants, so
# DISCORD_PROXY lets the bot stay on Render while its Discord traffic
# (REST and the gateway websocket) leaves from an IP that is not banned.
# Empty means talk to Discord directly, as before. See config.py.
_bot_options = {}
if config.DISCORD_PROXY:
    import aiohttp

    _bot_options["proxy"] = config.DISCORD_PROXY
    if config.DISCORD_PROXY_AUTH:
        _u, _, _p = config.DISCORD_PROXY_AUTH.partition(":")
        _bot_options["proxy_auth"] = aiohttp.BasicAuth(_u, _p)
    print(f"discord: routing through proxy {config.DISCORD_PROXY}")

# A Cloudflare Worker relay carries the REST calls (login, history,
# sends) from Cloudflare's egress instead of Render's banned shared IP.
# Route.BASE is the single seam discord.py uses to build every API URL,
# including /gateway/bot, so pointing it at the Worker routes all REST
# through the Worker without touching any of the bot's code.
if config.DISCORD_API_PROXY:
    import discord.http

    discord.http.Route.BASE = config.DISCORD_API_PROXY
    print(f"discord: REST calls via Cloudflare Worker "
          f"{config.DISCORD_API_PROXY}")

bot = commands.Bot(
    command_prefix="!",
    intents=intents,
    allowed_mentions=discord.AllowedMentions(
        users=True, roles=False, everyone=False, replied_user=True),
    **_bot_options,
)

# Who has spoken in each channel. A channel with two or more people in it is
# a room, not a private conversation: the bot waits to be spoken to, and the
# context of everybody in the room is shared.
TRACKER = ChannelTracker()

# One turn at a time per channel. Without this, two messages arriving
# together produced two answers that landed on top of each other.
CHANNEL_LOCKS: dict[str, asyncio.Lock] = {}

# The ids of the bot's own recent messages, so a reply to one of them can be
# recognised as being for the bot.
BOT_MESSAGE_IDS: dict[str, set] = {}
BOT_MESSAGE_ID_LIMIT = 200

# Which channels are rooms. Kept across the life of the process, and seeded
# from the database and the channel's own messages the first time a channel
# is seen, so a restart does not make a busy channel look like a private
# chat.
SHARED_CHANNELS: dict[str, bool] = {}

# The proactive tick. It is started once - Discord can fire on_ready more
# than once, and two ticks would talk over each other.
TICK_TASK: asyncio.Task | None = None

# What happened when the bot logged in. The tick is the quietest part of
# the bot, so the outside view of it has to say whether it even started.
READY: dict = {"called": False, "at": 0.0, "error": ""}

# Who is in each channel, read from the channel's own messages. Nobody is
# listed in the code: the bot learns the room from the room.
ROSTERS: dict[str, list] = {}
ROSTER_TTL = 300

# When the bot last spoke in each channel. The classifier is told, so it
# can stay quiet instead of talking over the room: a bot that answers
# every thirty seconds turns a conversation into a monologue.
LAST_BOT_REPLY: dict[str, float] = {}

# The room's recent messages, cached for a couple of seconds so a burst of
# messages does not mean a burst of API calls. The classifier reads them to
# see who is talking to whom.
RECENT_MESSAGES: dict[str, tuple[float, list]] = {}
RECENT_TTL = 2.5

# A count of the messages seen in each channel. It goes into the
# classifier's cache key, so a second look at a message after the room has
# changed is a fresh look rather than a stale one.
ROOM_VERSION: dict[str, int] = {}

# A message that looked unfinished, and the task that will answer it if
# nothing else comes.
WAITING: dict[str, asyncio.Task] = {}

# The room's news, and when it was last read. The feed changes a few times
# a day, so it is read once and kept for a while - both the proactive tick
# and the replies use the same copy.
NEWS_CACHE: tuple[float, list] | None = None
NEWS_CACHE_TTL = 900
# What the last read of the news channel found: how many posts were there,
# how many of them were digests, and what went wrong if something did.
NEWS_STATUS: dict = {}

# The model each room chose with !model, and when it was last read. The
# choice changes rarely, so it is kept here rather than read from the
# database on every message - a room's traffic should not cost a round
# trip to Supabase each time.
# The model each room chose with !model, and when it was last read. The
# choice changes rarely, so it is kept here rather than read from the
# database on every message - a room's traffic should not cost a round
# trip to Supabase each time.
# Channels the cache did not have, fetched from the API instead. The
# guild cache is empty until Discord sends a GUILD_CREATE, and a quiet
# room never triggers one - so this is what keeps the tick able to read
# a room nobody has spoken in since the last deploy.
# When somebody last wanted the bot, in each channel, and how loudly:
# (the moment, the level). A turn that is already writing an answer
# checks it once per step - if somebody has demanded the bot since the
# turn started, the answer it was writing is thrown away and the new
# message gets the turn instead.
#
# This is the bot's version of Neuro-sama's `speech/started` and the
# `priority` on her actions/force: while somebody is speaking she does
# not start talking, and if she was mid-response she stops. The room
# complained that it kept talking over them - "stop ur gibbering" - and
# a turn in flight always wrote its whole answer, because nothing was
# connected to the hooks that already existed.
LAST_DEMANDED: dict[str, tuple[float, str]] = {}

# Who is typing in which room, and when they were last seen doing it.
#
# `channel_id -> {author_id: monotonic_time}`. Discord sends a typing event
# a few seconds apart while somebody types, so a stale entry simply ages
# out: the presence detector asks `typing_in(channel)` and gets the people
# whose hands are still on the keyboard.
TYPING_NOW: dict[str, dict[str, float]] = {}
TYPING_TTL = float(os.getenv("TYPING_TTL", "12"))


def typing_in(channel_id: str, *, author_id: str = "") -> float | None:
    """When this author last typed, or how many people are typing now.

    With an `author_id`: how long ago that person last typed, or None.
    Without one: the most recent typing in the room from anybody else,
    so the detector can tell whether somebody is mid-sentence.

    The room's own log showed why this matters: "min e^(k(abs(X)-lambda))"
    was sent while the sender was still typing, and the bot answered it.
    Here the detector can see the hands and wait.
    """
    now = time.monotonic()
    others = {a: at for a, at in TYPING_NOW.get(str(channel_id), {}).items()
              if now - at < TYPING_TTL}
    TYPING_NOW[str(channel_id)] = others
    if author_id:
        return others.get(str(author_id))
    if not others:
        return None
    return now - max(min(others.values()), 0.0)


def typing_authors(channel_id: str) -> list[str]:
    """Who in this room has their hands on the keyboard right now."""
    now = time.monotonic()
    return [a for a, at in TYPING_NOW.get(str(channel_id), {}).items()
            if now - at < TYPING_TTL]

# Channels the cache did not have, fetched from the API instead. The
# guild cache is empty until Discord sends a GUILD_CREATE, and a quiet
# room never triggers one - so this is what keeps the tick able to read
# a room nobody has spoken in since the last deploy.
CHANNELS_BY_ID: dict[str, object] = {}

ROOM_MODELS: dict[str, tuple[float, str]] = {}

ROOM_MODEL_TTL = 60.0


async def _demand_is_insistent(channel_id: str, seconds: float = 90.0) -> bool:
    """Has somebody asked the bot again while it is still writing?

    One mention is a request. Two, close together, is somebody who has
    been ignored - and a turn in flight that treats the second like the
    first is a bot that keeps talking while being shouted at.
    """
    seen = LAST_DEMANDED.get(channel_id)
    if not seen:
        return False
    when, _level = seen
    return (time.monotonic() - when) < seconds


async def _room_model(channel_id: str) -> str:
    """The model this room chose with !model, if anybody chose one.

    It is a preference, not a rule: the rest of the chain stays behind
    the chosen model as fallbacks.
    """
    key = str(channel_id)
    now = time.time()
    cached = ROOM_MODELS.get(key)
    if cached and now - cached[0] < ROOM_MODEL_TTL:
        return cached[1]
    try:
        model = await db_get_room_model(key)
    except Exception as exc:
        print(f"could not read the room's model: {exc}")
        return ""
    model = model or ""
    ROOM_MODELS[key] = (now, model)
    return model


async def _last_human_at(channel) -> float:
    """When somebody last spoke in this channel, according to the channel.

    The in-memory state forgets everything when the bot restarts, and the
    bot restarts every time it is deployed. The channel does not forget,
    so this is what the proactive tick uses to know when the room was
    last alive.
    """
    try:
        async for msg in channel.history(limit=30):
            if msg.author.bot:
                continue
            return msg.created_at.timestamp()
    except Exception as exc:
        print(f"could not read the last message in {channel}: {exc}")
    return 0.0


async def _read_news(limit: int = 8, *, force: bool = False) -> list:
    """The news digest posts from the server's news channel.

    Read from the channel itself rather than from a feed API: the digest
    bot already posts it there in a consistent format, so this is a matter
    of recognising the format and pulling out the headline and the
    explanation.

    Only recent posts are taken. News that is three days old is not what
    happened today, and somebody reading a remark about it would know it.

    What was found is counted, and the count is kept: an empty feed and a
    feed the parser does not recognise any more look the same from the
    outside, and they are different faults with different fixes.

    Every candidate channel is read, not just one. The digest bot could
    post in one of them and not the other, and a feed that reads a
    single channel goes quiet without saying why - which is what
    happened for days. The status page now says which channel carried
    how many digests, so the feed says where its news came from.
    """
    global NEWS_CACHE, NEWS_STATUS

    now = time.time()
    if not force and NEWS_CACHE and now - NEWS_CACHE[0] < NEWS_CACHE_TTL:
        return NEWS_CACHE[1]

    try:
        from discord_utils import rest_cooldown

        if rest_cooldown() > 30:
            # Stale news beats another invalid request against a banned IP.
            return NEWS_CACHE[1] if NEWS_CACHE else []
    except Exception:
        pass

    from newsfeed import parse_news

    cutoff = now - NEWS_MAX_AGE_HOURS * 3600
    items = []
    seen = 0
    per_channel = {}
    errors = []
    found_any = False

    for channel_id in NEWS_CHANNEL_IDS:
        try:
            cid = int(channel_id)
        except (TypeError, ValueError):
            errors.append(f"{channel_id} is not a channel id")
            continue
        channel = bot.get_channel(cid)
        if channel is None:
            per_channel[channel_id] = {"seen": 0, "parsed": 0,
                                        "error": "the channel was not found"}
            errors.append(f"{channel_id} was not found")
            continue
        found_any = True
        channel_seen = 0
        channel_parsed = 0
        try:
            async for message in channel.history(limit=40):
                if message.author.id == bot.user.id:
                    continue
                channel_seen += 1
                seen += 1
                if message.created_at.timestamp() < cutoff:
                    break
                try:
                    parsed = parse_news(message.content or "")
                    if parsed:
                        parsed["posted_at"] = message.created_at.isoformat()
                        # The link the digest came from. A Discord message
                        # has no source of its own - the links are inside
                        # the post, and the parser has already found them
                        # - and asking for an attribute that is not there
                        # raised an error on the first digest, which ended
                        # the whole read. The feed was empty for days
                        # because of one line.
                        parsed["source"] = (parsed.get("sources") or [{}])[0].get("url", "")
                        parsed["channel"] = str(channel_id)
                        items.append(parsed)
                        channel_parsed += 1
                except Exception as exc:
                    # One post that cannot be read does not end the feed.
                    print(f"a news post could not be read: {exc}")
                    continue
                if len(items) >= limit:
                    break
        except Exception as exc:
            errors.append(f"{channel_id}: {str(exc)[:80]}")
        per_channel[channel_id] = {"seen": channel_seen,
                                    "parsed": channel_parsed, "error": ""}

    items = items[:limit]
    NEWS_STATUS = {"channel": found_any, "seen": seen, "parsed": len(items),
                    "error": "; ".join(errors)[:160],
                    "channels": per_channel}
    if not found_any and not errors:
        NEWS_STATUS["error"] = "no news channel could be read"
    NEWS_CACHE = (now, items)
    return items


async def _channel_roster(channel_id: str, channel=None, force: bool = False) -> list:
    """The people in this channel, with the names they go by."""
    cached = ROSTERS.get(str(channel_id))
    if cached and not force:
        return cached

    people = []
    if channel is not None:
        try:
            old_messages = []
            async for old in channel.history(limit=100):
                old_messages.append(old)
                if len(old_messages) >= 100:
                    break
            people = roster_from_messages(old_messages)
        except Exception as exc:
            print(f"could not read the messages in {channel_id}: {exc}")

    ROSTERS[str(channel_id)] = people
    return people


async def _channel_is_shared(channel_id: str, channel=None) -> bool:
    """Has this channel got more than one person in it?"""
    if channel_id in SHARED_CHANNELS:
        return SHARED_CHANNELS[channel_id]
    shared = False
    try:
        # If the channel already has rows under its shared scope, it has been
        # a room before - even if the tracker has been reset by a restart.
        shared = await db_scope_has_rows(channel_scope(channel_id))
    except Exception as exc:
        print(f"could not check whether {channel_id} is shared: {exc}")
    if not shared:
        # Otherwise ask Discord who has been talking in here.
        roster = await _channel_roster(channel_id, channel)
        if len(roster) >= 2:
            shared = True
            for entry in roster:
                TRACKER.note(channel_id, entry["id"])
    if shared:
        TRACKER.mark_shared(channel_id)
    SHARED_CHANNELS[channel_id] = shared
    return shared


def _channel_lock(channel_id: str) -> asyncio.Lock:
    """The lock that serialises the turns in one channel."""
    lock = CHANNEL_LOCKS.get(channel_id)
    if lock is None:
        lock = asyncio.Lock()
        CHANNEL_LOCKS[channel_id] = lock
    return lock


async def _recent_messages(channel, limit: int = 8,
                           exclude_id=None) -> list[tuple[str, str]]:
    """The last few messages in the channel, as (who, what) pairs.

    The classifier reads these to see who is talking to whom, and whether
    the person has already been answered. They are cached for a couple of
    seconds, so a burst of messages does not mean a burst of API calls.
    """
    channel_id = str(channel.id)
    cached = RECENT_MESSAGES.get(channel_id)
    now = time.monotonic()
    if cached and now - cached[0] < RECENT_TTL:
        return cached[1]

    # During a Discord REST ban, read the room from its own record
    # instead: Supabase is not Discord, and the classifier needs the
    # context far more than it needs it to be live to the second.
    try:
        from discord_utils import rest_cooldown

        cooling = rest_cooldown()
    except Exception:
        cooling = 0.0
    if cooling > 0:
        try:
            from presence import channel_scope
            from storage import db_get_history_all

            rows = await db_get_history_all([channel_scope(channel_id)])
            said = [r for r in (rows or [])
                    if r.get("role") != "tool"
                    and (r.get("content") or "").strip()]
            lines = []
            for row in said[-(limit + 2):]:
                if exclude_id is not None and str(row.get("id")) == str(exclude_id):
                    continue
                who = ("the bot" if row.get("role") == "assistant"
                       else (row.get("name") or "someone"))
                lines.append((who, (row.get("content") or "")[:300]))
                if len(lines) >= limit:
                    break
            RECENT_MESSAGES[channel_id] = (now, lines)
            return lines
        except Exception as exc:
            print(f"could not read recent messages from the record: {exc}")

    lines = []
    try:
        async for msg in channel.history(limit=limit + 2):
            if exclude_id is not None and msg.id == exclude_id:
                continue
            if msg.author.bot:
                who = "the bot"
            else:
                who = msg.author.display_name or msg.author.name
            lines.append((who, (msg.content or "")[:300]))
            if len(lines) >= limit:
                break
    except Exception as exc:
        print(f"could not read the recent messages in {channel_id}: {exc}")
    lines.reverse()
    RECENT_MESSAGES[channel_id] = (now, lines)
    return lines


async def _recent_messages_timed(channel, limit: int = 30) -> list:
    """The last few messages as (who, what, epoch) for the proactive context.

    Unlike `_recent_messages`, which feeds the detector and is deliberately
    just (who, what), this carries the moment each line was said so the
    model can tell a live topic from something that ended days ago. Falls
    back to the room record during a Discord REST ban, same as the detector.
    """
    channel_id = str(channel.id)
    lines = []
    try:
        from discord_utils import rest_cooldown

        cooling = rest_cooldown()
    except Exception:
        cooling = 0.0
    if cooling > 0:
        try:
            from datetime import datetime, timezone

            from presence import channel_scope
            from storage import db_get_history_all

            rows = await db_get_history_all([channel_scope(channel_id)])
            said = [r for r in (rows or [])
                    if r.get("role") != "tool"
                    and (r.get("content") or "").strip()]
            for row in said[-(limit + 2):]:
                stamp = row.get("created_at")
                try:
                    when = (datetime.fromisoformat(str(stamp).replace("+00", "+00:00"))
                            .replace(tzinfo=timezone.utc).timestamp()
                            if stamp else 0.0)
                except Exception:
                    when = 0.0
                who = ("the bot" if row.get("role") == "assistant"
                       else (row.get("name") or "someone"))
                lines.append((who, (row.get("content") or "")[:300], when))
                if len(lines) >= limit:
                    break
            return lines
        except Exception:
            pass
    try:
        async for msg in channel.history(limit=limit + 2):
            who = ("the bot" if msg.author.bot
                   else (msg.author.display_name or msg.author.name))
            when = msg.created_at.timestamp() if msg.created_at else 0.0
            lines.append((who, (msg.content or "")[:300], when))
            if len(lines) >= limit:
                break
    except Exception as exc:
        print(f"could not read timed recent messages in {channel_id}: {exc}")
    lines.reverse()
    return lines


# The messages that have been put in a room's record, so one is never
# stored twice. It is a dict rather than a set so the oldest can be
# dropped when it gets too big.
STORED_MESSAGES: dict[str, float] = {}
STORED_MESSAGES_MAX = 5000

# How often the room's record is filled in from Discord's own history.
# The tick runs every minute, and every fifth one does it: a hole left
# by a deploy is closed in about five minutes rather than for ever.
CATCH_UP_TICK = 0
CATCH_UP_EVERY_TICKS = 5


def _record_scope(channel_id: str, user_id: str) -> str:
    """Where a message in this room belongs.

    The same place the turn itself writes to: the room's own scope when
    it is a room, and the person's own scope when it is a private chat.
    A detached room always keeps its own messages to itself.
    """
    if is_detached(channel_id) or TRACKER.is_shared(channel_id):
        return channel_scope(channel_id)
    return str(user_id)


async def _catch_up_rooms(limit: int = 300) -> None:
    """Fill the holes in the rooms' records, from Discord's own history.

    The bot writes down every message it sees. But it does not see every
    message: when it is asleep, restarting or deploying, the room keeps
    talking and the bot is not there, and those messages were never
    written down at all.

    Measured on the live room on the 30th of November: the room had 806
    messages from people inside the record's own window, and the record
    held 229 of them. 577 messages - 72% of what had been said - were in
    no scope at all, and not one of the 283 rows that were there carried
    the name of who said it. The model was asked to answer "what was she
    mad about" out of a room that was missing most of what had been said
    in it, and with every speaker anonymous.

    So the room's record is filled in from Discord's own history of the
    channel: the messages that are missing are added with the name of
    the person who said them, the ones that are there but nameless are
    repaired, and the ones that are there twice are kept once.

    This runs when the bot comes online and again every few minutes, so
    a hole left by a deploy is closed in minutes rather than for ever.
    """
    try:
        from storage import db_list_chat_channels

        channels = await db_list_chat_channels()
    except Exception as exc:
        print(f"catch-up: could not read the chat channels: {exc}")
        return

    for channel_id in channels:
        if is_detached(channel_id):
            continue
        try:
            channel = bot.get_channel(int(channel_id))
            if channel is None:
                channel = await bot.fetch_channel(int(channel_id))
        except Exception as exc:
            print(f"catch-up: could not open {channel_id}: {exc}")
            continue
        if channel is None:
            continue
        try:
            from catchup import catch_up_room

            report = await catch_up_room(channel, channel_scope(channel_id),
                                         limit=limit)
        except Exception as exc:
            print(f"catch-up: failed in {channel_id}: {exc}")
            continue
        if report.get("added") or report.get("repaired") or report.get("removed"):
            print(f"catch-up in {channel_id}: {report.get('added', 0)} messages "
                  f"added, {report.get('repaired', 0)} repaired, "
                  f"{report.get('removed', 0)} duplicates removed"
                  + (f" ({report['error']})" if report.get("error") else ""))


async def _store_room_message(message, channel_id: str) -> None:
    """Keep every message in the room's own record.

    The bot only used to store the messages it answered, so the room's
    history was a history of the bot's own conversation: the model could
    see what it had said and what it had been asked, and not one word of
    what the people had been saying to each other in between.

    The model is given the whole room now, so the whole room has to be
    in there. This is the quiet half of that: the message the bot
    answered is stored by the turn itself, and this stores the ones it
    did not answer.
    """
    message_id = str(message.id)
    if message_id in STORED_MESSAGES:
        return

    content = (message.content or "").strip()
    if not content:
        return

    try:
        scope = _record_scope(channel_id, str(message.author.id))
        if not scope:
            return
        # Who said it. The room's record used to keep the words and throw
        # the speaker away, so the model read a room where it could not
        # tell Jade's line from Damian's - and "what was she mad about"
        # was unanswerable from the room it was asked in.
        speaker = ""
        try:
            speaker = (person_entry(message.author) or {}).get("plain") or ""
        except Exception:
            speaker = ""
        await db_add_message(scope, "user", content, name=speaker or None)
    except Exception as exc:
        print(f"could not store the message in {channel_id}: {exc}")
        return

    STORED_MESSAGES[message_id] = time.time()
    while len(STORED_MESSAGES) > STORED_MESSAGES_MAX:
        oldest = next(iter(STORED_MESSAGES))
        STORED_MESSAGES.pop(oldest, None)


async def _remember_bot_message(scope: str, content: str) -> None:
    """Keep a message the bot sent on its own in the record.

    The same reason as the proactive lines: the bot has to be able to
    recognise its own words when somebody asks about them later. A
    scheduled message is one the bot sends with nobody there to ask it,
    so it belongs in the record just as much as a line it starts by
    itself.

    `scope` is where it goes: the person's own scope for a private
    message, the room's own scope for one posted in a room.
    """
    if not scope or not (content or "").strip():
        return
    try:
        await db_add_message(scope, "assistant", content)
    except Exception as exc:
        print(f"could not record the bot's message in {scope}: {exc}")


def _model_decides(chat_on: bool) -> bool:
    """Does the answering model decide whether the bot speaks?

    In a room with chat mode on, it does. The quick scanner still reads
    the room - it says whether a message looks finished and how big a
    reply it wants - but it no longer decides whether the bot answers.
    The model is given the whole room and says for itself whether the
    message in front of it is for it, and it can answer with NO_REPLY
    and say nothing.

    Everywhere else - a private chat, a room with chat mode off - the
    scanner still decides, because there is no room to read.
    """
    return bool(chat_on and MODEL_DECIDES)


def _reply_target(message) -> str:
    """The name of the person a message is replying to, if it is a person.

    A Discord reply says who the message is for. That is exact, and it is
    the single most useful thing to know about a message in a room: most
    of what the bot answered in the log were replies to the other person.
    """
    ref = getattr(message, "referenced_message", None)
    if ref is None:
        return ""
    author = getattr(ref, "author", None)
    if author is None or getattr(author, "bot", False):
        # A reply to the bot is already handled structurally.
        return ""
    return author.display_name or author.name or ""


def _reply_fact(message) -> str:
    """What the message is a reply to, or what it mentions - as Discord sees it.

    "you" - it replies to one of the bot's own messages, or it mentions
    the bot. "somebody else" - it replies to another person in the room,
    or it mentions one. "" - there is no reply and no mention.

    This is the fact the deciding model was missing. Discord knows exactly
    who a message is for, and the model had to work it out from the words
    alone - which it can do, but not always. Measured over the real room:
    without it the model stayed quiet on messages that were plainly for
    the bot and answered messages that were plainly for the other person.
    With it, it decides on the room's own words instead of guessing.

    But it is not left to the model either. Told that a message was a
    reply to somebody else, the model still answered half of them - it
    read the fact and answered anyway ("the last message was for jade_m8,
    not you - so i shouldn't answer. but since you..."). So the fact
    decides in the code, where it is exact, and the model is asked only
    about the messages Discord cannot place.
    """
    try:
        if bot.user.mentioned_in(message):
            return "you mentioned"
    except Exception:
        pass

    ref = getattr(message, "referenced_message", None)
    if ref is not None:
        author = getattr(ref, "author", None)
        if author is not None and getattr(author, "bot", False):
            # One of the bot's own messages, or another bot's. Only the
            # bot's own messages are for the bot.
            #
            # The bot's own user id is the ground truth here. The cache
            # of its message ids is not: it is empty until the bot has
            # sent something, and it is empty again after a restart, so
            # a reply to the bot's own message from before the restart
            # would have been read as a reply to somebody else - and the
            # bot would have gone quiet on a message that was plainly
            # for it.
            try:
                if int(getattr(author, "id", 0)) == int(bot.user.id):
                    return "you"
            except (TypeError, ValueError):
                pass
            channel_id = str(getattr(message.channel, "id", ""))
            ref_id = getattr(ref, "id", None)
            if ref_id and ref_id in BOT_MESSAGE_IDS.get(channel_id, set()):
                return "you"
            # Another bot's message. The bot does not answer for other
            # bots, so this is a message for somebody else.
            return "somebody else"
        if author is not None:
            return "somebody else"

    # A mention of somebody who is not the bot: the message is for them.
    mentions = getattr(message, "mentions", None) or []
    for user in mentions:
        try:
            if int(getattr(user, "id", 0)) != int(bot.user.id):
                return "somebody else mentioned"
        except Exception:
            continue

    return ""


def _answers_the_bot(message) -> bool:
    """Is this message for the bot?

    A mention, a reply to one of the bot's own messages, or a message in
    a private chat. It is what decides whether the bot's unprompted line
    was answered - a message in the room that was for somebody else is
    not an answer, and counting it as one is what let the bot keep
    talking into a conversation that was not with it.
    """
    if getattr(message.author, "bot", False):
        return False
    try:
        if bot.user.mentioned_in(message):
            return True
    except Exception:
        pass
    ref = getattr(message, "referenced_message", None)
    if ref is not None:
        author = getattr(ref, "author", None)
        if author is not None and getattr(author, "bot", False):
            # Only the bot's own messages count. A reply to another
            # bot's message is not an answer to the bot - the same
            # mistake in the other direction, and the same fix: the
            # bot's own user id is the ground truth, and the cache of
            # its message ids is only a fallback for it.
            try:
                if int(getattr(author, "id", 0)) == int(bot.user.id):
                    return True
            except (TypeError, ValueError):
                pass
            ref_id = getattr(ref, "id", None)
            channel_id = str(getattr(message.channel, "id", ""))
            if ref_id and ref_id in BOT_MESSAGE_IDS.get(channel_id, set()):
                return True
    return False


def _remember_bot_messages(channel_id: str, messages) -> None:
    """Record the bot's own message ids, so replies to them are noticed."""
    ids = BOT_MESSAGE_IDS.setdefault(channel_id, set())
    for message in messages or []:
        message_id = getattr(message, "id", None)
        if message_id:
            ids.add(message_id)
    if len(ids) > BOT_MESSAGE_ID_LIMIT:
        # Keep the most recent ones.
        for message_id in list(ids)[:-BOT_MESSAGE_ID_LIMIT]:
            ids.discard(message_id)


async def _scope_plan(channel_id, user_id, is_dm=False):
    """Where this turn reads from, and where it writes to.

    In a room the conversation and the memory are shared, so the channel's
    scope is read as well as the person's own, and new rows are written to
    the channel's scope.

    A detached room - one that knows the whole picture but shares nothing
    - reads every scope the bot has and writes only its own. See scopes.py.
    """
    return await scope_plan(channel_id, user_id, tracker=TRACKER, is_dm=is_dm)


# ---------------------------------------------------------------------------
# Keep-alive web server
# ---------------------------------------------------------------------------
app = Flask(__name__)


@app.route("/")
def home():
    # The commit that is running. Render puts it in the environment, so a
    # deploy can be confirmed from outside instead of guessed at from the
    # bot's behaviour.
    commit = os.environ.get("RENDER_GIT_COMMIT", "").strip()
    if commit:
        return f"Bot is alive - {commit[:10]}\n"
    return "Bot is alive\n"


@app.route("/health")
def health():
    """Is Discord connected, and how long since the last message?

    The incident this page exists for: Render woke the service, the web
    server answered, and Discord was never connected - so the bot looked
    alive and was not. 503 here is a bot that cannot answer.
    """
    import urllib.request

    try:
        port = int(os.environ.get("PORT", 3000))
    except ValueError:
        port = 3000
    base = os.environ.get("PUBLIC_URL") or f"http://127.0.0.1:{port}"

    ok = bool(READY.get("called")) and bool(
        getattr(bot, "is_ready", lambda: False)())
    waits = LAST_LOGIN.get("tries", 0)

    body = {
        "ok": ok,
        "discord": "connected" if ok else "not connected",
        "route": DISCORD_ROUTE,
        "rest_relay": bool(config.DISCORD_API_PROXY),
        "on_ready_at": READY.get("at"),
        "login_tries": waits,
    }
    try:
        from latex_render import renderer_status

        body["math"] = renderer_status()
    except Exception as exc:
        body["math"] = {"mode": "unavailable", "error": str(exc)[:120]}
    if ok:
        # Keep the container warm: a request that leaves the process may
        # not count as traffic for the platform that is deciding whether to
        # sleep it, so also hit our own public URL.
        try:
            urllib.request.urlopen(f"{base}/", timeout=10).read()
        except Exception:
            pass
    from flask import jsonify

    return (jsonify(body), 200 if ok else 503)


@app.route("/proactive")
def proactive_status():
    """What the proactive tick thinks it is doing.

    The tick is the quietest part of the bot. When it stops, nothing
    happens and there is nothing to look at - so this is the outside view
    of it: the settings, the clock, whether the tick is alive, and what
    the gate says about each room. It is how a silence gets explained.
    """
    import time as _time

    from proactive import gate, in_quiet_hours, state_for

    out = []
    try:
        from config import (PROACTIVE_ENABLED, PROACTIVE_MAX_IDLE_MINUTES,
                            PROACTIVE_MIN_GAP_MINUTES,
                            PROACTIVE_MIN_IDLE_SECONDS,
                            PROACTIVE_QUIET_HOURS, PROACTIVE_TICK_SECONDS)
        out.append(f"enabled: {PROACTIVE_ENABLED}  tick: {PROACTIVE_TICK_SECONDS}s  "
                   f"idle: {PROACTIVE_MIN_IDLE_SECONDS}s  gap: {PROACTIVE_MIN_GAP_MINUTES}m")
        out.append(f"quiet hours: {PROACTIVE_QUIET_HOURS or 'none'}  "
                   f"max idle: {PROACTIVE_MAX_IDLE_MINUTES} minutes"
                   if PROACTIVE_MAX_IDLE_MINUTES else
                   f"quiet hours: {PROACTIVE_QUIET_HOURS or 'none'}  "
                   f"max idle: none")
    except Exception as exc:
        out.append(f"settings: FAILED ({exc})")

    local = _time.strftime("%Y-%m-%d %H:%M:%S %Z", _time.localtime())
    utc = _time.strftime("%Y-%m-%d %H:%M:%S", _time.gmtime())
    out.append(f"local: {local}   utc: {utc}   TZ env: "
               f"{os.environ.get('TZ', '(unset)')}")
    try:
        out.append(f"in quiet hours now: {in_quiet_hours(_time.localtime())}")
    except Exception as exc:
        out.append(f"quiet hours check failed: {exc}")

    out.append(f"tick task: {_tick_state()}")
    out.append(f"discord login: tries={LAST_LOGIN['tries']} "
               f"error={LAST_LOGIN['error'] or 'none'} "
               f"at={LAST_LOGIN['at'] or '-'}")
    out.append(f"last tick error: {LAST_TICK_ERROR.get('error') or 'none'}"
               f"{' at ' + LAST_TICK_ERROR['at'] if LAST_TICK_ERROR.get('at') else ''}"
               f"   last good tick: {LAST_TICK_ERROR.get('ok') or '-'}")
    out.append(f"schedule tick: {_schedule_state()}")
    try:
        from schedule import now_vietnam

        out.append(f"vietnam time: {now_vietnam().strftime('%Y-%m-%d %H:%M:%S')}")
    except Exception as exc:
        out.append(f"vietnam time: FAILED ({exc})")
    out.append(f"on_ready: called={READY.get('called')} at="
               f"{time.strftime('%H:%M:%S', time.localtime(READY['at'])) if READY.get('at') else '-'}"
               f" error={READY.get('error') or 'none'}")
    out.append(f"rooms known in memory: {list(SHARED_CHANNELS.keys()) or 'none'}")

    try:
        from storage import db_list_chat_channels

        channels = asyncio.run(db_list_chat_channels())
    except Exception as exc:
        channels = []
        out.append(f"chat channels: FAILED ({exc})")
    else:
        out.append(f"chat channels: {channels}")

    now = _time.time()
    for cid in channels:
        state = state_for(cid)
        ok, why = gate(cid, now=now)
        last = state.last_human
        idle = f"{(now - last) / 60:.0f}m" if last else "never"
        out.append(f"  {cid}: shared={SHARED_CHANNELS.get(str(cid))} "
                   f"idle={idle} gate={ok} ({why})")
        # The subjects she has already brought up, and the model this
        # room chose. Both are the outside view of a decision that is
        # otherwise invisible.
        subjects = ", ".join(state.subjects) or "none"
        out.append(f"    subjects: {subjects}")
        # The state the bot keeps about its own behaviour: how many lines
        # nobody answered, how many it said this hour, whether the room
        # told it to be quiet, and the language it was told to use.
        quiet_for = 0
        if state.silenced_until > now:
            quiet_for = int((state.silenced_until - now) / 60)
        hour = len([t for t in state.hour_stamps if now - t < 3600])
        # The language the bot is actually using, not the one somebody
        # asked for once. A request that has expired is no longer the
        # language of the room, and showing it as if it were is a lie
        # about what the bot is doing.
        try:
            from proactive import current_language

            asked = current_language(cid, now)
        except Exception:
            asked = ""
        if asked:
            language = f"{asked} (asked for)"
        elif state.language:
            language = "the room itself (an old request has expired)"
        else:
            language = "the room itself"
        out.append(f"    unanswered: {state.ignored}  this hour: {hour}  "
                   f"quiet for: {quiet_for}m  "
                   f"language: {language}")
        if state.end_gap:
            out.append(f"    conversation-end gap: {int(state.end_gap)}s "
                       f"| active chat speed: {state.active_rate} msg/min")
            try:
                _ev = json.loads(state.end_gap_evidence or "{}")
                _q = _ev.get("quality") or {}
                if _q:
                    out.append(
                        f"    detector calibration: FIR {_q.get('fir')} "
                        f"({_q.get('unprompted_answered')}/"
                        f"{_q.get('unprompted')} unprompted answered) "
                        f"| MIR {_q.get('mir')} "
                        f"({_q.get('direct_answered')}/"
                        f"{_q.get('direct_calls')} direct calls answered)")
            except Exception:
                pass
        if state.solved_end:
            out.append(f"    last conversation solved at: {int(state.solved_end)}")
        _led = FACTCHECK.get(cid)
        if _led is not None:
            out.append("    detector counts: " + ", ".join(
                f"{k} {v}" for k, v in _led.log.counts.items()))
            for _line in _led.log.lines[-3:]:
                out.append(f"    decision: {_line}")
        try:
            model = asyncio.run(_room_model(cid))
        except Exception:
            model = ""
        out.append(f"    model: {model or 'the default chain'}")

        # What the bot last decided in this room, and when. A silence
        # with no reason is a mystery, and the only other place the
        # reason exists is the logs, which nobody can read.
        if state.last_decision:
            when = (time.strftime("%H:%M:%S", time.localtime(state.last_decision_at))
                    if state.last_decision_at else "-")
            out.append(f"    last decision ({when}): {state.last_decision}")

    # What the decision has to work with. The news is the one thing it
    # can bring that the room has not already said, so whether the feed
    # is alive is part of whether the bot has anything to say.
    #
    # This is what the tick read, not a read of its own: the Discord
    # client needs a task to read a channel, and this page runs in its
    # own thread. The tick reads the feed every minute anyway.
    try:
        items = NEWS_CACHE[1] if NEWS_CACHE else []
        status = NEWS_STATUS or {}
        out.append(f"news items for the decision: {len(items)}")
        out.append(f"  posts read: {status.get('seen', '?')}  "
                   f"digests in them: {status.get('parsed', '?')}  "
                   f"channel found: {status.get('channel', '?')}"
                   + (f"  error: {status.get('error')}"
                      if status.get("error") else ""))
        # Which channel the news came from. The digest bot could post in
        # one of the candidates and not the other, and a feed that reads
        # one channel goes quiet without saying why.
        for cid, numbers in (status.get("channels") or {}).items():
            out.append(f"  channel {cid}: {numbers.get('parsed', 0)} digests "
                       f"in {numbers.get('seen', 0)} posts"
                       + (f"  ({numbers.get('error')})"
                          if numbers.get("error") else ""))
        for item in items[:3]:
            try:
                from newsfeed import brief

                text = brief(item)
            except Exception:
                text = str(item)[:120]
            if text:
                out.append(f"  - {text[:160]}")
    except Exception as exc:
        out.append(f"news items for the decision: FAILED ({exc})")

    # And the other way in: the search the decision can ask for before it
    # speaks. Without a key it has nothing to look up, and a line about
    # something current is a line it cannot check.
    try:
        from config import LANGSEARCH_API_KEY

        if LANGSEARCH_API_KEY:
            out.append("the search before speaking: ready")
        else:
            out.append("the search before speaking: NO KEY - it can only "
                       "talk about what is in the room")
    except Exception as exc:
        out.append(f"the search before speaking: FAILED ({exc})")

    return "\n".join(out) + "\n"


def run_flask():
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 3000)))


def keep_alive():
    """Serve the status pages, and keep the container warm.

    The keep-alive is not cosmetic. Render's free tier sleeps a service
    that gets no traffic, and the log showed what waking it then costs:
    `hibernate-wake-error`, a 503 for the room, and a bot that cannot
    answer. So the process pings its own public URL on a timer - a request
    the platform sees - and the page it pings is the health one, so a
    failure to connect to Discord is visible rather than silent.
    """
    Thread(target=run_flask, daemon=True).start()
    Thread(target=_keep_warm, daemon=True).start()
    Thread(target=_watch_gateway, daemon=True).start()


def _keep_warm():
    """Ping our own health page forever, so the platform does not sleep."""
    import urllib.request

    every = float(os.getenv("KEEP_WARM_SECONDS", "300"))
    port = int(os.environ.get("PORT", 3000))
    base = os.environ.get("PUBLIC_URL") or f"http://127.0.0.1:{port}"
    while True:
        try:
            urllib.request.urlopen(f"{base}/health", timeout=15).read()
        except Exception:
            # A failure here is logged by the next real check, not by this.
            pass
        time.sleep(every)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp")

# Discord's own limit for a file from a bot without a boosted server.
# A file over it is not sent - the name and the size are posted instead,
# so the person knows what came out of the run.
ATTACH_MAX_BYTES = 8 * 1024 * 1024


async def attach_images(target, files: list, caption: str = None):
    """Attach the files the agent produced during its turn.

    Not only the images. A script that writes a CSV has produced
    something worth having, and the person who asked for it cannot use a
    file that was downloaded, kept on the bot's disk and never sent.
    """
    items = [f for f in (files or []) if f and os.path.exists(f)]
    if not items:
        return
    sender = target.send if hasattr(target, "send") else target.channel.send
    for path in items:
        name = os.path.basename(path)
        try:
            size = os.path.getsize(path)
            if size > ATTACH_MAX_BYTES:
                await sender(f"⚠️ {name} is {size // 1024 // 1024} MB, which is "
                             f"over what I can send here.")
                continue
            await sender(file=discord.File(path))
        except Exception as exc:
            await sender(f"⚠️ Could not attach {name}: {exc}")


@bot.command(name="ask")
async def ask(ctx, *, question: str):
    plan = await _scope_plan(ctx.channel.id, ctx.author.id)
    roster = await _channel_roster(str(ctx.channel.id), ctx.channel)
    result = await get_nvidia_response_full(
        ctx.author.id,
        question,
        ctx.channel,
        attachments=ctx.message.attachments,
        scopes=plan.read,
        write_scope=plan.primary,
        write_scopes=plan.write,
        shared=plan.shared,
        speaker=person_entry(ctx.author),
        roster=roster,
    )
    await send_long(ctx, result["answer"], footer=result["footer"])
    await attach_images(ctx, result.get("files") or [])


@bot.command(name="run")
async def run_code(ctx, language: str = "python", *, code: str):
    """Run a snippet. Usage: !run python print("hello")"""
    files = []
    if language.lower() in ("python", "python3", "py"):
        if not getattr(config, "DAYTONA_API_KEY", ""):
            # The fast sandbox is only there when Daytona is configured.
            # Without it, Kaggle runs the snippet - slower, but it works,
            # and it has the network the sandbox does not have.
            import kaggle_backend

            state_dir = os.path.join(BASE_DIR, "kaggle", str(ctx.author.id))
            result = await kaggle_backend.run_code(
                code, timeout=600, state_dir=state_dir)
            text = kaggle_backend.format_output(
                result, state_rel=os.path.relpath(state_dir, BASE_DIR))
            files = [f.get("saved_path") or f.get("path")
                     for f in result.get("files") or []
                     if not (f.get("name") or "").endswith(".log")]
        else:
            text = await run_code_in_sandbox(code, language)
    else:
        if not getattr(config, "DAYTONA_API_KEY", ""):
            # Only Kaggle runs Python, so the other languages have
            # nowhere to go. Say that, rather than "code execution is
            # unavailable", which reads like the bot is broken.
            text = ("Only Python can be run right now - the sandbox that "
                    "runs JavaScript, TypeScript and shell is not "
                    "configured. Run it as Python instead.")
        else:
            text = await run_code_in_sandbox(code, language)
    await send_long(ctx, text, code_block=True)
    if files:
        await attach_images(ctx, [f for f in files if f and os.path.exists(f)])


@bot.command(name="search")
async def search_web(ctx, *, query: str):
    """Search the web. Usage: !search latest AI news"""
    result = await web_search(query)
    await send_long(ctx, result)


@bot.command(name="calc")
async def calc(ctx, *, query: str):
    """Compute with WolframAlpha. Usage: !calc integrate x^2 from 0 to 3"""
    result = await wolfram_alpha(query)
    await send_long(ctx, result)


@bot.command(name="research")
async def research(ctx, *, topic: str):
    """Start a background research job. Usage: !research AI capex financing"""
    await start_agent_task("research", topic, ctx.channel, ctx.author.id)


@bot.command(name="agent")
async def agent_cmd(ctx, agent_name: str, *, topic: str):
    """Delegate to a specialist agent. Usage: !agent analyze AI capex model"""
    if get_agent(agent_name) is None:
        await ctx.send(f"Unknown agent '{agent_name}'. Available: {', '.join(AGENTS)}.")
        return
    await start_agent_task(agent_name, topic, ctx.channel, ctx.author.id)


@bot.command(name="agents")
async def agents_cmd(ctx):
    """List the specialist agents. Usage: !agents"""
    lines = [f"`{name}` ({spec['label']}) — {spec['description']}" for name, spec in AGENTS.items()]
    await ctx.send("**Agents**\n" + "\n".join(lines))


# ---------------------------------------------------------------------------
# The schedule
# ---------------------------------------------------------------------------
#
# A message the bot sends at a time Damian chose. The command sets it,
# the tick sends it, and the schedule lives in the database so a restart
# does not lose it.

SCHEDULE_TASK: asyncio.Task | None = None

SCHEDULE_HELP = (
    "**schedule** — a message I send at a time you choose\n"
    "`!schedule <time> <days> to <person>: <message>`\n"
    "  `!schedule 8:00 daily to jade: good morning`\n"
    "  `!schedule 20:00 weekdays to 909453181916938301: standup at 8`\n"
    "  `!schedule 9:30 mon,wed,fri to jade: ... in #model`\n"
    "  `!schedule 14:30 once to jade: nhắc em đi học`\n"
    "Times are Vietnam's. A bare hour is a 24-hour one (`20` is eight in "
    "the evening); `8pm` works too.\n"
    "Days: `daily`, `weekdays`, `weekends`, or a list (`mon,tue`).\n"
    "`once` instead of days - one message, at the next time that comes "
    "round, and then it deletes itself.\n"
    "It goes to the person privately, unless you say `in #room`, and then "
    "it is posted there. Either way it carries their tag, so it is a "
    "message to them and not just a line from me.\n"
    "`!schedule list` — what is set. `!schedule clear <id>` — remove one."
)


def _schedule_from_row(row: dict) -> dict:
    """A stored schedule, in the shape the schedule module expects."""
    days = [int(part) for part in str(row.get("days") or "").split(",")
            if part.strip().isdigit()]
    return {
        "id": row.get("id") or "",
        "hour": int(row.get("hour") or 0),
        "minute": int(row.get("minute") or 0),
        "days": days or list(schedule_module.EVERY_DAY),
        "once": "1" if row.get("once") else "",
        "to": row.get("to") or "",
        "to_name": row.get("to_name") or "",
        "message": row.get("message") or "",
        "where": row.get("where") or "dm",
        "channel": row.get("channel") or "",
        "owner": row.get("owner") or "",
        "set_in": row.get("set_in") or "",
        "fired": row.get("fired") or "",
    }


async def _resolve_schedule_person(name: str) -> tuple[str, str]:
    """Who a schedule is for, as (id, name).

    A name is looked up among the people the bot has met, and an id is
    taken as it is. The people are read from the channels themselves, so
    a name nobody is listed in the code still works.

    The two people the room is built around - Damian and Jade - are also
    in the configuration, so a schedule for Jade can be set even in a
    room where she has not spoken for a week.
    """
    raw = (name or "").strip().lstrip("@").strip()
    if not raw:
        return "", ""

    # An id is an id.
    if raw.isdigit() and len(raw) >= 5:
        entry = people_registry.SEEN.get(raw)
        return raw, (entry or {}).get("plain") or raw

    entry = people_registry.find_person(raw)
    if entry:
        return entry["id"], entry.get("plain") or entry.get("name") or raw

    # The people in the configuration. Their names are the ones they go
    # by in the room - "jade" and "damian" - and the bot has met them
    # under those names.
    wanted = raw.lower()
    for user_id, configured_name in (
            (getattr(config, "JADE_DISCORD_ID", ""), "jade"),
            (getattr(config, "DAMIAN_DISCORD_ID", ""), "damian")):
        if not user_id:
            continue
        if wanted in (configured_name, configured_name + "_m8"):
            known = people_registry.SEEN.get(str(user_id))
            return str(user_id), (known or {}).get("plain") or configured_name
    return "", ""


@bot.command(name="schedule")
async def schedule_cmd(ctx, *, argument: str = ""):
    """Set a message to send at a time. Usage: !schedule 8:00 daily to jade: hi"""
    from storage import (db_delete_schedule, db_list_schedules,
                         db_set_schedule, _schedule_id)

    argument = (argument or "").strip()

    if not argument or argument.lower() in ("help", "?"):
        await ctx.send(SCHEDULE_HELP)
        return

    if argument.lower().startswith("list"):
        rows = await db_list_schedules()
        if not rows:
            await ctx.send("Nothing is scheduled.")
            return
        lines = [f"`{row['id']}` {schedule_module.describe(_schedule_from_row(row))}"
                 for row in rows]
        await ctx.send("**Scheduled**\n" + "\n".join(lines))
        return

    if argument.lower().startswith("clear"):
        parts = argument.split()
        if len(parts) < 2:
            await ctx.send("Which one? `!schedule clear <id>` — "
                           "`!schedule list` shows the ids.")
            return
        await db_delete_schedule(parts[1].strip())
        await ctx.send(f"Removed `{parts[1].strip()}`.")
        return

    try:
        parsed = schedule_module.parse(argument)
    except schedule_module.ScheduleError as exc:
        await ctx.send(f"{exc}\n\n{SCHEDULE_HELP}")
        return

    to_id, to_name = await _resolve_schedule_person(parsed["to"])
    if not to_id:
        await ctx.send(f"I do not know who '{parsed['to']}' is. Give me the "
                       "name somebody in the room goes by, or their Discord id.")
        return

    # The room a message posted in one has to be found again.
    channel_id = ""
    if parsed["where"] == "channel":
        wanted = parsed["channel"].strip().lower()
        found = None
        for channel in getattr(ctx.guild, "text_channels", []):
            if channel.name.lower() == wanted:
                found = channel
                break
        if found is None:
            await ctx.send(f"I cannot see a channel called '{parsed['channel']}'.")
            return
        channel_id = str(found.id)

    schedule_id = _schedule_id()
    await db_set_schedule(schedule_id, {
        "hour": parsed["hour"],
        "minute": parsed["minute"],
        "days": ",".join(str(d) for d in parsed["days"]),
        "once": "1" if parsed.get("once") else "",
        "to": to_id,
        "to_name": to_name,
        "message": parsed["message"],
        "where": parsed["where"],
        "channel": channel_id,
        "owner": str(ctx.author.id),
        "set_in": str(ctx.channel.id),
        "fired": "",
    })

    where = ("privately" if parsed["where"] == "dm"
             else f"in #{parsed['channel']}")
    await ctx.send(f"Set `{schedule_id}` — {schedule_module.format_time(parsed)} "
                   f"{schedule_module.format_days(parsed)}, to {to_name} "
                   f"{where}.")


@bot.command(name="jobs")
async def jobs_cmd(ctx):
    """List background jobs. Usage: !jobs"""
    jobs = list_jobs()
    if not jobs:
        await ctx.send("No jobs have run yet.")
        return
    lines = []
    for job in jobs[-10:]:
        lines.append(
            f"`{job_label(job['id'])}` [{job['status']}] "
            f"({job.get('agent', 'research')}) {job['topic'][:70]}"
        )
    await ctx.send("**Jobs**\n" + "\n".join(lines))


@bot.command(name="cancel")
async def cancel_job_cmd(ctx, job_id: str):
    """Cancel a running research job. Usage: !cancel #3"""
    await ctx.send(cancel_job(job_id))


@bot.command(name="feedback")
async def feedback_cmd(ctx, *, text: str = ""):
    """Leave feedback for the bot's improvement loop. Usage: !feedback <text>

    The note is stored, and the owner's morning script picks the pending
    ones up as the next goal (see storage.py, "Feedback"). With nothing
    pending it goes back to improving the detector - when to talk and
    when to stay silent.
    """
    text = (text or "").strip()
    if not text:
        await ctx.send("feedback on what? `!feedback <what to improve>`")
        return
    from storage import db_add_feedback

    try:
        fid = await db_add_feedback(
            text, author=str(getattr(ctx.author, "name", "") or ctx.author.id),
            source="discord", channel_id=str(ctx.channel.id))
    except Exception as exc:
        await ctx.send(f"I couldn't store that feedback just now ({exc}).")
        return
    await ctx.send(f"📝 feedback #{fid} noted - it joins the improvement "
                   "queue for the next round.")


@bot.command(name="feedbacks")
async def feedbacks_cmd(ctx):
    """List the feedback still waiting to be picked up."""
    from storage import db_list_feedback

    try:
        rows = await db_list_feedback("pending", limit=10)
    except Exception as exc:
        await ctx.send(f"I couldn't read the feedback queue just now ({exc}).")
        return
    if not rows:
        await ctx.send("No feedback waiting - the queue is clear.")
        return
    lines = ["Feedback waiting to be picked up:"]
    for row in rows:
        lines.append(f"- #{row['id']} ({row.get('author') or '?'}): "
                     f"{str(row.get('text') or '')[:160]}")
    await ctx.send("\n".join(lines))


@bot.command(name="remember")
async def remember(ctx, key: str, *, value: str):
    # In a room, everybody should know the fact - so it is stored against
    # the channel as well as against the person who said it. In a detached
    # room it is stored only against the room, because the person's own
    # scope is read in every other room.
    plan = await _scope_plan(ctx.channel.id, ctx.author.id)
    for scope in plan.write:
        await db_set_fact(scope, key, value)
    await ctx.send(f"Remembered: {key} = {value}")


@bot.command(name="recall")
async def recall(ctx, key: str):
    plan = await _scope_plan(ctx.channel.id, ctx.author.id)
    facts = await db_get_user_facts_multi(plan.read)
    val = facts.get(key)
    await ctx.send(f"{key}: {val}" if val else "I don't remember that.")


@bot.command(name="forget")
async def forget(ctx, key: str):
    """Forget a stored fact, and any long-term memory that mentions it."""
    # The scopes this room writes to: in a room, the person and the room;
    # in a detached room, only the room - so a thing said in there can be
    # forgotten there and nowhere else.
    plan = await _scope_plan(ctx.channel.id, ctx.author.id)
    scopes = list(plan.write)

    for scope_key in scopes:
        await db_delete_fact(scope_key, key)

    forgotten = 0
    try:
        from memory import forget_memories, is_available

        if await is_available():
            for scope_key in scopes:
                forgotten += await forget_memories(scope_key, key)
    except Exception as exc:
        print(f"could not forget semantic memories: {exc}")

    if forgotten:
        await ctx.send(
            f"Forgot {key}, and {forgotten} remembered "
            f"{'detail' if forgotten == 1 else 'details'} that mentioned it."
        )
    else:
        await ctx.send(f"Forgot {key}.")


@bot.command(name="sendfile")
async def send_file_cmd(ctx, file_path: str):
    """Send a file from the workspace as a Discord attachment. Usage: !sendfile path/to/file.txt"""
    try:
        path = safe_path(file_path)
    except ValueError as e:
        await ctx.send(str(e))
        return
    if not os.path.exists(path):
        await ctx.send(f"File not found: {file_path}")
        return
    try:
        await ctx.send(file=discord.File(path))
    except Exception as e:
        await ctx.send(f"Error sending file: {e}")


@bot.command(name="listfiles")
async def list_files_cmd(ctx, directory: str = ""):
    """List files in the workspace directory. Usage: !listfiles [subdir]"""
    try:
        target_dir = safe_path(directory) if directory else BASE_DIR
    except ValueError as e:
        await ctx.send(str(e))
        return
    if not os.path.isdir(target_dir):
        await ctx.send(f"Not a directory: {directory}")
        return
    try:
        entries = os.listdir(target_dir)
        if not entries:
            await ctx.send("Directory is empty")
            return
        lines = []
        for entry in sorted(entries):
            full = os.path.join(target_dir, entry)
            if os.path.isdir(full):
                lines.append(f"📁 {entry}/")
            else:
                size = os.path.getsize(full)
                lines.append(f"📄 {entry} ({size} bytes)")
        response = "\n".join(lines[:50])
        if len(entries) > 50:
            response += f"\n...and {len(entries) - 50} more"
        await ctx.send(response)
    except Exception as e:
        await ctx.send(f"Error listing files: {e}")


@bot.command(name="chatmode")
async def chatmode(ctx, action: str):
    """Toggle chat mode for this channel. Usage: !chatmode on|off"""
    action = action.lower()
    if action not in ("on", "off"):
        await ctx.send("Usage: !chatmode on|off")
        return
    enabled = action == "on"
    await db_set_chat_mode(str(ctx.channel.id), enabled)
    status = "enabled" if enabled else "disabled"
    await ctx.send(
        f"Chat mode {status} for this channel. The bot will now join in when "
        f"there is something useful to add - a request, or a question about "
        f"something it is good at - instead of answering every message."
    )


@bot.command(name="proactive")
async def proactive_cmd(ctx):
    """Show the proactive settings, with a button to switch it."""
    channel_id = str(ctx.channel.id)
    try:
        enabled = await db_is_proactive_enabled(channel_id)
    except Exception as exc:
        enabled = None
        print(f"could not read the proactive setting for {channel_id}: {exc}")

    text = _proactive_text(enabled)
    await ctx.send(text, view=ProactiveToggle(enabled))


def _proactive_text(enabled) -> str:
    """The line that says what the switch is doing."""
    if enabled is None:
        return ("I could not read the proactive setting for this room, so "
                "the button may not work.")
    if enabled:
        return ("Proactive talking is ON for this room - I start things "
                "here on my own when it has gone quiet.")
    return ("Proactive talking is OFF for this room - I stay quiet unless "
            "somebody says something to me.")


class ProactiveToggle(discord.ui.View):
    """A button that switches proactive talking on and off for a room.

    The switch is stored in the database, so it survives a deploy, and
    the view is registered again on startup so the button keeps working
    after the bot restarts.
    """

    def __init__(self, enabled: bool | None = True, timeout: float | None = None):
        super().__init__(timeout=timeout)
        self.enabled = enabled

    @discord.ui.button(label="Proactive", style=discord.ButtonStyle.secondary,
                       custom_id="proactive-toggle")
    async def toggle(self, interaction: discord.Interaction,
                     button: discord.ui.Button):
        channel_id = str(interaction.channel_id)
        try:
            current = await db_is_proactive_enabled(channel_id)
            new = not current
            await db_set_proactive_mode(channel_id, new)
        except Exception as exc:
            print(f"could not switch proactive talking in {channel_id}: {exc}")
            await interaction.response.send_message(
                "that did not work - the setting could not be saved.",
                ephemeral=True)
            return

        self.enabled = new
        button.label = ("Proactive: ON - turn off" if new
                        else "Proactive: OFF - turn on")
        button.style = (discord.ButtonStyle.danger if new
                        else discord.ButtonStyle.success)
        await interaction.response.edit_message(
            content=_proactive_text(new), view=self)
        print(f"proactive talking in {channel_id}: "
              f"{'on' if new else 'off'} (by button)")


@bot.command(name="model")
async def model_cmd(ctx, choice: str = ""):
    """Choose which model answers in this room.

    The choices come from the live endpoint, not from a list in the source:
    NVIDIA serves thirty-three models and the useful ones change. Any short
    name (`kimi`, `glm`, `ultra`) or a full model id works, as do the old
    slugs (`super`, `bolt`, `step5`).
    """
    import models as registry

    channel_id = str(ctx.channel.id)
    choice = (choice or "").strip()

    if choice in ("", "list", "?", "refresh"):
        if choice == "refresh":
            await asyncio.to_thread(registry.available, True)
        current = await _room_model(channel_id)
        models_now = await asyncio.to_thread(registry.available)
        lines = [f"Which model should answer in this room? "
                 f"`!model <number>` - all {len(models_now)} text and vision "
                 f"models the live API serves."]
        for number, model_id in enumerate(models_now, 1):
            mark = " <- in use" if current == model_id else ""
            lines.append(f"`!model {number}` - "
                         f"{registry.describe(model_id)}{mark}")
        lines.append("`!model auto` - the default chain, strongest first")
        # Split over messages if needed: truncating at 1900 silently hid
        # the tail of the catalogue, so half the models could never be
        # chosen by number.
        await send_long(ctx, "\n".join(lines))
        return

    if choice.lower() in ("auto", "default", "off"):
        await db_clear_room_model(channel_id)
        ROOM_MODELS[channel_id] = (time.time(), "")
        from config import chain_with_model

        names = ", ".join(name for name, _client, _model in chain_with_model(""))
        await ctx.send(f"Back to the default chain for this room: {names}.")
        return

    model_id = await asyncio.to_thread(registry.resolve, choice)
    if not model_id:
        await ctx.send("I do not know that model. "
                       "`!model list` shows the live ones by number.")
        return

    await db_set_room_model(channel_id, model_id)
    ROOM_MODELS[channel_id] = (time.time(), model_id)
    await ctx.send(f"Answers in this room now come from `{model_id}`. "
                   "The rest of the chain stays behind it as fallbacks.")


@bot.command(name="test_piston")
async def test_piston(ctx):
    """Test if the code execution sandbox is working. Usage: !test_piston"""
    result = await run_code_in_sandbox("print('Code sandbox is working!')", "python")
    await send_long(ctx, result, code_block=True)


@bot.command(name="kaggle")
async def kaggle_cmd(ctx):
    """Check whether Kaggle cloud compute is configured. Usage: !kaggle"""
    import kaggle_backend
    from kaggle_backend import force_refresh, kaggle_status

    force_refresh()
    status = kaggle_status()
    quota = await kaggle_backend.quota()

    lines = [f"**Kaggle status**"]
    lines.append(f"- Env var `KAGGLE_API_TOKEN` set: {status['env_KAGGLE_API_TOKEN_set']}")
    lines.append(f"- Credentials source: {status['credentials_source'] or 'none'}")
    lines.append(f"- Legacy key pair present: {status['legacy_key_present']}")
    lines.append(f"- Config file present: {status['config_file_present']}")
    if status["authenticated"]:
        lines.append("- Live authentication: **OK** — the credential is accepted.")
    else:
        lines.append(f"- Live authentication: **failed** — {status['error']}")

    if status.get("kernels_allowed"):
        lines.append("- Running kernels: **OK** — scripts can be pushed and run.")
    elif status.get("authenticated"):
        lines.append("- Running kernels: **refused** — the credential can read "
                     "datasets but is not accepted for running code. It has to "
                     "be re-issued from the Kaggle account settings with the "
                     "permission to run kernels, and `KAGGLE_API_TOKEN` updated.")
    else:
        lines.append("- Running kernels: unknown — the credential itself failed.")

    if quota:
        if quota.get("error"):
            lines.append("- GPU this week: unknown — the quota comes from the "
                         "same service that refuses the kernel runs.")
        else:
            lines.append(f"- GPU this week: {quota.get('gpu_used', '?')} of "
                         f"{quota.get('gpu_total', '?')}")
            lines.append(f"- TPU this week: {quota.get('tpu_used', '?')} of "
                         f"{quota.get('tpu_total', '?')}")
    elif status.get("authenticated"):
        lines.append("- GPU this week: unknown — the quota comes from the same "
                     "service that refuses the kernel runs.")

    # Where the code tool sends its work, and what is waiting to be picked
    # up - the two things that are otherwise invisible until a run fails.
    backend = getattr(config, "CODE_BACKEND", "both")
    daytona = bool(getattr(config, "DAYTONA_API_KEY", ""))
    lines.append(f"- Code tool backend: `{backend}`"
                 + ("" if daytona else " (no Daytona key, so Python runs on Kaggle)"))

    state_root = os.path.join(BASE_DIR, "kaggle")
    kept = []
    if os.path.isdir(state_root):
        for user in sorted(os.listdir(state_root)):
            folder = os.path.join(state_root, user)
            if not os.path.isdir(folder):
                continue
            names = [n for n in os.listdir(folder)
                     if os.path.isfile(os.path.join(folder, n))]
            if names:
                kept.append(f"{user}: {', '.join(names[:6])}")
    if kept:
        lines.append(f"- Files waiting: {'; '.join(kept[:6])}")
    else:
        lines.append("- Files waiting: none")

    await send_long(ctx, "\n".join(lines))


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------
async def _reembed_if_needed(model: str):
    """Re-embed memories if the embedding model has changed."""
    try:
        from memory import reembed_stale_memories

        count = await reembed_stale_memories()
        if count:
            print(f"long-term memory: re-embedded {count} memories for {model}")
    except Exception as exc:
        print(f"long-term memory: re-embed failed ({exc})")


# ---------------------------------------------------------------------------
# The proactive tick
# ---------------------------------------------------------------------------
# The tick is at module level rather than inside on_ready so that it can be
# exercised without a Discord connection - the bug it had (a room that was
# skipped because the in-memory map had not been filled yet) was invisible
# from the outside and obvious from here.


# The last error the tick had, and when. The tick fails silently by nature -
# it is the part of the bot that usually does nothing - so a bot that stopped
# speaking is indistinguishable from a bot with nothing to say.
LAST_TICK_ERROR: dict = {"error": "", "at": ""}


async def _pro_active_tick():
    """Run while the bot is up, looking for moments to speak.

    The tick runs every minute, checks the channels where chat is switched
    on, and decides whether to say something. Most of the time it says
    nothing, and that is the normal outcome.
    """
    from config import PROACTIVE_TICK_SECONDS

    await asyncio.sleep(PROACTIVE_TICK_SECONDS // 2)
    while True:
        try:
            await _tick_once()
            LAST_TICK_ERROR["ok"] = time.strftime("%H:%M:%S")
        except Exception as exc:
            # The tick is the quietest part of the bot, so an exception in
            # it has never once announced itself - a room that stops being
            # spoken to looks exactly like a room with nothing to say in it.
            # So the last error is kept, and it is on the status page.
            import traceback

            LAST_TICK_ERROR["error"] = f"{exc}"[:300]
            LAST_TICK_ERROR["at"] = time.strftime("%H:%M:%S")
            print(f"proactive tick error: {exc}")
            traceback.print_exc()
        try:
            await asyncio.sleep(PROACTIVE_TICK_SECONDS)
        except asyncio.CancelledError:
            break


# How often to recalculate a room's conversation-end silence from its own
# history. Twenty minutes is fast enough to adapt to a room whose rhythm
# changes, and rare enough that the history read is not on the hot path.
END_GAP_LEARN_SECONDS = 1200
_last_end_gap_learn = 0.0


async def _learn_room_end_gap(cid: str, now: float) -> None:
    """Measure and store the silence that ends a conversation here."""
    global _last_end_gap_learn
    if now - _last_end_gap_learn < END_GAP_LEARN_SECONDS:
        return
    _last_end_gap_learn = now
    try:
        from presence import channel_scope
        from proactive import state_for, _changed
        from storage import db_get_history_all
        import cadence

        rows = await db_get_history_all([channel_scope(cid)])
        items = []
        stamps = []
        for row in (rows or []):
            text = (row.get("content") or "").strip()
            stamp = row.get("created_at")
            try:
                from datetime import datetime, timezone

                when = (datetime.fromisoformat(
                    str(stamp).replace("+00", "+00:00"))
                    .replace(tzinfo=timezone.utc).timestamp())
            except Exception:
                continue
            if not text or not when:
                continue
            stamps.append(when)
            if row.get("role") == "user":
                items.append((str(row.get("name") or "someone"), text, when))
        gap, evidence = cadence.learn_end_gap(items)
        rate, rate_ev = cadence.learn_active_rate(items)
        # When2Speak's two error rates, measured on this room's own history
        # so the detector's calibration is a number, not a guess.
        full = [
            (("the bot" if r.get("role") == "assistant"
              else str(r.get("name") or "someone")),
             (r.get("content") or "").strip(), when)
            for r, when in zip(rows, stamps)
            if r.get("role") in ("assistant", "user")
            and (r.get("content") or "").strip()
        ]
        scores = cadence.detector_scores(full)
        state = state_for(cid)
        if state.end_gap != gap:
            state.end_gap = gap
            _changed(state, "end_gap")
        if state.active_rate != rate:
            state.active_rate = rate
            _changed(state, "active_rate")
        state.end_gap_evidence = json.dumps(
            {"end": evidence, "rate": rate_ev, "quality": scores})
        _changed(state, "end_gap_evidence")
        print(f"cadence: {cid} conversation-end gap {gap:.0f}s, "
              f"active chat speed {rate} msg/min, "
              f"FIR {scores['fir']} / MIR {scores['mir']} ({rate_ev})")
    except Exception as exc:
        print(f"cadence: could not learn the end gap in {cid}: "
              f"{str(exc)[:120]}")


async def _tick_once():
    """Look at every channel that has chat on, and decide about each.

    Most of this ends in silence. That is the point of it.
    """
    from proactive import (gate, load_state, save_state)
    from storage import db_list_chat_channels

    now = time.time()

    # No periodic catch-up here any more. It re-fetched 300 messages of
    # Discord history every five minutes per room, forever, to fill holes
    # that only exist after a restart - and the startup catch-up in
    # on_ready already fills those, once. During a Discord IP ban every
    # one of those fetches was another invalid request against the same
    # shared bucket. Live messages are stored as they arrive; a gateway
    # drop is covered by the next startup catch-up.

    try:
        channels = await db_list_chat_channels()
    except Exception as exc:
        print(f"proactive: could not read the chat channels: {exc}")
        channels = []

    # The news the server's other channel has been given. This is
    # what Lain knows about today - it changes what she can say,
    # not what she is here to do.
    news = await _read_news()

    for cid in channels:
        if is_detached(cid):
            continue

        # The bot's own record of this room. It is stored in the
        # database, so a deploy - and the bot is deployed whenever it is
        # changed - does not wipe the memory of having spoken. Without
        # it, every deploy started the flood over: the bot came back
        # with no memory of its last line and said something else.
        # It MUST happen before the cadence learner: load_state clears
        # dirty, so learned end_gap / active_rate marked dirty earlier
        # were thrown away before save_state could write them.
        await load_state(cid)
        await _learn_room_end_gap(cid, now)
        try:
            await _tick_channel(cid, news, now)
        finally:
            # Whatever happened, the state goes back into the database:
            # the gap, the subjects, the burst count, and the counter of
            # unprompted lines nobody answered.
            await save_state(cid)


async def _tick_channel(cid: str, news, now: float) -> None:
    """One room: should the bot say something, and does it?"""
    from proactive import (awaiting_reply, gate, speak_once, state_for)

    # Proactive talking can be switched off for a room - by the button,
    # or by hand in the database. It is on unless somebody has turned
    # it off, and if the setting cannot be read the bot stays quiet:
    # talking when it was told not to is the worse mistake.
    try:
        if not await db_is_proactive_enabled(cid):
            print(f"proactive: skipping {cid} - proactive talking is off there")
            return
    except Exception as exc:
        print(f"proactive: the setting for {cid} could not be read ({exc}) "
              f"- staying quiet")
        return

    channel = bot.get_channel(int(cid))
    if channel is None:
        # The guild's channel cache is empty after a restart - it is
        # filled by the events Discord sends, and a quiet room never
        # sends any. `get_channel` returning None used to mean the tick
        # returned without a word, so after every deploy the bot went
        # mute until somebody spoke - and a room nobody has spoken in
        # since the deploy is exactly the room the bot is here for.
        #
        # The API does not forget, so ask it. The answer is kept, so
        # this is one call for the life of the process rather than one
        # a minute.
        channel = CHANNELS_BY_ID.get(cid)
        if channel is None:
            try:
                channel = await bot.fetch_channel(int(cid))
            except Exception as exc:
                print(f"proactive: could not open {cid}: {exc}")
                return
            if channel is not None:
                CHANNELS_BY_ID[cid] = channel
    if channel is None:
        return

    # Is this a room? The in-memory map is empty after a deploy
    # until somebody messages, so the tick used to skip every
    # channel - and a room where nobody has said anything since
    # the deploy is exactly the room the bot is here for. The
    # database and the channel's own history know whether this has
    # been a room before, so the tick asks them.
    try:
        shared = await _channel_is_shared(cid, channel)
    except Exception as exc:
        print(f"proactive: could not check whether {cid} is a room: {exc}")
        shared = SHARED_CHANNELS.get(str(cid), False)
    if not shared:
        return

    # If the bot spoke first and nobody answered, the next attempt
    # waits longer. The counter only moves when somebody asks, so
    # a room that nobody is in would otherwise get a message every
    # two minutes, all night.
    awaiting_reply(cid, now)

    # When the room was last talked in, from the channel itself.
    #
    # The in-memory state only knows about the messages that arrived
    # while the bot was running, so after a restart - and the bot is
    # restarted every time it is deployed - it thought nobody had
    # spoken in days, and stayed quiet. The channel knows better.
    state = state_for(cid)
    if not state.last_human:
        last_human = await _last_human_at(channel)
        if last_human:
            state.last_human = max(state.last_human, last_human)

    ok, why = gate(cid, now=now, typing=len(typing_authors(cid)))
    if not ok:
        print(f"proactive: skipping {cid} - {why}")
        return

    # Do not talk over a turn that is already happening.
    if _channel_lock(cid).locked():
        print(f"proactive: skipping {cid} - the bot is busy")
        return

    try:
        # A wide window, because in a room that has gone quiet the
        # last dozen messages are the bot talking to itself. The
        # reading of the room keeps the people and a couple of her
        # own lines, so the people have to be in the window to begin
        # with - and they are the voice anchor, and the language.
        lines = await _recent_messages_timed(channel, limit=30)
        # When a group conversation has just ended, its opening problem
        # is what gets solved - once per end point, not every minute.
        initial_problem = ""
        try:
            import cadence
            from proactive import _changed

            gap = state.end_gap or cadence.DEFAULT_END_GAP
            conv = cadence.current(
                lines, now=now, end_gap=gap,
                active_rate=state.active_rate or cadence.DEFAULT_ACTIVE_RATE,
                typing=len(typing_authors(cid)))
            if (conv.ended and conv.initial_problem
                    and state.solved_end < conv.last_human):
                initial_problem = conv.initial_problem
                state.solved_end = conv.last_human
                _changed(state, "solved_end")
                print(f"cadence: {cid} conversation ended at "
                      f"{int(conv.last_human)}; answering the initial "
                      f"problem: {initial_problem[:80]!r}")
        except Exception as exc:
            print(f"cadence: conversation-end check skipped: "
                  f"{str(exc)[:100]}")
        # And the repeat check's own window, at full length. The classifier's
        # thirty messages are cut to three hundred characters each, which is
        # right for deciding whether a laugh is for the bot and wrong for
        # recognising an answer the bot gave yesterday.
        said = await _said_before(channel)
        roster = await _channel_roster(cid, channel)
        own_name = bot_canonical_name(bot.user)
        own_aliases = tuple(n for n in bot_name_variants(bot.user)
                             if n.lower() != own_name.lower())

        # And a ceiling on the whole thing. The tick is every minute and it
        # is the only thing that decides whether this room gets spoken to,
        # so a model call that never comes back must not be able to hold it.
        # The live room showed what that costs: the gate open, no errors on
        # the page, and forty minutes of silence because one call was still
        # waiting.
        try:
            async with _channel_lock(cid):
                line = await asyncio.wait_for(
                    speak_once(
                        channel_id=cid,
                        channel=channel,
                        bot=bot,
                        bot_name=own_name,
                        bot_aliases=own_aliases,
                        roster=roster,
                        lines=lines,
                        said_before=said,
                        people=roster_line(roster),
                        channel_name=getattr(channel, "name", cid),
                        now=now,
                        news=news,
                        model=await _room_model(cid),
                        initial_problem=initial_problem,
                    ),
                    timeout=float(os.getenv("SPEAK_ONCE_TIMEOUT", "300")))
        except asyncio.TimeoutError:
            print(f"proactive: {cid} took too long to decide - moving on")
            LAST_TICK_ERROR["error"] = "the moment took too long to decide"
            LAST_TICK_ERROR["at"] = time.strftime("%H:%M:%S")
            return
        if line:
            LAST_BOT_REPLY[cid] = time.time()
    except Exception as exc:
        # Recorded, not just printed. This handler used to swallow
        # everything it caught, so a room that stopped being spoken to had
        # no error on the page and no decision in the log - which is
        # exactly how the last one stayed invisible: the gate open, the
        # tick running, and a room nobody had said anything to in an hour.
        LAST_TICK_ERROR["error"] = f"{cid}: {exc}"[:300]
        LAST_TICK_ERROR["at"] = time.strftime("%H:%M:%S")
        print(f"proactive: could not speak in {cid}: {exc}")


async def _said_before(channel, limit: int = 60) -> list[tuple[str, str]]:
    """The bot's own recent lines in this channel, at full length.

    The classifier's window is thirty messages and each one is cut to
    three hundred characters, because thirty long answers is a lot of
    context for a decision about a laugh. The repeat check needs
    neither of those shortenings, and it found out the hard way.

    Measured on the live room: the bot said the Milwaukee-protocol
    answer a day, and eight of its own lines, before it re-opened the
    rabies story as if it had never said it. That answer was 1141
    characters long, and the words it shares with the repeat - "virus",
    "first" - sit past character three hundred. So the check compared
    the new line with the first quarter of the old one, found nothing
    in common, and called it a new subject.

    These are read from the room's own record rather than from Discord
    again, so they are full length, they are local, and they cost no
    extra API call.
    """
    channel_id = str(channel.id)
    try:
        from storage import db_get_history_all

        rows = await db_get_history_all([f"channel:{channel_id}"])
    except Exception as exc:
        print(f"could not read the room's record for the repeat check: {exc}")
        return []

    out: list[tuple[str, str]] = []
    for row in reversed(rows or []):
        if row.get("role") != "assistant":
            continue
        if row.get("tool_calls"):
            continue
        text = (row.get("content") or "").strip()
        if not text:
            continue
        out.append(("the bot", text))
        if len(out) >= limit:
            break
    out.reverse()
    return out


def _tick_state() -> str:
    """Is the proactive tick running, and if not, why not."""
    task = TICK_TASK
    if task is None:
        return "never started"
    if not task.done():
        return "running"
    if task.cancelled():
        return "cancelled"
    error = task.exception()
    return f"finished, and it died: {error!r}" if error else "finished"


# ---------------------------------------------------------------------------
# The schedule tick
# ---------------------------------------------------------------------------
#
# A different job from the proactive tick: that one looks for a moment
# to speak, and this one sends a message somebody asked to be sent at a
# time. It is quiet for almost every minute of the day.

SCHEDULE_TICK_SECONDS = 20


def _schedule_state() -> str:
    """Is the schedule tick running, and if not, why not."""
    task = SCHEDULE_TASK
    if task is None:
        return "never started"
    if not task.done():
        return "running"
    if task.cancelled():
        return "cancelled"
    error = task.exception()
    return f"finished, and it died: {error!r}" if error else "finished"


async def _send_scheduled(schedule: dict) -> str:
    """Send one scheduled message. Returns what happened.

    It goes to the person privately, as it was written. If their direct
    messages are closed, the message goes to the room it was set in
    instead, with their tag on it, and the person who set it is told
    that the private message did not get through - a message that
    silently goes nowhere is worse than one that arrives late.
    """
    from storage import db_set_schedule

    to_id = str(schedule.get("to") or "")
    if not to_id:
        return "failed"

    message = schedule.get("message") or ""
    if not message.strip():
        return "failed"

    # Only the person the message is for may be pinged by it. The id has
    # to be an object with an ".id" - discord.py reads the attribute.
    #
    # The ping list is built from the schedule itself, not from the
    # words of the message. Who a schedule is for is a fact: Damian
    # wrote "to jade", and Discord knows who jade is. Reading the tag
    # back out of the text to decide whether to ping her is guessing at
    # something that is already known - and it guessed wrong often
    # enough that the tag was stripped out of the message entirely and
    # Jade got a line with nothing on it saying it was hers.
    allowed = discord.AllowedMentions(
        users=[discord.Object(id=int(to_id))] if to_id.isdigit() else [],
        roles=False, everyone=False, replied_user=False)

    where = schedule.get("where") or "dm"

    # The tag, and whether it is already there. It goes on the front of
    # the message unless the message starts with it already - putting it
    # on twice is "<@id> <@id> hello".
    tag = f"<@{to_id}>" if to_id.isdigit() else ""
    already_tagged = message.lstrip().startswith(tag) if tag else False

    if where == "dm":
        try:
            user = bot.get_user(int(to_id))
            if user is None:
                user = await bot.fetch_user(int(to_id))
            # In a private message the tag is not a ping - they are the
            # only person in the conversation - but it still says the
            # message is theirs, and it is what the person sees at the
            # top of a scheduled reminder.
            body = message if already_tagged else f"{tag} {message}"
            await user.send(body, allowed_mentions=allowed)
            await _remember_bot_message(to_id, message)
            return "sent privately"
        except discord.Forbidden:
            print(f"schedule: could not send privately to {to_id} - DMs are closed")
        except discord.HTTPException as exc:
            print(f"schedule: could not send privately to {to_id}: {exc}")
        except Exception as exc:
            print(f"schedule: could not send privately to {to_id}: {exc}")

        # The private message did not get through. Post it where it was
        # set, with the tag, so it is not lost.
        set_in = str(schedule.get("set_in") or "")
        channel = bot.get_channel(int(set_in)) if set_in.isdigit() else None
        if channel is None:
            return "failed"
        body = message if already_tagged else f"{tag} {message}"
        await channel.send(body, allowed_mentions=allowed)
        await _remember_bot_message(channel_scope(str(channel.id)), message)
        return "posted in the room instead"

    # Posted in a room, with the tag so it is a message to them.
    channel_id = str(schedule.get("channel") or "")
    channel = bot.get_channel(int(channel_id)) if channel_id.isdigit() else None
    if channel is None:
        return "failed"
    body = message if already_tagged else f"{tag} {message}"
    await channel.send(body, allowed_mentions=allowed)
    await _remember_bot_message(channel_scope(str(channel.id)), message)
    return "posted"


async def _schedules_once() -> int:
    """Send every schedule that is due. Returns how many went out."""
    from storage import db_list_schedules, db_set_schedule

    try:
        rows = await db_list_schedules()
    except Exception as exc:
        print(f"schedule: could not read the schedules: {exc}")
        return 0

    if not rows:
        return 0

    now = schedule_module.now_vietnam()
    sent = 0

    for row in rows:
        schedule = _schedule_from_row(row)
        if not schedule_module.is_due(schedule, now):
            continue

        # Once a day, not once a tick. The mark is the moment the message
        # was for - not the moment the attempt was made - so the grace
        # window cannot send it a second time, and it is kept in the
        # database, so a restart in the middle of the minute does not
        # send it again.
        stamp = schedule_module.day_stamp(
            schedule_module.target_time(schedule, now))
        if schedule.get("fired") == stamp:
            continue

        try:
            outcome = await _send_scheduled(schedule)
        except Exception as exc:
            print(f"schedule: {schedule.get('id')} failed: {exc}")
            outcome = "failed"

        if outcome != "failed":
            sent += 1
        print(f"schedule: {schedule.get('id')} at "
              f"{schedule_module.format_time(schedule)} -> {outcome}")

        # A one-time schedule is finished. It is not marked, it is
        # deleted: the whole point of "once" is that it does not come
        # back tomorrow, and a row that stays behind with a fired mark
        # on it is a row somebody has to remember to clear.
        if schedule.get("once") and outcome != "failed":
            try:
                from storage import db_delete_schedule

                await db_delete_schedule(schedule["id"])
                print(f"schedule: {schedule.get('id')} was a one-time "
                      f"schedule and is now gone")
            except Exception as exc:
                print(f"schedule: could not remove {schedule.get('id')}: {exc}")
            continue

        # The mark is written even when the message failed, so a broken
        # schedule does not turn into a message every twenty seconds.
        # It is written with the time of the schedule, not the time of
        # the attempt, so the day is the day it was for.
        await db_set_schedule(schedule["id"], {"fired": stamp})

    return sent


async def _schedule_tick():
    """Look for a schedule that is due, every twenty seconds."""
    while True:
        try:
            await _schedules_once()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            print(f"schedule tick error: {exc}")
        try:
            await asyncio.sleep(SCHEDULE_TICK_SECONDS)
        except asyncio.CancelledError:
            break


def _start_schedule_tick():
    """Start the schedule tick, once."""
    global SCHEDULE_TASK

    if SCHEDULE_TASK is not None and not SCHEDULE_TASK.done():
        return

    try:
        SCHEDULE_TASK = asyncio.create_task(_schedule_tick())
    except Exception as exc:
        print(f"could not start the schedule tick: {exc}")
        return
    print("schedule tick: started")


def _start_tick():
    """Start the proactive tick, once.

    This is its own function, and it reads its settings from config
    rather than from anywhere else, because it used to be a line inside
    on_ready that imported the settings from the wrong module - and the
    ImportError killed on_ready at the end, so the bot logged in, answered
    messages, and never once looked for a moment to speak. The tick is
    the quietest part of the bot, so nothing said anything was wrong.
    """
    global TICK_TASK

    try:
        from config import (PROACTIVE_ENABLED, PROACTIVE_MAX_IDLE_MINUTES,
                            PROACTIVE_MIN_GAP_MINUTES,
                            PROACTIVE_MIN_IDLE_SECONDS,
                            PROACTIVE_QUIET_HOURS, PROACTIVE_TICK_SECONDS)
    except Exception as exc:
        print(f"proactive: could not read the settings: {exc}")
        return

    print(f"proactive: tick every {PROACTIVE_TICK_SECONDS}s, "
          f"idle {PROACTIVE_MIN_IDLE_SECONDS}s, "
          f"gap {PROACTIVE_MIN_GAP_MINUTES}m, "
          f"quiet hours {PROACTIVE_QUIET_HOURS or 'none'}, "
          f"max idle {PROACTIVE_MAX_IDLE_MINUTES} minutes"
          if PROACTIVE_MAX_IDLE_MINUTES else
          f"proactive: tick every {PROACTIVE_TICK_SECONDS}s, "
          f"idle {PROACTIVE_MIN_IDLE_SECONDS}s, "
          f"gap {PROACTIVE_MIN_GAP_MINUTES}m, "
          f"quiet hours {PROACTIVE_QUIET_HOURS or 'none'}, "
          f"max idle none")

    if not PROACTIVE_ENABLED:
        print("proactive ticking: disabled")
        return

    if TICK_TASK is not None and not TICK_TASK.done():
        return

    TICK_TASK = asyncio.create_task(_pro_active_tick())


def _remember_known_people():
    """Keep the two people the room is built around in the registry.

    The roster is read from the channel's own messages, so the bot
    knows everybody it has heard speak. But a tag for somebody it has
    not heard from lately would then be a tag it cannot resolve - and
    a tag it cannot resolve is a tag it does not send, because it
    would be a ping it did not mean. So the two people in the
    configuration are put in the registry when the bot starts, and the
    real names replace them the moment the room is read.
    """
    for user_id, name in ((getattr(config, "JADE_DISCORD_ID", ""), "jade"),
                           (getattr(config, "DAMIAN_DISCORD_ID", ""), "damian")):
        if not user_id:
            continue
        if people_registry.SEEN.get(str(user_id)):
            continue
        people_registry.remember({"id": str(user_id), "name": name,
                                   "plain": name})


CHANGELOG_CHANNEL = "1579723411557449778"


def _report(text: str) -> None:
    """Say something in the changelog, from the bot's own token.

    Downtime used to be invisible: the status page said connected, the
    process was alive, and nothing in the room could see that the gateway
    had been dead for an hour. This is the only channel that shows.
    """
    try:
        import urllib.request

        from config import NVIDIA_API_URL  # noqa: F401  (loaded in prod)
        token = os.environ.get("DISCORD_TOKEN")
        if not token:
            return
        payload = json.dumps({"content": text,
                              "allowed_mentions": {"parse": []}}).encode()
        request = urllib.request.Request(
            f"https://discord.com/api/v10/channels/"
            f"{CHANGELOG_CHANNEL}/messages",
            data=payload, method="POST",
            headers={"Authorization": f"Bot {token}",
                     "Content-Type": "application/json",
                     "User-Agent": "downtime-report/1.0"})
        with urllib.request.urlopen(request, timeout=20) as resp:
            if resp.status not in (200, 201):
                print(f"could not report to changelog: {resp.status}")
    except Exception as exc:
        # A failure to report a failure must never raise into the thing
        # that just failed.
        print(f"could not report to changelog ({str(exc)[:80]})")


async def _report_async(text: str) -> None:
    """_report without blocking the event loop."""
    await asyncio.to_thread(_report, text)


@bot.event
async def on_disconnect():
    """Note that the gateway dropped.

    This is the event that explains the incident the room saw: `on_ready`
    had fired, the process was alive, the status page said connected - and
    no message after 04:13:46 was ever stored. The gateway had silently
    dropped and discord.py's own auto-reconnect was stuck.

    So the connection state is recorded here, a watchdog thread reads it,
    and a dead connection forces a fresh login rather than trusting the
    library to recover on its own.
    """
    print("discord: gateway dropped - the watchdog will reconnect")
    GATEWAY["at"] = time.time()
    GATEWAY["ok"] = False
    asyncio.create_task(_report_async(
        f"⚠️ the gateway dropped at "
        f"{time.strftime('%H:%M:%S')} - the bot is not receiving "
        f"messages until it reconnects"))


@bot.event
async def on_resumed():
    """The gateway came back."""
    print("discord: gateway resumed")
    GATEWAY["ok"] = True
    GATEWAY["at"] = time.time()
    asyncio.create_task(_report_async(
        f"✅ gateway back at {time.strftime('%H:%M:%S')}"))


def _watch_gateway():
    """Report a long outage; never restart the process.

    Recovery is `_run_bot`'s job: it bounds the login and the wait for
    ready, backs off, and (only when `connect()` actually ends) exits for
    a fresh client. This thread used to call `os._exit(1)` the moment the
    bot looked not-ready, which killed it *during* legitimate reconnects
    and during the login backoff the supervisor was correctly waiting out
    - a restart loop that hammered Discord's login endpoint and kept the
    global rate limit alive. It also referenced `login_timeout`, a local
    of `_run_bot`, so that branch raised NameError every poll and was
    swallowed by its own `except` - dead code in both directions.

    So: watch, measure how long the outage has lasted, and say so in the
    changelog at most once every half hour. The supervisor does the work.
    """
    every = float(os.getenv("GATEWAY_WATCH_SECONDS", "60"))
    down_since = [None]
    last_report = [0.0]
    while True:
        try:
            missing = getattr(bot, "is_closed", lambda: True)() or \
                not getattr(bot, "is_ready", lambda: False)()
            GATEWAY["ok"] = not missing
            if not missing:
                if down_since[0] is not None:
                    print("watchdog: discord is back")
                    down_since[0] = None
            else:
                if down_since[0] is None:
                    down_since[0] = time.time()
                down_for = time.time() - down_since[0]
                if down_for > 900 and time.time() - last_report[0] > 1800:
                    last_report[0] = time.time()
                    _report(
                        f"🔴 discord not connected for "
                        f"{int(down_for // 60)} minutes - the supervisor "
                        f"is retrying the login/connect; the bot cannot "
                        f"answer until it is back")
        except Exception:
            pass
        time.sleep(every)


GATEWAY: dict = {"ok": False, "at": 0.0}
_SHUTDOWN = False
# One claim ledger per room: distinct factual errors are tracked
# independently; one error can never produce a stream of corrections.
FACTCHECK: dict = {}
FACTCHECK_BUSY: set = set()


@bot.event
async def on_typing(channel, user, when):
    """Record that somebody's hands are on the keyboard.

    This is the signal the detector has wanted: Discord sends it a few
    seconds apart while somebody types, so the detector can tell whether a
    message is a finished thought or the first half of one. The bot never
    speaks while its own typing is the only thing on the channel - typing is
    not a request for the bot to talk.
    """
    try:
        if user is None or getattr(user, "bot", False):
            return
        cid = str(getattr(channel, "id", "") or "")
        if not cid:
            return
        TYPING_NOW.setdefault(cid, {})[str(user.id)] = time.monotonic()
        # Stale entries are dropped here too, so the map never grows.
        now = time.monotonic()
        TYPING_NOW[cid] = {a: at for a, at in TYPING_NOW[cid].items()
                           if now - at < TYPING_TTL * 3}
    except Exception:
        pass


@bot.event
async def on_ready():
    global READY

    READY["called"] = True
    READY["at"] = time.time()
    GATEWAY["ok"] = True
    GATEWAY["at"] = time.time()
    print(f"Logged in as {bot.user} (ID: {bot.user.id})")

    # The people in the registry, so a tag can be resolved even before
    # the bot has read a single message.
    try:
        _remember_known_people()
    except Exception as exc:
        print(f"could not remember the known people: {exc}")

    # The tick starts first, before anything else in here. It is the
    # quietest part of the bot, and everything below it is a report - a
    # report that fails must not be able to stop the bot from talking.
    try:
        _start_tick()
    except Exception as exc:
        READY["error"] = f"the tick did not start: {exc}"
        traceback.print_exc()

    # Fill in the holes in the rooms' records.
    #
    # The bot writes down every message it sees, and it does not see
    # every message: while it was asleep, restarting or deploying, the
    # room kept talking and those messages were never written down. The
    # record is filled in from Discord's own history of the channel, so
    # the model is not asked to answer questions about a room that is
    # missing what was said in it.
    #
    # This is in the background: the room must not wait for it before
    # the bot can talk.
    try:
        asyncio.create_task(_catch_up_rooms(limit=500))
    except Exception as exc:
        print(f"catch-up: could not be started: {exc}")

    # The schedule tick is a separate job from the proactive one: that
    # one looks for a moment to speak, and this one sends a message
    # somebody asked to be sent at a time. It is quiet for almost every
    # minute of the day, and it is started here for the same reason the
    # proactive tick is - a failure to start it must not stop the rest
    # of the bot from working.
    try:
        _start_schedule_tick()
    except Exception as exc:
        READY["schedule_error"] = f"the schedule tick did not start: {exc}"
        traceback.print_exc()

    # The proactive button keeps working after a restart: the view is
    # registered again here, so a button somebody clicked before the
    # deploy still does the right thing after it.
    try:
        bot.add_view(ProactiveToggle())
    except Exception as exc:
        print(f"could not register the proactive button: {exc}")

    # Say whether the proper math renderer is in use. If Node is missing the
    # bot tries to install it at runtime; if that fails too, it falls back to
    # matplotlib's mathtext, which cannot typeset \begin{aligned} and
    # friends - and it does so silently, which makes it look like the
    # renderer is broken rather than absent.
    try:
        from latex_render import renderer_available

        if renderer_available():
            print("math renderer: KaTeX + MathJax")
        else:
            print("math renderer: matplotlib fallback (no node, and the "
                  "auto-install did not succeed - multi-line environments "
                  "will not typeset)")
    except Exception as exc:
        print(f"math renderer: unavailable ({exc})")

    # Say whether long-term memory is on. The table is created on first
    # use (storage.py), so it is on from the first boot; the message is
    # here so a database that cannot be reached says so rather than
    # failing quietly on every turn.
    try:
        from memory import active_model, is_available

        if await is_available():
            model = await active_model()
            print(f"long-term memory: on ({model})")
            # The embedding model can change (the preferred one sometimes
            # stops answering), and vectors from different models cannot be
            # compared, so the old ones are re-embedded in the background.
            asyncio.create_task(_reembed_if_needed(model))
        else:
            print("long-term memory: OFF - the memories table could not "
                  "be reached (check the database configuration)")
    except Exception as exc:
        print(f"long-term memory: unavailable ({exc})")

    # Say whether Kaggle is on. Report exactly where the credentials came
    # from and whether a live authentication worked, so you can tell at a
    # glance whether the token reached the process.
    try:
        from kaggle_backend import credentials_source, kaggle_status, status_hint

        status = kaggle_status()
        # Warm the status cache here, so the first message after a deploy
        # does not have to wait for a live Kaggle check.
        status_hint(report=status)
        if status["authenticated"]:
            print(f"kaggle: on (credentials from {status['credentials_source']})")
        else:
            src = status["credentials_source"] or "none"
            print(f"kaggle: OFF - credentials from {src}, but authentication failed:")
            print(f"  {status['error']}")
            print("  Set KAGGLE_API_TOKEN in Render's env vars and redeploy, or "
                  "put a ~/.kaggle/kaggle.json in the container.")
    except Exception as exc:
        print(f"kaggle: unavailable ({exc})")


    # ---------------------------------------------------------------------------
    # The proactive tick
    # ---------------------------------------------------------------------------
    # The tick itself lives at module level, so it can be tested without a
    # Discord connection - and so that it is not rebuilt every time
    # on_ready fires.


def _fact_ledger(channel_id: str):
    import factcheck
    from proactive import state_for

    if channel_id not in FACTCHECK:
        st = state_for(channel_id)
        log = factcheck.ReasonLog.load(st.decision_log)
        FACTCHECK[channel_id] = factcheck.Ledger(log)
    return FACTCHECK[channel_id]


async def _factcheck_release(channel_id: str, channel):
    """Wait for an open conversational floor, then send one grounded fix.

    Self-repair is re-checked by the model right before sending, so if a
    human supplied the correct fact while we were verifying, nothing is
    posted.
    """
    import cadence
    import factcheck
    from proactive import (_changed, current_language, in_quiet_hours,
                           is_silenced, note_bot,
                           save_state, state_for)
    from datetime import datetime

    ledger = _fact_ledger(channel_id)
    deadline = time.monotonic() + 75
    while time.monotonic() < deadline and ledger.pending is not None:
        await asyncio.sleep(5)
        if _SHUTDOWN or is_detached(channel_id):
            return
        if is_silenced(channel_id):
            ledger.pending = None
            return
        # Quiet hours started while the claim was pending: the room was
        # meant to be left alone, so drop the correction instead of
        # waiting out the window and posting into a sleeping channel.
        if in_quiet_hours(datetime.now().timetuple()):
            ledger.pending = None
            return
        try:
            lines = await _recent_messages_timed(channel, limit=20)
            human = [x for x in lines if x[0] != "the bot"]
            st = state_for(channel_id)
            now = time.time()
            speed = cadence.chat_speed(human, now=now,
                                       window=cadence.ACTIVE_WINDOW)
            typing = len(typing_authors(channel_id))
            rate = speed.get("rate", 0.0)
            active_rate = st.active_rate or cadence.DEFAULT_ACTIVE_RATE
            claim = ledger.pending
            # Judge self-repair at most once per pending claim - spending a
            # model call on every 5-second poll for up to 15 polls is not
            # something the room should have to pay for.
            repaired = False
            if (claim is not None and not claim.sr_checked
                    and not typing
                    and (now - st.last_human) >= factcheck.OPEN_FLOOR_SECONDS
                    and rate < active_rate):
                claim.sr_checked = True
                try:
                    repaired = await asyncio.wait_for(
                        factcheck.human_self_repaired(
                            claim, human[-factcheck.SELF_REPAIR_TURNS:]),
                        timeout=25)
                except Exception:
                    repaired = False
            claim = ledger.release(
                now=now, last_human=st.last_human, typing=typing,
                chat_rate=rate, active_rate=active_rate,
                self_repaired=repaired)
            if claim is None:
                continue
            text = factcheck.correction_line(
                claim, language=current_language(channel_id))
            if not factcheck.is_acceptable_tone(text):
                claim.state = "unverified"
                ledger.log.bump("unverified")
                return
            async with _channel_lock(channel_id):
                await send_long(channel, text,
                                footer=f"source: {claim.source_title}")
                note_bot(channel_id)
            st.decision_log = ledger.log.serialise()
            _changed(st, "decision_log")
            await save_state(channel_id)
            print(f"factcheck: corrected {claim.text!r} in {channel_id} "
                  f"({ledger.log.counts})")
            return
        except Exception as exc:
            print(f"factcheck: release skipped in {channel_id}: "
                  f"{str(exc)[:120]}")
            return


async def _factcheck_turn(channel_id: str, channel, content: str,
                           author_id: str = ""):
    """One contextual, reason-producing decision on every human turn."""
    import cadence
    import factcheck
    from proactive import _changed, is_silenced, save_state, state_for

    if _SHUTDOWN or is_detached(channel_id) or is_silenced(channel_id):
        return
    if channel_id in FACTCHECK_BUSY:
        return  # one judgement in flight is enough; skip the pile-up
    FACTCHECK_BUSY.add(channel_id)
    try:
        lines = await _recent_messages_timed(channel, limit=16)
        human = [x for x in lines if x[0] != "the bot"]
        if (not human
                or not content.strip().startswith(human[-1][1].strip()[:80])):
            return  # the room has already moved on
        ledger = _fact_ledger(channel_id)
        st = state_for(channel_id)
        now = time.time()
        judgement = await asyncio.wait_for(
            factcheck.judge_turn(human), timeout=30)
        ledger.log.add(judgement, now)
        st.decision_log = ledger.log.serialise()
        _changed(st, "decision_log")
        # Silent verdicts are the common case; keep them in memory and
        # let the answer path do the database writes alone. Only the
        # branches that change behaviour persist their counters.
        if not judgement.actionable:
            return
        speed = cadence.chat_speed(human, now=now,
                                   window=cadence.ACTIVE_WINDOW)
        ok, benefit, threshold = factcheck.worth_acting(
            # The sender of the very message being judged is done typing
            # it - a stale typing event from that same composition must not
            # make us defer the correction we're evaluating.
            judgement,
            typing=len([a for a in typing_authors(channel_id)
                        if str(a) != str(author_id)]),
            chat_rate=speed.get("rate", 0.0),
            active_rate=st.active_rate or cadence.DEFAULT_ACTIVE_RATE,
            last_bot=st.last_bot, now=now)
        if not ok:
            ledger.log.bump("deferred")
            st.decision_log = ledger.log.serialise()
            _changed(st, "decision_log")
            print(f"detector: deferring {judgement.status} "
                  f"(benefit {benefit:.2f} <= cost {threshold:.2f}): "
                  f"{judgement.reason}")
            await save_state(channel_id)
            return
        candidate = ledger.observe(judgement, now=now)
        if candidate is None:
            ledger.log.bump("watching")
            st.decision_log = ledger.log.serialise()
            _changed(st, "decision_log")
            await save_state(channel_id)
            return
        await save_state(channel_id)
        verified = await asyncio.wait_for(
            factcheck.verify(candidate), timeout=40)
        if verified:
            ledger.log.bump("verified")
        else:
            ledger.unverified(candidate)
            st.decision_log = ledger.log.serialise()
            _changed(st, "decision_log")
            await save_state(channel_id)
            print(f"detector: no grounded source for "
                  f"{candidate.text!r} - staying quiet")
            return
        ledger.queue(candidate)
        ledger.log.bump("queued")
        st.decision_log = ledger.log.serialise()
        _changed(st, "decision_log")
        await save_state(channel_id)
        print(f"detector: queued grounded correction for "
              f"{candidate.text!r} - waiting for an open floor "
              f"({factcheck.OPEN_FLOOR_SECONDS:.0f}s, "
              f"urgent {'yes' if candidate.urgency >= 4 else 'no'})")
        asyncio.create_task(_factcheck_release(channel_id, channel))
    except Exception as exc:
        print(f"detector: turn skipped in {channel_id}: "
              f"{str(exc)[:120]}")
    finally:
        FACTCHECK_BUSY.discard(channel_id)


@bot.event
async def on_message(message):
    if _SHUTDOWN:
        return
    if message.author == bot.user:
        return
    # Ignore other bots to avoid feedback loops.
    if message.author.bot:
        return

    # experiments: single hook (delete this block and the experiments/ folder
    # to remove or migrate the story game completely).
    try:
        from experiments import handle_experiment

        if await handle_experiment(message, bot):
            return
    except Exception as exc:
        print(f"experiments: hook error: {str(exc)[:120]}")

    channel_id = str(message.channel.id)

    # Remember that this person is in this channel. It is done for every
    # message, including the ones the bot stays quiet for, because that is
    # what tells a one-to-one channel apart from a room.
    TRACKER.note(channel_id, message.author.id)

    mentioned = bot.user.mentioned_in(message)
    is_dm = isinstance(message.channel, discord.DMChannel)

    # Somebody is now waiting for the bot. A turn that is already writing
    # an answer has to know: it should stop, and this message should get
    # the answer instead.
    #
    # Only the messages that demand the bot count. The room is full of
    # the two of them talking to each other, and the log had the bot
    # abandoning answer after answer to go and answer messages that were
    # never for it. A mention, a reply to the bot, a private message or a
    # "stop" is somebody wanting the bot; everything else is theirs.
    try:
        from proactive import stop_request

        wants_bot = (mentioned or is_dm or _answers_the_bot(message)
                     or bool(stop_request(message.content)))
    except Exception:
        wants_bot = mentioned or is_dm or _answers_the_bot(message)
    if wants_bot:
        # How loudly the room is asking, because a room that mentions
        # the bot and a room that tells it to stop are not the same
        # emergency. This is Neuro-sama's actions/force priority, and
        # it decides whether a turn in flight is abandoned outright or
        # finishes short:
        #
        #   critical - abandon, and the new message gets the turn
        #   high     - finish the utterance soon: keep what the turn
        #              already knows and answer briefly
        #   low      - nothing: the turn completes and they queue
        #
        # "stop ur gibbering" is critical - that is the room withdrawing.
        # A mention while the bot is mid-answer is high: they want it
        # now, but it already knows something.
        if stop_request(message.content):
            level = "critical"
        elif await _demand_is_insistent(channel_id):
            # Somebody who has asked once already and is asking again
            # while the bot is still writing is not a request, it is an
            # insistence. Abandon.
            level = "critical"
        else:
            level = "high"
        LAST_DEMANDED[channel_id] = (time.monotonic(), level)

    # Somebody said something. The proactive tick needs to know when the
    # room was last alive, and this is the exact moment - the tick's own
    # read of the channel history is the fallback for after a deploy.
    try:
        from proactive import note_human, note_reply

        note_human(channel_id)
        # Somebody answered the bot, so the silence is over and the next
        # unprompted message does not have to wait for the backoff.
        #
        # A message that was for somebody else does not count. The room's
        # log had the bot talking every ten minutes into a conversation
        # between two people, because every message in the room counted
        # as an answer to the bot.
        note_reply(channel_id, answered=(mentioned or is_dm
                                          or _answers_the_bot(message)))
    except Exception:
        pass

    # A prefix command (e.g. "!ask ...") is handled by process_commands.
    # Don't also feed it to the chat handler, or it would run twice.
    is_command = False
    if isinstance(bot.command_prefix, str):
        is_command = message.content.startswith(bot.command_prefix)
    elif isinstance(bot.command_prefix, (list, tuple)):
        is_command = any(message.content.startswith(p) for p in bot.command_prefix)

    await bot.process_commands(message)
    if is_command:
        return

    # What the room asked for.
    #
    # The log had "stop ur gibbering" and the bot kept talking for two
    # more hours, and "just talk in english" answered in English for one
    # message and then went back to Vietnamese. Both are things people
    # said in the room, and neither was in the code.
    stop = False
    language = ""
    try:
        from proactive import (language_request, save_state, set_language,
                               silence, stop_request)

        stop = stop_request(message.content)
        language = language_request(message.content)
        if stop:
            until = silence(channel_id)
            print(f"the room told the bot to be quiet in {channel_id} until "
                  f"{time.strftime('%H:%M', time.localtime(until))}")
        if language:
            set_language(channel_id, language)
            print(f"the room asked for {language} in {channel_id}")
        if stop or language:
            await save_state(channel_id)
    except Exception as exc:
        print(f"could not record what the room asked for in {channel_id}: {exc}")

    if stop:
        # The complaint is the answer. The bot does not reply to it, and
        # the message goes into the room's record so that the model can
        # see what was said.
        await _store_room_message(message, channel_id)
        return

    try:
        chat_on = await db_is_chat_mode_enabled(channel_id)
    except Exception as exc:
        print(f"chat mode lookup failed: {exc}")
        chat_on = False

    # A channel that has other people in it is a room, not a private chat.
    if not is_dm:
        await _channel_is_shared(channel_id, message.channel)

    # A human-to-human factual error can poison everything that follows.
    # If nobody called Lain directly, run the claim monitor in the
    # background; it only speaks when a source clearly contradicts the
    # claim and the room has not already corrected itself.
    # Commands and quiet hours are out: commands are not claims, and the
    # detector must not speak (or spend model calls) while the room is
    # meant to be left alone.
    from proactive import in_quiet_hours

    _factcheck_ok = (
        chat_on and not is_dm and not is_detached(channel_id)
        and not wants_bot and not mentioned
        and not message.content.strip().startswith(("!", "/"))
        and not in_quiet_hours(time.localtime(time.time()))
    )
    if _factcheck_ok:
        asyncio.create_task(
            _factcheck_turn(channel_id, message.channel, message.content,
                            str(getattr(message.author, "id", ""))))
    elif wants_bot:
        # A direct request takes priority over any queued correction.
        if channel_id in FACTCHECK:
            FACTCHECK[channel_id].pending = None

    # Who is in the room, and who is talking. Read from the channel, so the
    # bot always has the names it needs without anybody being listed in the
    # code.
    roster = await _channel_roster(channel_id, message.channel)
    speaker = person_entry(message.author)
    bot_names = bot_name_variants(bot.user)
    # The name the bot answers to, and the other names people use for it.
    # The bot is "lain2" on Discord; the name it gives when it is asked is
    # "Lain" - and a person in this room goes by that name too, so the
    # prompt has to be told about both.
    own_name = bot_canonical_name(bot.user)
    own_aliases = tuple(n for n in bot_names
                         if n.lower() != own_name.lower())

    # The room moves on while the bot is thinking. Every message bumps the
    # version, so the second look at this message is made against the room
    # as it is then, not as it was.
    ROOM_VERSION[channel_id] = ROOM_VERSION.get(channel_id, 0) + 1

    # A message that was waiting to be answered has been overtaken.
    pending = WAITING.pop(channel_id, None)
    if pending is not None:
        pending.cancel()

    async def _decide(final: bool = False):
        spoke = LAST_BOT_REPLY.get(channel_id)
        # Check if the bot spoke first and is waiting for a reply - that
        # changes how the classifier sees messages from humans.
        from proactive import awaiting_reply
        reply_wait = awaiting_reply(channel_id)
        return await decide(
            message,
            is_dm=is_dm,
            shared=TRACKER.is_shared(channel_id) if not is_dm else False,
            bot_user_id=bot.user.id,
            bot_names=bot_names,
            bot_message_ids=BOT_MESSAGE_IDS.get(channel_id),
            chat_on=chat_on,
            roster=roster,
            author_name=speaker.get("name") or "",
            roster_line=roster_line(roster),
            bot_name=display_name(bot.user),
            recent=await _recent_messages(message.channel, exclude_id=message.id),
            reply_to=_reply_target(message),
            typing_user=typing_in(channel_id, author_id=str(message.author.id)),
            typing_room=typing_in(channel_id),
            bot_spoke_seconds=(time.time() - spoke) if spoke else None,
            awaiting_reply_seconds=reply_wait,
            final=final,
            cache_extra=f"{ROOM_VERSION.get(channel_id, 0)}:{'final' if final else 'now'}",
        )

    async def _answer(decision, final: bool = False):
        """Answer the message, with one turn at a time in this channel.

        `final` says the person has stopped typing and this is the whole
        message. It has to be carried through the second look below, or
        the bot would ask the classifier again without the final note and
        be told to wait a second time - and the message would never be
        answered at all.
        """
        content = message.content
        if mentioned:
            content = content.replace(f"<@{bot.user.id}>", "").replace(f"<@!{bot.user.id}>", "").strip()
        if not content:
            content = "Hello!"

        # The turn itself, and the safety net around it.
        #
        # A turn that raises is a turn that dies: the message is taken, the
        # work starts, and then nothing is posted and the person is left
        # waiting. That happened - the conversation shows a message taken
        # and never answered - so the turn is tried again, and if it keeps
        # failing the person is told, in plain words, rather than being
        # left in silence.
        attempts = 0
        while True:
            attempts += 1
            try:
                await _answer_once(content, final=final)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                traceback.print_exc()
                print(f"the turn failed in {channel_id}: {exc}")
                if attempts <= ANSWER_RETRY_ATTEMPTS:
                    print(f"trying the turn again in {ANSWER_RETRY_DELAY}s")
                    await asyncio.sleep(ANSWER_RETRY_DELAY)
                    continue
                # It keeps failing. Say so, in the room's voice, rather
                # than leaving the question hanging.
                try:
                    await message.channel.send(
                        "sorry, that went wrong on my end - ask me again?")
                except Exception:
                    pass
                return

    async def _answer_once(content: str, final: bool = False):
        """One attempt at the turn: the decision, the answer, the send."""
        async with _channel_lock(channel_id):
            # The room may have changed while this turn waited for its turn -
            # somebody else may have spoken, which makes it a shared channel. The
            # decision is taken again now, so the bot does not answer a message
            # that was plainly meant for somebody else.
            decision = await _decide(final=final)
            if decision.wait:
                print(f"waiting in {channel_id}: the message looks unfinished")
                return

            # What Discord says about this message: is it a reply to the
            # bot, a reply to somebody else, a mention of somebody else,
            # or nothing the structure can tell us.
            #
            # This decides the cases Discord can decide. Measured over the
            # real room: the model, told the same fact, still answered
            # half of the messages that were replies to the other person -
            # it read the fact and answered anyway. So the exact fact is
            # used here, in the code, and the model is asked only about
            # the messages the structure cannot place.
            fact = _reply_fact(message)
            if fact in ("somebody else", "somebody else mentioned"):
                await _store_room_message(message, channel_id)
                print(f"staying quiet in {channel_id}: the message is for "
                      f"somebody else ({fact})")
                return

            # A message that replies to one of the bot's own messages, or
            # mentions the bot, is a message for the bot. Discord says so
            # exactly, and the answer is the same every time: it is
            # answered.
            #
            # It used not to be. The cheap scanner and the gate both had
            # the last word after Discord had already settled the
            # question, so a reply that said nothing question-shaped -
            # "ok", "yes", "thanks", a face - could be filed as a remark
            # and dropped, and a reply to the bot went unanswered.
            # Somebody replying to the bot is the clearest there is that
            # they are talking to it; the scanner's opinion does not
            # outrank that.
            for_me = fact in ("you", "you mentioned")

            # Is the model the one deciding whether it speaks?
            #
            # Only for the messages Discord cannot place and the cheap
            # scanner was not sure about, and only for the messages that
            # could be a question or a request at all.
            #
            # The gate is what stops the bot answering every laugh in the
            # room. Measured over the real room: asked about every message
            # the scanner let pass, the deciding model answered ":)))???"
            # and "Lol" - the exact thing the room complained about
            # ("stop ur gibbering"). A message that is not a question and
            # not a request never reaches the model, so the laughs, the
            # "ok"s and the remarks in passing are settled here, in the
            # code, where the answer is the same every time.
            #
            # And when the scanner was sure - it said this is for the bot,
            # or this is somebody telling the bot how they are - the bot
            # answers. The scanner was 15 out of 15 against the room's own
            # labels; the deciding model was 12 out of 15, and it was the
            # one talking itself out of answering messages meant for the
            # bot. So the model is asked, not obeyed.
            #
            # A reply to the bot is not asked either. It is told to answer.
            # Whether the answering model gets a look is decided by what
            # this message IS NOT - not a reaction, not a command, not
            # addressed to another bot - rather than by a list of English
            # question words. This room writes Vietnamese without accents,
            # contractions and no punctuation ("Các công thức trick",
            # "Thêm 10 cái nữa", "Chi v"), and every keyword whitelist
            # muted those messages before any model ever saw them.
            model_decides = False
            if (_model_decides(chat_on) and not decision.reply
                    and not for_me and not content.startswith("!")
                    and not algorithm.is_reaction(content)
                    and not mentioned_others(message, bot.user.id)):
                # In a group conversation, stay out of it until the people
                # are done, unless they called Lain directly (handled above
                # by `decision.reply` / `for_me`). The bot's job is to
                # solve the opening problem once the conversation ends,
                # not to interject mid-argument.
                try:
                    import cadence
                    from proactive import state_for

                    st = state_for(channel_id)
                    active = cadence.current(
                        await _recent_messages_timed(message.channel, limit=30),
                        now=time.time(),
                        end_gap=st.end_gap or cadence.DEFAULT_END_GAP,
                        active_rate=st.active_rate or cadence.DEFAULT_ACTIVE_RATE,
                        typing=len(typing_authors(channel_id)))
                    if active.group_active:
                        print(f"staying quiet in {channel_id}: a group "
                              f"conversation is still going "
                              f"({active.humans} people, "
                              f"{active.speed.get('rate')} msg/min)")
                        await _store_room_message(message, channel_id)
                        return
                except Exception as exc:
                    print(f"cadence: group-conversation check skipped: "
                          f"{str(exc)[:100]}")
                model_decides = True

            if not decision.reply and not model_decides and not for_me:
                # The quick scanner says this message is not for the bot,
                # and the model is not the one deciding. It still goes in
                # the room's record: the model sees the whole room.
                await _store_room_message(message, channel_id)
                print(f"staying quiet in {channel_id}: {decision.reason}")
                return

            shared = TRACKER.is_shared(channel_id) if not is_dm else False
            # Where this turn reads from, and where it writes to. In a
            # room everybody's messages belong to the same thread, and the
            # long-term memory is shared too. A detached room reads the
            # whole picture and writes only itself.
            plan = await _scope_plan(channel_id, message.author.id, is_dm=is_dm)
            shared = plan.shared
            scopes = plan.read
            write_scope = plan.primary
            if plan.shared and not is_dm:
                SHARED_CHANNELS[channel_id] = True
                TRACKER.mark_shared(channel_id)

            # The model this room chose with !model, if anybody chose
            # one.
            room_model = await _room_model(channel_id)
            # What somebody asked for in this room, if anything. The
            # room asked for English and got one English answer, and
            # then Vietnamese again - so the request is read from the
            # room's own record, not from the last message.
            try:
                from proactive import current_language, line_language

                # What somebody asked for wins. The room asked for
                # English, got one English answer and then
                # Vietnamese again, because the language was read
                # off the last few lines of chat rather than off
                # what had actually been asked for.
                room_language = current_language(channel_id)
                if not room_language:
                    # Nobody has asked for anything, so answer in
                    # the language the message is in. Measured on
                    # the real room: the two do not always agree -
                    # "😭😭 im fkin crine" was answered in Vietnamese
                    # and "chỉ có 7.4% dc tra" in English, and a room
                    # that gets the language of the question wrong is
                    # being answered in the wrong language.
                    #
                    # The detector only speaks when it is sure of
                    # both word lists; a Vietnamese line without
                    # accents scores nothing and leaves the decision
                    # exactly where it was.
                    #
                    # And one word is not enough signal to override
                    # the model's own judgement. "ok" and "yes" are
                    # English words, and a Vietnamese room that says
                    # them would get an English answer out of a
                    # detector counting one word. Twenty per cent of
                    # the room's messages are a single word.
                    if len(content.split()) > 1:
                        room_language = line_language(content)
            except Exception:
                room_language = ""

            # The room as it was when this turn started, and how loudly
            # somebody has asked it since. If somebody has demanded
            # the bot while this answer was being written, the turn
            # stops - and *how* it stops is the level, not a
            # yes-or-no: a room that told it to stop loses the answer
            # entirely, and a room that asked a quick question while
            # it was mid-reply gets the short version of what it
            # already knew.
            started_at, _ = (LAST_DEMANDED.get(channel_id)
                             or (0.0, ""))

            def _the_room_moved_on(started_at=started_at):
                seen = LAST_DEMANDED.get(channel_id)
                if seen and seen[0] > started_at:
                    return seen[1]
                return ""

            # The person is told the answer is being written, in the one
            # shape that cannot abort it: see discord_utils.typing_while.
            async with typing_while(message.channel):
                result = await get_nvidia_response_full(
                    message.author.id,
                    content,
                    message.channel,
                    attachments=message.attachments,
                    scopes=scopes,
                    write_scope=write_scope,
                    write_scopes=plan.write,
                    shared=shared,
                    speaker=speaker,
                    roster=roster,
                    shape=decision.shape,
                    bot_name=own_name,
                    bot_aliases=own_aliases,
                    news=await _read_news(),
                    preferred_model=room_model,
                    language=room_language,
                    reply=fact,
                    decides=model_decides,
                    should_stop=_the_room_moved_on,
                )
            # The model read the room and decided this message was not for
            # it. Nothing is posted. The message stays in the room's
            # record - the turn stored it, as every message it sees is
            # stored - it was just not said to the bot.
            if result.get("silent"):
                print(f"staying quiet in {channel_id}: the model read the room "
                      "and this message was not for it")
                return

            # The room moved on while this turn was writing, so the answer is thrown
            # away. Nothing is posted: a wall of text that arrives after
            # the conversation has gone somewhere else is not a reply, it
            # is the thing the room complained about. The message that
            # interrupted gets its own turn, which is already waiting on
            # the lock this one is about to release.
            if result.get("stopped"):
                print(f"stopping in {channel_id}: the room moved on while "
                      f"this turn was writing ({result.get('steps', 0)} steps "
                      f"of work)")
                return

            # The model read the room and decided this message was not for
            # it. Nothing is posted. The message stays in the room's
            # record - the turn stored it, as every message it sees is
            # stored - it was just not said to the bot.
            if result.get("silent"):
                print(f"staying quiet in {channel_id}: the model read the room "
                      "and this message was not for it")
                return

            sent = await send_long(message, result["answer"], footer=result["footer"])
            LAST_BOT_REPLY[channel_id] = time.time()
            try:
                from proactive import note_bot

                note_bot(channel_id)
            except Exception:
                pass
            _remember_bot_messages(channel_id, sent)
            await attach_images(message, result.get("files") or [])

    # A message that replies to one of the bot's own messages, or mentions
    # the bot, is a message for the bot. Discord says so exactly, and the
    # answer is the same every time: it is answered. It has to be known
    # here as well as inside the turn, because the last word on whether
    # to stay silent is spoken in this function too.
    for_me = _reply_fact(message) in ("you", "you mentioned")

    decision = await _decide()
    if decision.wait:
        # The message is not finished. Wait a moment to see whether the
        # rest of it is coming, and answer it then if it is.
        async def _answer_when_finished():
            try:
                await asyncio.sleep(WAIT_SECONDS)
            except asyncio.CancelledError:
                return
            WAITING.pop(channel_id, None)
            # If the same person said something else after this message,
            # that newer message is the one to answer - it gets its own
            # decision, with its own shape.
            try:
                async for later in message.channel.history(limit=10):
                    if later.id == message.id:
                        break
                    if later.author.id == message.author.id:
                        # The person said something else, so this message
                        # was overtaken and will not be answered. It was
                        # still said, so it still goes in the room's record.
                        await _store_room_message(message, channel_id)
                        return
            except Exception as exc:
                print(f"could not check for a follow-up message: {exc}")
            # Nothing followed it, so it was the whole message after all.
            decision = await _decide(final=True)
            if decision.wait:
                print(f"still waiting in {channel_id}: the message looks unfinished")
                await _store_room_message(message, channel_id)
                return
            if decision.reply or _model_decides(chat_on) or for_me:
                await _answer(decision, final=True)
            else:
                await _store_room_message(message, channel_id)
                print(f"staying quiet in {channel_id}: {decision.reason}")

        WAITING[channel_id] = asyncio.create_task(_answer_when_finished())
        print(f"waiting in {channel_id}: the message looks unfinished")
        return

    if not decision.reply and not _model_decides(chat_on) and not for_me:
        await _store_room_message(message, channel_id)
        print(f"staying quiet in {channel_id}: {decision.reason}")
        return

    await _answer(decision)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
# Guarded, so that the module can be imported by a test without the bot
# trying to log in.

# Discord's global limit is per IP, and it hits at *login*. When it fires the
# process used to die, Render restarted it, the restart logged in again, and
# that login got another 429 - a loop that kept the room without a bot for
# hours. Waiting inside this process breaks the loop: the Flask page stays
# alive and Discord's limit has time to clear. Only 429 and connection
# failures are waited out; a bad token is not retried.
LOGIN_RETRY_SECONDS = float(os.getenv("DISCORD_LOGIN_RETRY", "60"))
LOGIN_RETRY_MAX = float(os.getenv("DISCORD_LOGIN_RETRY_MAX", "1800"))
# Bounds on the two phases of coming online: the REST login and the wait for
# the gateway to say ready. `connect()` itself is NOT bounded - it blocks for
# the lifetime of the connection by design, and wrapping it in a timeout is
# what killed the live bot every 90 seconds (see _run_bot).
LOGIN_TIMEOUT_SECONDS = float(os.getenv("DISCORD_LOGIN_TIMEOUT", "90"))
READY_TIMEOUT_SECONDS = float(os.getenv("DISCORD_READY_TIMEOUT", "300"))


def _login_failure(exc: Exception) -> bool:
    """Should we wait and try again, or is this a permanent refusal?"""
    if isinstance(exc, (discord.errors.HTTPException,
                        discord.errors.ConnectionClosed,
                        discord.errors.GatewayNotFound)):
        status = getattr(exc, "status", None)
        if status is not None and 400 <= status < 500 and status != 429:
            return False
        return True
    if isinstance(exc, (OSError, TimeoutError, asyncio.TimeoutError)):
        return True
    return False


def _login_wait(exc: Exception, elapsed: float) -> float:
    """How long to wait before the next login attempt.

    Discord's word first: a 429 carries a `Retry-After`, and retrying before
    it expires just extends the ban - on a shared IP (Render's egress is
    shared with every other free service on it) our own attempts are a
    minority of the traffic, but they still count against the same bucket.
    This discord.py version does not parse `retry_after` onto the exception,
    so it is read from the attribute if present, else the response headers.

    Without one, exponential backoff on the total time already waited:
    60, 120, 240, 480, 960, then capped. The old formula divided elapsed by
    120 first, which produced two flat 60s waits before anything grew -
    and in the restart loop of the previous bug every process restarted
    the sequence at 60s, indefinitely.

    Returns seconds to sleep, at most an hour even if Discord asks longer.
    """
    retry_at = getattr(exc, "retry_after", None)
    if retry_at is None:
        headers = getattr(getattr(exc, "response", None), "headers", None) or {}
        try:
            retry_at = float(headers.get("Retry-After")
                             or headers.get("retry-after") or 0)
        except (TypeError, ValueError, AttributeError):
            retry_at = None
    try:
        retry_at = float(retry_at) if retry_at else 0.0
    except (TypeError, ValueError):
        retry_at = 0.0
    if retry_at > 0:
        return min(retry_at + 2, 3600.0)
    return min(LOGIN_RETRY_SECONDS * (2 ** min(elapsed // 60, 5)),
               LOGIN_RETRY_MAX)


LAST_LOGIN = {"error": "", "tries": 0, "at": ""}

# Which way the bot reaches Discord. "direct" is how it has always talked
# to Discord; "warp" is the tunnel through Cloudflare's network, which
# gives it an egress IP that is not the banned shared one. The value is
# set once, at startup, by _resolve_discord_route, and reported on
# /health so the route is visible without digging through logs.
DISCORD_ROUTE = "direct"


def _resolve_discord_route() -> None:
    """Decide how the bot reaches Discord, before it logs in.

    Render shares one outbound IP among thousands of tenants, and Discord
    rate-limits that IP by address, so the bot intermittently cannot log
    in at all. When DISCORD_PROXY is set, Discord traffic goes through
    that proxy instead - in production, a local WARP tunnel (see
    start.sh) whose egress is a different, uncontended IP.

    The proxy is only kept if it demonstrably reaches Discord: one cheap,
    unauthenticated call to the public gateway endpoint through the
    proxy. If that fails - tunnel not up yet, or Discord refuses the
    tunnel's address - the bot falls back to the direct route it has
    always used, so this can never make things worse than they were.
    """
    global DISCORD_ROUTE

    proxy = (os.environ.get("DISCORD_PROXY") or "").strip()
    if not proxy:
        DISCORD_ROUTE = "direct"
        print("discord: direct connection (DISCORD_PROXY not set)")
        return

    try:
        import httpx

        with httpx.Client(proxy=proxy, timeout=20.0) as client:
            resp = client.get("https://discord.com/api/v10/gateway")
        print(f"discord: proxy check answered HTTP {resp.status_code}")
        if resp.status_code == 200:
            DISCORD_ROUTE = "warp"
            print(f"discord: routing through {proxy}")
            return
        print(f"discord: proxy returned {resp.status_code} - going direct")
    except Exception as exc:
        print(f"discord: proxy check failed ({exc}) - going direct")

    # Fall back to exactly how the bot was built before any proxy
    # existed: straight to Discord. httpx's proxy here is per-request;
    # discord.py keeps its own reference, so clear it.
    bot.http.proxy = None
    bot.http.proxy_auth = None
    DISCORD_ROUTE = "direct (proxy failed)"


async def _run_bot():
    """One supervisor loop: login (bounded) -> connect (ready bounded).

    Three bugs in the previous version, in the order they were found:

    1. `await asyncio.wait_for(bot.connect(), timeout=90)` - `connect()`
       blocks for the *lifetime* of the gateway by design, so this
       cancelled a perfectly healthy connection after 90 seconds, exited,
       Render restarted, and looped forever. Live signature: `/health`
       flapping connected/not-connected every few minutes with
       `login_tries: 0` (each fresh process got there in one try).
    2. `await bot.close()` between login attempts. A closed discord.py
       client cannot log in again (`RuntimeError: Session is closed`,
       verified): the retry without close works, the one with close never
       does, and the error was classified permanent - so the loop died on
       its second attempt during every outage.
    3. A connect-phase `os._exit(1)` with `time.sleep(3)` in async code,
       restarting into Discord's global rate limit with no spacing.

    They are fixed by construction here:

    * Only *time-to-ready* is bounded: `connect()` runs as a task and
      `wait_until_ready()` gets the timeout. A healthy connection is never
      timed out; discord.py reconnects internally for the rest of its life.
    * Login retries never close the client (verified reusable) and back
      off exponentially, reported once per outage and once on recovery.
    * A client is only abandoned (process exit, for a guaranteed-fresh one)
      when `connect()` actually ends or never became ready - and the exit
      is spaced by the backoff first, so restarts cannot hammer Discord.
    """
    token = os.environ["DISCORD_TOKEN"]
    _resolve_discord_route()

    # A deploy kills the old process with SIGTERM. Without a handler that
    # cut answers off mid-sentence: the #model log shows a deploy at
    # 04:37:30 landing in the middle of "vietnam là đất nước to nhất châu á"
    # and leaving an empty assistant turn at 04:37:58, followed by
    # "why u stop?". Wait for in-flight turns to finish before exiting,
    # within the platform's termination grace, and stop taking new ones.
    global _SHUTDOWN
    _SHUTDOWN = False
    loop = asyncio.get_running_loop()
    stopping = asyncio.Event()

    def _on_sigterm():
        global _SHUTDOWN
        _SHUTDOWN = True
        stopping.set()

    try:
        loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
    except (NotImplementedError, RuntimeError):
        signal.signal(signal.SIGTERM, lambda _sig, _frame: _on_sigterm())

    async def _drain_before_exit():
        await stopping.wait()
        print("shutdown: waiting for in-flight replies", flush=True)
        from proactive import STATE
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            if not any(_channel_lock(cid).locked() for cid in STATE):
                break
            await asyncio.sleep(0.25)
        print("shutdown: draining done", flush=True)
        os._exit(0)

    asyncio.create_task(_drain_before_exit())

    waited = 0.0
    outage_reported = False
    while True:
        # ---- login phase: bounded REST login, in-process backoff
        while True:
            try:
                await asyncio.wait_for(bot.login(token),
                                       timeout=LOGIN_TIMEOUT_SECONDS)
                break
            except (Exception, asyncio.TimeoutError) as exc:
                if not _login_failure(exc):
                    LAST_LOGIN["error"] = str(exc)[:200]
                    LAST_LOGIN["at"] = time.strftime("%H:%M:%S")
                    print(f"discord refused the login permanently: {exc}")
                    await _report_async(
                        f"🔴 discord refused the login permanently "
                        f"({type(exc).__name__}) - the bot is down and "
                        f"will not retry a bad/unauthorized token")
                    raise
                pause = _login_wait(exc, waited)
                waited += pause
                LAST_LOGIN["tries"] += 1
                LAST_LOGIN["error"] = str(exc)[:200]
                LAST_LOGIN["at"] = time.strftime("%H:%M:%S")
                print(f"discord is not taking the login "
                      f"({type(exc).__name__}: {str(exc)[:100]}) - "
                      f"waiting {int(pause)}s and trying again "
                      f"(attempt {LAST_LOGIN['tries']})")
                if not outage_reported:
                    await _report_async(
                        f"⚠️ discord refused the login "
                        f"({type(exc).__name__}) at "
                        f"{LAST_LOGIN['at']} - waiting {int(pause)}s, "
                        f"attempt {LAST_LOGIN['tries']}")
                    outage_reported = True
                await asyncio.sleep(pause)
        LAST_LOGIN["error"] = ""

        # ---- connect phase: bound time-to-ready, never the connection
        connect_task = asyncio.create_task(bot.connect())
        try:
            await asyncio.wait_for(bot.wait_until_ready(),
                                   timeout=READY_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            pause = _login_wait(TimeoutError(), waited)
            waited += pause
            print(f"discord: gateway never became ready "
                  f"({int(READY_TIMEOUT_SECONDS)}s) - waiting "
                  f"{int(pause)}s, then restarting for a fresh client")
            await _report_async(
                f"🔴 the gateway never became ready - waiting "
                f"{int(pause)}s and restarting for a fresh session")
            connect_task.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(connect_task, return_exceptions=True),
                    timeout=30)
            except Exception:
                pass
            await asyncio.sleep(pause)
            os._exit(1)
        except Exception as exc:
            connect_task.cancel()
            print(f"discord: gateway failed to start "
                  f"({type(exc).__name__}: {str(exc)[:120]})")
            await _report_async(
                f"🔴 the gateway failed to start "
                f"({type(exc).__name__}) - restarting for a fresh session")
            await asyncio.sleep(10)
            os._exit(1)

        # Ready. The connection now runs for as long as Discord keeps it.
        if outage_reported:
            await _report_async(
                f"✅ discord connected at {time.strftime('%H:%M:%S')}")
            outage_reported = False
        waited = 0.0
        GATEWAY["ok"] = True
        GATEWAY["at"] = time.time()
        try:
            await connect_task
        except Exception as exc:
            print(f"discord gateway ended "
                  f"({type(exc).__name__}: {str(exc)[:120]})")
            await _report_async(
                f"🔴 discord gateway ended ({type(exc).__name__}) - "
                f"restarting for a clean session")
        else:
            print("discord gateway closed")
            await _report_async(
                "🔴 discord gateway closed - restarting for a clean session")
        await asyncio.sleep(10)
        os._exit(1)


if __name__ == "__main__":
    keep_alive()
    asyncio.run(_run_bot())
