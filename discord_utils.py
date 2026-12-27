"""Discord message helpers: splitting long replies and sending them."""

import asyncio
import os
import time
import shutil
import tempfile
from contextlib import asynccontextmanager, suppress

from people import address_mentions, neutralise_mass_mentions

# Discord rejects messages over 2000 characters, so long replies are split
# into several messages instead of being cut off mid-sentence.
DISCORD_MAX_LEN = 2000

# How many rendered equation images to attach per reply. Math-heavy answers
# were silently degrading every equation past the 5th into plain text, which
# is where the mangled "tE = -4/3" in #model came from.
MAX_EQUATION_IMAGES = 12


def fit_discord(text: str, limit: int = DISCORD_MAX_LEN) -> str:
    """Shorten text so it fits in a single Discord message.

    Discord rejects anything over 2000 characters with "Invalid Form Body",
    so anything that must be one message goes through here.
    """
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:max(0, limit - 1)].rstrip() + "…"


def split_message(text: str, max_len: int = DISCORD_MAX_LEN) -> list[str]:
    """Split text into Discord-sized chunks, preferring natural break points.

    Tries to break on a paragraph, then a line, then a word boundary, so we
    don't cut words in half. Very long unbroken tokens (e.g. a base64 blob)
    are hard-split as a last resort.
    """
    if len(text) <= max_len:
        return [text]

    chunks = []
    remaining = text

    while len(remaining) > max_len:
        window = remaining[:max_len]

        # Prefer a paragraph break, then a newline, then a space.
        cut = window.rfind("\n\n")
        if cut < max_len // 2:
            cut = window.rfind("\n")
        if cut < max_len // 2:
            cut = window.rfind(" ")
        if cut < max_len // 2:
            cut = max_len  # no usable break: hard split

        # Don't leave a tiny fragment behind.
        if cut < 1:
            cut = max_len

        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip("\n")

    if remaining:
        chunks.append(remaining)

    return chunks


async def send_long(target, content: str, code_block: bool = False, footer: str = None,
                   render_math: bool = True, allowed_mentions=None):
    """Send content to a channel/context, splitting it across messages if needed.

    `target` may be a CommandContext (uses .send) or a Message (first chunk is
    a reply, continuations are plain channel messages).

    Unless `code_block` is set, LaTeX math is rendered: display equations
    become images attached next to the text they belong to, and inline maths
    becomes Unicode.

    `allowed_mentions` overrides who may be pinged. Without it, the tags in
    the message decide: a tag that addresses somebody pings them, and
    nothing else pings anybody - the server-wide mentions are taken out of
    the message before it is sent.

    Returns the list of messages that were sent, so the caller can remember
    that they were the bot's own (a reply to one of them is for the bot).
    """
    import discord

    sent = []
    render_dir = None

    # Nothing to say. Discord rejects an empty message, and sending one
    # would be worse than saying nothing at all - the guard can empty a
    # reply when the whole of it was scaffolding.
    if not (content or "").strip():
        return sent

    # The tags. A tag at the front of the message is an address and pings;
    # one further down is somebody being talked about, and is written out
    # as a name. The server-wide pings never survive.
    content, pings = address_mentions(content)
    content = neutralise_mass_mentions(content)
    if allowed_mentions is None:
        # The ids have to be objects with an ".id" - discord.py reads the
        # attribute, not the value, so a list of plain strings raises
        # when the message is sent.
        allowed_mentions = discord.AllowedMentions(
            users=[discord.Object(id=int(user_id))
                   for user_id in pings if str(user_id).isdigit()],
            roles=False, everyone=False, replied_user=True)

    parts = [("text", content)]
    if render_math and not code_block:
        from mathrender import process_math

        render_dir = tempfile.mkdtemp(prefix="eq_")
        try:
            parts = process_math(content, render_dir, MAX_EQUATION_IMAGES)
        except Exception:
            # Never let rendering break delivery.
            parts = [("text", content)]

    try:
        footer_text = f"\n-# {footer}" if footer else ""
        footer_room = len(footer_text) + 4

        # Join neighbouring text sections back together.
        #
        # process_math cuts the message apart wherever an equation was. When
        # an equation cannot be drawn it becomes text too, so without this the
        # answer arrives as a dozen unrelated fragments instead of one
        # message - and, worse, a blank fragment in between, which Discord
        # rejects outright.
        merged = []
        for kind, value in parts:
            if kind == "text" and merged and merged[-1][0] == "text":
                merged[-1] = ("text", merged[-1][1] + value)
            else:
                merged.append((kind, value))

        # Split each text section into Discord-sized chunks, keeping images in
        # place between the sections they came from.
        outgoing = []
        for kind, value in merged:
            if kind == "image":
                outgoing.append(("image", value))
                continue
            if code_block:
                chunks = split_message(value, DISCORD_MAX_LEN - 10 - footer_room)
                for chunk in chunks:
                    outgoing.append(("text", f"```\n{chunk}\n```"))
            else:
                chunks = split_message(value, DISCORD_MAX_LEN - footer_room)
                for chunk in chunks:
                    outgoing.append(("text", chunk))

        # The footer goes on the last text message.
        text_positions = [i for i, (k, _) in enumerate(outgoing) if k == "text"]
        if footer_text and text_positions:
            i = text_positions[-1]
            outgoing[i] = ("text", outgoing[i][1] + footer_text)

        first = True
        for kind, value in outgoing:
            if kind == "image":
                try:
                    await _send_with_retry(
                        lambda: _send(target, file=discord.File(value)))
                except Exception as exc:
                    if not _is_429(exc):
                        try:
                            await _send(target, f"⚠️ Could not attach {os.path.basename(value)}: {exc}")
                        except Exception:
                            pass
                continue

            # Discord rejects a message with no visible content:
            #   HTTP 400 {"message": "Cannot send an empty message"}
            # A blank chunk used to raise out of this function, which threw
            # away every remaining part of the answer - so a reply stopped
            # halfway, with no footer and no explanation.
            if not (value or "").strip():
                continue

            try:
                if first and hasattr(target, "reply"):
                    sent.append(await _send_with_retry(
                        lambda: target.reply(
                            value, allowed_mentions=allowed_mentions)))
                else:
                    sent.append(await _send_with_retry(
                        lambda: _send(target, value,
                                      allowed_mentions=allowed_mentions)))
            except Exception as exc:
                # One message that Discord will not accept must not cost the
                # user the rest of the answer. During a 429 ban the warning
                # send would be one more invalid request against the same
                # bucket, so it is skipped then.
                print(f"could not send a message part: {exc}")
                if not _is_429(exc):
                    try:
                        sent.append(await _send(
                            target, f"⚠️ A part of this reply failed to send: {exc}",
                            allowed_mentions=allowed_mentions))
                    except Exception:
                        pass
            first = False
    finally:
        if render_dir:
            shutil.rmtree(render_dir, ignore_errors=True)

    return sent


async def _send(target, content=None, **kwargs):
    """Send to a context, channel or message."""
    if hasattr(target, "send"):
        return await target.send(content, **kwargs)
    return await target.channel.send(content, **kwargs)


# The typing indicator while a reply is being written.
#
# It was deleted once, and rightly: `async with channel.typing()` runs a
# loop inside a context manager, and when the turn it wrapped was
# cancelled - as a turn is when the room moves on - the loop's own call
# could raise, and the answer died with it. During Discord's Cloudflare
# ban on 2026-12-16, four replies in thirteen seconds each died on a 429,
# and every typing POST is one more request against that same banned
# endpoint.
#
# So it is back in the shape that cannot do that: one `trigger_typing()`
# per eight seconds from a task of its own, never a context manager
# wrapped around the reply, every call guarded, and the task cancelled
# the moment the reply starts being sent. It does not run at all while
# this process knows Discord is backing it off, it cannot raise into the
# reply, and it is one switch (`OUTBOUND_TYPING`) away from off.
TYPING_INTERVAL = 8.0


def typing_wanted() -> bool:
    """Is a typing indicator safe to make right now?"""
    try:
        from config import OUTBOUND_TYPING
    except Exception:
        OUTBOUND_TYPING = True
    if not OUTBOUND_TYPING:
        return False
    try:
        return rest_cooldown() <= 0
    except Exception:
        return True


async def _typing_beat(channel) -> bool:
    """One guarded typing call. False means the indicator must stop.

    discord.py 2.x has no `trigger_typing()`. `await channel.typing()` is
    the one-shot form: it sends a single POST to /channels/{id}/typing
    (visible for 10 seconds) without starting the loop that `async with
    channel.typing()` would run. Our own loop beats every 8 seconds and
    is cancelled before the reply is sent, so a typing call can never
    abort the answer it belongs to.
    """
    try:
        await channel.typing()
        return True
    except Exception as exc:
        print(f"typing indicator stopped in "
              f"{getattr(channel, 'id', '?')}: {exc}")
        return False


@asynccontextmanager
async def typing_while(channel):
    """Type while the model writes, and stop the instant it has.

    The indicator outliving the reply becomes the reply's problem, so
    the task is cancelled in this `finally` - before a single message is
    sent. Nothing in here can raise into the reply it decorates.
    """
    task = None
    if typing_wanted() and await _typing_beat(channel):

        async def _beat_loop() -> None:
            while True:
                await asyncio.sleep(TYPING_INTERVAL)
                if not typing_wanted():
                    return
                if not await _typing_beat(channel):
                    return

        task = asyncio.create_task(_beat_loop())
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task


# When Discord's REST API last told this process to back off, and until when.
# A global 429 (error code 0, Cloudflare IP ban on Render's shared egress) is
# raised by discord.py instead of being waited out internally, and every
# further request during the window is another invalid request counting
# toward the 10,000-in-10-minutes ban threshold. So sends wait out the
# window here, and other REST work (catch-up) checks `rest_cooldown()`
# and skips while it is running.
_REST_UNTIL = 0.0


def rest_cooldown() -> float:
    """Seconds left in a Discord REST cooldown this process knows about."""
    return max(0.0, _REST_UNTIL - time.monotonic())


def _is_429(exc: Exception) -> bool:
    import discord

    return (isinstance(exc, discord.HTTPException)
            and getattr(exc, "status", None) == 429)


def _retry_after_of(exc: Exception) -> float:
    retry_at = getattr(exc, "retry_after", None)
    if retry_at is None:
        headers = getattr(getattr(exc, "response", None), "headers", None) or {}
        try:
            retry_at = float(headers.get("Retry-After")
                             or headers.get("retry-after") or 0)
        except (TypeError, ValueError, AttributeError):
            retry_at = None
    try:
        return float(retry_at) if retry_at else 0.0
    except (TypeError, ValueError):
        return 0.0


async def _send_with_retry(make_coro, attempts: int = 4):
    """Send, waiting out a 429 window instead of losing the reply.

    `make_coro` is a zero-argument callable returning a fresh coroutine per
    attempt (coroutines cannot be re-awaited, and a `discord.File` cannot be
    sent twice).

    discord.py already waits out ordinary per-route 429s internally; this
    only fires for the raised ones - Cloudflare IP bans (error code 0, the
    live failure of 2026-12-16, where four replies in 13 seconds each died
    on a 429 and nothing was posted). Waits honour Retry-After, capped at
    180s per wait, and publish the cooldown so other REST work can pause.
    """
    global _REST_UNTIL
    last = None
    for attempt in range(attempts):
        wait = rest_cooldown()
        if wait > 0:
            await asyncio.sleep(min(wait, 180.0))
        try:
            return await make_coro()
        except Exception as exc:
            if not _is_429(exc) or attempt == attempts - 1:
                raise
            last = exc
            wait = _retry_after_of(exc)
            if wait <= 0:
                wait = [5.0, 30.0, 90.0][min(attempt, 2)]
            wait = min(wait + 2, 180.0)
            _REST_UNTIL = time.monotonic() + wait
            print(f"discord send rate-limited (429) - retrying in "
                  f"{wait:.0f}s (attempt {attempt + 2}/{attempts})")
            await asyncio.sleep(wait)
    raise last
