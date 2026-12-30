"""The agent loop: prompt building, context assembly, and tool-calling."""

import asyncio
import difflib
import json
import logging
import os
import re
import time

import config
from cache import CACHES
from config import (
    ANSWER_RETRY_ATTEMPTS,
    ANSWER_RETRY_DELAY,
    ANSWER_RETRY_MAX_WAIT,
    FULL_HISTORY,
    HISTORY_ROWS,
    MODEL_DECIDES,
    PERSON_ROWS,
    MAX_AGENT_STEPS,
    NVIDIA_MODEL,
    TOOL_SALT_AFTER,
    extra_body_for,
    provider_chain,
    vision_models,
)
from agents import TOOLS, agent_catalogue
from context import (
    compact_history,
    history_to_messages,
    sanitize_history,
    strip_tool_rows,
    trim_context,
)
from sandbox import run_code_in_sandbox
from prompts import build_system_prompt
from storage import (
    db_add_message,
    db_get_history_all,
    db_get_history_multi,
    db_get_user_facts_multi,
)
from tools import (
    BASE_DIR,
    draw_diagram,
    edit_file,
    hf_dataset_info,
    hf_download,
    hf_model_info,
    hf_read_file,
    hf_search_datasets,
    hf_search_models,
    paper_details,
    read_file,
    read_pdf,
    search_papers,
    verify_claims,
    research_bundle,
    web_domain_rank,
    tavily_extract,
    tavily_search,
    web_fetch,
    web_keyword_suggestions,
    web_links,
    web_search,
    wolfram_alpha,
    write_file,
    written_files,
)
from vision import build_image_content

# Configure logging
logger = logging.getLogger(__name__)

# Status label shown in Discord for each tool.
STATUS_LABELS = {
    "code": "💻 Running code...",
    "wolfram_alpha": "🧮 Computing...",
    "web_search": "🔍 Searching the web...",
    "tavily_search": "🔍 Searching the web...",
    "tavily_extract": "📖 Reading the page...",
    "web_fetch": "📖 Reading the page...",
    "research_bundle": "📚 Gathering the sources...",
    "web_links": "🗺️ Mapping the site...",
    "web_keyword_suggestions": "🔎 Finding the right wording...",
    "web_domain_rank": "📊 Checking source reputation...",
    "search_papers": "📚 Searching academic papers...",
    "paper_details": "📚 Looking up the paper...",
    "read_pdf": "📄 Reading the PDF...",
    "hf_search_models": "🤗 Searching Hugging Face models...",
    "hf_search_datasets": "🤗 Searching Hugging Face datasets...",
    "hf_model_info": "🤗 Reading the model card...",
    "hf_dataset_info": "🤗 Reading the dataset card...",
    "hf_read_file": "🤗 Reading the repository file...",
    "hf_download": "⬇️ Downloading from Hugging Face...",
    "read_file": "📖 Reading file...",
    "write_file": "📝 Writing file...",
    "edit_file": "✏️ Editing file...",
    "verify_claims": "🧮 Recomputing figures...",
    "draw_diagram": "🎨 Drawing a diagram...",
    "start_agent_task": "⏳ Starting a background agent...",
}

# Words that signal the answer depends on the world as it is *now*. If the
# user asks anything matching these, the model is told to search before it
# answers rather than trusting its training data.
_FRESHNESS_MARKERS = (
    "latest", "recent", "recently", "today", "tonight", "now", "right now",
    "currently", "current", "these days", "nowadays", "this week", "this month",
    "this year", "this morning", "this afternoon", "this evening", "so far",
    "yesterday", "tomorrow", "up to date", "up-to-date", "as of",
    "news", "price", "prices", "share price", "stock price", "market cap",
    "market", "earnings", "revenue", "guidance", "forecast", "outlook",
    "who is the ceo", "who is the cto", "who is the founder", "still alive",
    "alive", "dead", "died", "announced", "announced", "released", "launched",
    "acquired", "merger", "ipo", "layoffs", "version", "release",
)

# Explicit year mentions - a question pinned to a year is about that period.
_RECENT_YEARS = ("2024", "2025", "2026", "2027")


def needs_fresh_data(message: str) -> bool:
    """Does this question depend on information that may be out of date?"""
    text = (message or "").lower()
    if any(marker in text for marker in _FRESHNESS_MARKERS):
        return True
    return any(year in text for year in _RECENT_YEARS)


# --- When it is worth waiting ----------------------------------------------
#
# The rule itself lives in failures.py, so the answer path and the
# presence scanner decide the same way. It is imported here under the
# name the rest of the agent uses.
from failures import is_transient  # noqa: E402,F401
import modelcall  # noqa: E402


FRESHNESS_REMINDER = (
    "This question may depend on information that has changed since your training "
    "data. Before you answer:\n"
    "1. Use web_search to get current, authoritative sources. Do not answer from "
    "memory.\n"
    "2. Prefer a primary source (the company's own filings, the official "
    "announcement, the regulator) over a summary of one.\n"
    "3. If sources disagree, report the disagreement rather than picking one "
    "silently.\n"
    "4. Run every derived figure through verify_claims before you state it, and "
    "correct anything that does not add up.\n"
    "5. Say so plainly if you could not verify something."
)


# The model sometimes answers a question that needs a source straight out of
# its training data. The prompt already says it must search, and most of the
# time it does - but not every time, and a reply from memory is exactly the
# reply that is wrong six months later.
#
# So the answer is checked: if the turn was a real job and nothing was
# looked up, the model is asked once more, and this time it is told what
# the choice is. It can still decide that the question was conversation,
# in which case it just answers again.
TOOL_RETRY_NOTE = (
    "That answer came from memory. Look it up before you answer: call "
    "web_search, then answer again with what you find. Reply to the person, "
    "in their language, in the tone of the conversation you are already in - "
    "not to this note - and do not mention the search, the tools, or that you "
    "checked anything."
)


# The salt.
#
# When a turn has used tools several times in a row, two things go wrong
# often enough to be worth interrupting for.
#
# The first is the loop: the same tool with the same arguments, or the
# same question asked a different way, returning the same thing over and
# over while the person waits. It looks like research and it is a stall.
#
# The second is poisoning. Every tool result is written into the
# conversation, so a turn that keeps calling tools keeps filling the
# history with output that the *next* turn reads as though it were
# established fact. A page that was wrong, out of date, or about something
# else entirely becomes a remembered fact, and the model cannot tell the
# difference because by then it is just text in its context.
#
# So the paragraph below goes in front of the model once the turn has used
# tools more than a few times in a row. It is not a rule about tool use -
# it is a check, and it asks the two questions that matter: are you
# repeating yourself, and what are you about to believe?
#
# It is added as a user-role message because that is where the other
# in-loop notes go, and every provider in the chain is known to accept a
# message in that position. It is never written to the conversation
# history - it is a steering instruction, not part of the conversation.
TOOL_SALT = (
    "STOP AND CHECK BEFORE YOU CALL ANOTHER TOOL. This turn has now used "
    "tools {count} times in a row, and that is where turns go wrong.\n\n"
    "Are you repeating yourself? The same tool with the same arguments, or "
    "the same question phrased a different way, brings back the same thing. "
    "A loop that looks like research is really a stall, and the person is "
    "waiting. If the results above already answer what you are asking, use "
    "them.\n\n"
    "What are you about to believe? A tool's output is what a source said, "
    "not what is true. It may be wrong, out of date, or about something else "
    "entirely. If it contradicts what you already knew, check it rather "
    "than letting it overwrite what you knew - and if you cannot check it, "
    "say that in the answer instead of stating it as fact. Do not write a "
    "tool's output down as something you established.\n\n"
    "Do you have enough to answer? They asked you something. They are "
    "waiting for an answer, not for a bibliography. If what you have would "
    "let you answer, answer now. Call another tool only if it will bring "
    "something the earlier ones did not - and do not walk them through each "
    "search you did."
)


def _has_image(messages) -> bool:
    """Does this turn carry a picture?

    The picture is in the user message as a content list with an
    `image_url` part. MiniMax M3.1 Flash cannot look at one, so a turn
    that has one goes to Nemotron instead.
    """
    for message in messages or []:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


# ---------------------------------------------------------------------------
# The answer cache
# ---------------------------------------------------------------------------
#
# In a room, the same question comes up again and again. "What is filtering
# theory?" gets asked once on Monday and again on Wednesday, by a different
# person, expecting the same answer. Each of those is a full agent loop: a
# search, a couple of model calls, an embedding, and ten seconds of waiting.
#
# So the answer is kept for ten minutes and handed back when the same
# person asks the same thing in the same room.
#
# Four things are deliberately NOT cached, because getting them wrong would
# be worse than being slow:
#
# - A personal reply. If somebody says they are upset and says it again
#   two minutes later, they want a fresh answer, not the same words. Only
#   a reply that came out of a tool is kept, because that one was a
#   factual answer rather than a conversation.
# - A question about something that changes. "What is the share price
#   today" is never served from a cache.
# - A reply that produced a file. The file was attached to the first
#   reply; a cached reply would arrive with the text and nothing else.
# - A question that started a background agent. Its result arrives later,
#   on its own, and must not be pretended into a reply that is not there.
#
# The key carries the speaker and the room, so an answer given to one
# person is never handed to another.

def _answer_cache_key(user_message: str, speaker, write_scope: str,
                      user_id) -> str:
    """The key for the answer cache, or "" if this turn cannot be cached."""
    if not (user_message or "").strip():
        return ""
    who = str((speaker or {}).get("id") or user_id or "")
    # The message, tidied so that "what is x ?" and "what is x" are the
    # same question.
    text = " ".join((user_message or "").split()).lower()
    return f"{who}|{write_scope}|{text}"


def _cacheable(result: dict, user_message: str) -> bool:
    """Should this turn be kept for ten minutes?"""
    answer = (result.get("answer") or "").strip()
    if not answer or answer.startswith("LLM "):
        return False
    if result.get("files"):
        # The file was attached to the first reply. A cached reply would
        # come with the words and nothing else.
        return False
    tools = set(result.get("tools_used") or [])
    if "start_agent_task" in tools:
        # The real result is posted later, by the agent.
        return False
    if not tools:
        # No tool means this was a conversation, not an answer. Repeating a
        # conversation verbatim is worse than repeating nothing.
        return False
    if needs_fresh_data(user_message):
        # The answer depends on the world as it is now.
        return False
    return True


def _footer_for(result: dict) -> str:
    """Build the small grey footer line: the model that answered.

    The model is the one that actually answered, not the one that was
    configured first - so the footer tells the truth about which model
    produced the reply.

    Only the model. The tools that were used are not in the footer: they
    are already in the room as the status line, and "web_search" in the
    middle of a conversation is the bot talking about its own insides.
    """
    return result.get("model") or NVIDIA_MODEL


def _check_delegation_tool() -> bool:
    """Warn loudly if the delegation tool and its handler disagree.

    A mismatch here previously killed every turn silently: the tool raised
    ImportError, nothing caught it, and the bot went quiet mid-conversation.
    We only warn rather than exiting, so a bad deploy degrades one feature
    instead of taking the whole bot offline.
    """
    tool_names = {t["function"]["name"] for t in TOOLS}
    if "start_agent_task" not in tool_names:
        print("ERROR: start_agent_task is missing from the tool list - the model "
              "would call a tool that does not exist.")
        return False
    try:
        from jobs import start_agent_task  # noqa: F401
    except ImportError as exc:
        print(f"ERROR: jobs.start_agent_task could not be imported ({exc}). "
              "The model calls start_agent_task, so this must exist.")
        return False
    return True


async def _run_on_kaggle(code: str, user_id=None) -> str:
    """Run a Python script on Kaggle and report what came of it.

    The same per-user state directory as kaggle_run, so a script written
    with the code tool leaves its files where the next run can pick them
    up and where read_file can find them.
    """
    import kaggle_backend

    state_dir = os.path.join(BASE_DIR, "kaggle", str(user_id or "default"))
    result = await kaggle_backend.run_code(
        code, timeout=600, state_dir=state_dir)
    return kaggle_backend.format_output(
        result,
        state_rel=os.path.relpath(state_dir, BASE_DIR),
    )


async def _run_tool(name: str, args: dict, channel=None, user_id=None) -> str:
    """Execute one tool by name with already-parsed arguments."""
    if name == "wolfram_alpha":
        return await wolfram_alpha(args.get("query", ""))
    if name == "code":
        code = args.get("code", "")
        language = args.get("language", "python")
        # CODE_BACKEND decides whether the plain code tool goes to the fast
        # sandbox or to Kaggle's cloud compute.
        backend = getattr(config, "CODE_BACKEND", "both")
        if backend == "kaggle" and language == "python":
            return await _run_on_kaggle(code, user_id)
        if backend == "both" and language == "python":
            # The fast sandbox is only there when Daytona is configured.
            # Without a key it answers every call with "DAYTONA_API_KEY is
            # not configured", which is the same as having no code tool at
            # all - so Kaggle takes the run instead. It is slower, but it
            # works, and it has the network the sandbox does not have.
            if not getattr(config, "DAYTONA_API_KEY", ""):
                return await _run_on_kaggle(code, user_id)
        if language != "python" and not getattr(config, "DAYTONA_API_KEY", ""):
            # Only Kaggle runs Python, so the other languages have nowhere
            # to go. Say that, rather than "code execution is unavailable",
            # which reads like the bot is broken.
            return ("Error: only Python can be run right now - the sandbox "
                    "that runs JavaScript, TypeScript and shell is not "
                    "configured. Run it as Python, or use the kaggle_run "
                    "tool.")
        return await run_code_in_sandbox(code, language)
    if name == "kaggle_run":
        import kaggle_backend

        # The run's files are kept per user and pushed into the next run, so
        # a pipeline can be built over several runs instead of being redone.
        state_dir = os.path.join(BASE_DIR, "kaggle", str(user_id or "default"))

        result = await kaggle_backend.run_code(
            args.get("code", ""),
            timeout=int(args.get("timeout") or 600),
            accelerator=args.get("accelerator") or "",
            datasets=args.get("datasets") or [],
            state_dir=state_dir,
        )
        text = kaggle_backend.format_output(
            result,
            state_rel=os.path.relpath(state_dir, BASE_DIR),
        )
        # A script that wrote files gets them attached to the reply.
        for f in result.get("files") or []:
            # The copy in the state directory, not the temporary one the
            # download landed in: that is the file that is still there
            # when the reply is sent.
            path = f.get("saved_path") or f.get("path")
            if path and os.path.exists(path) and not path.endswith(".log"):
                try:
                    tracker = written_files.get()
                    if tracker is not None:
                        tracker.append(path)
                except Exception:
                    pass
        return text
    if name == "kaggle_datasets":
        import kaggle_backend

        items = await kaggle_backend.list_datasets(args.get("query") or args.get("search") or "",
                                                    int(args.get("limit") or 15))
        if not items:
            return "No datasets found."
        lines = [f"- {d['ref']} ({d['size']} bytes) - {d['title']}" for d in items]
        return "Kaggle datasets:\n" + "\n".join(lines)
    if name == "kaggle_models":
        import kaggle_backend

        items = await kaggle_backend.list_models(args.get("query") or args.get("search") or "",
                                                  int(args.get("limit") or 15))
        if not items:
            return "No models found."
        lines = [f"- {m['ref']} - {m['title']}" for m in items]
        return "Kaggle models:\n" + "\n".join(lines)
    if name == "web_search":
        return await web_search(
            args.get("query", ""),
            args.get("count", 5),
            args.get("freshness", "noLimit"),
        )
    if name == "tavily_search":
        found = await tavily_search(args.get("query", ""),
                                    args.get("count", 5),
                                    args.get("depth", "basic"))
        return format_search_results(found) if found else "No results found."
    if name == "tavily_extract":
        text = await tavily_extract(args.get("url", ""))
        return text or "Error: nothing readable came back from that URL."
    if name == "web_fetch":
        return await web_fetch(args.get("url", ""))
    if name == "web_links":
        return await web_links(
            args.get("url", ""),
            bool(args.get("same_site", True)),
            int(args.get("limit") or 25),
        )
    if name == "web_keyword_suggestions":
        return await web_keyword_suggestions(
            args.get("query", ""), args.get("limit", 25))
    if name == "web_domain_rank":
        return await web_domain_rank(args.get("domains", ""))
    if name == "research_bundle":
        return await research_bundle(
            args.get("query", ""),
            args.get("count", 6),
            args.get("pages", tools.BUNDLE_MAX_PAGES),
        )
    if name == "read_file":
        return await read_file(args.get("file_path", ""))
    if name == "search_papers":
        return await search_papers(
            args.get("query", ""),
            int(args.get("limit") or 5),
            int(args.get("year") or 0),
        )
    if name == "paper_details":
        return await paper_details(args.get("title", ""))
    if name == "read_pdf":
        return await read_pdf(
            args.get("source", ""),
            args.get("pages", "") or "",
            int(args.get("max_chars") or 60000),
        )
    if name == "hf_search_models":
        return await hf_search_models(
            args.get("query", ""),
            int(args.get("limit") or 10),
            args.get("sort") or "downloads",
        )
    if name == "hf_search_datasets":
        return await hf_search_datasets(
            args.get("query", ""),
            int(args.get("limit") or 10),
            args.get("sort") or "downloads",
        )
    if name == "hf_model_info":
        return await hf_model_info(args.get("model_id", ""))
    if name == "hf_dataset_info":
        return await hf_dataset_info(args.get("dataset_id", ""))
    if name == "hf_read_file":
        return await hf_read_file(
            args.get("repo_id", ""),
            args.get("path", "") or "README.md",
            args.get("repo_type", "") or "model",
        )
    if name == "hf_download":
        return await hf_download(
            args.get("repo_id", ""),
            args.get("repo_type", "") or "model",
            args.get("filename", "") or "",
            int(args.get("max_bytes") or 2147483648),
        )
    if name == "write_file":
        return await write_file(args.get("file_path", ""), args.get("content", ""))
    if name == "edit_file":
        return await edit_file(
            args.get("file_path", ""),
            args.get("old_string", ""),
            args.get("new_string", ""),
        )
    if name == "draw_diagram":
        return await draw_diagram(
            args.get("spec") or args.get("diagram") or args,
            args.get("filename", "diagram.png"),
        )
    if name == "verify_claims":
        return await verify_claims(args.get("checks") or [])
    if name == "start_agent_task":
        # Imported lazily: jobs imports this module, so a top-level import
        # would be circular.
        from jobs import start_agent_task

        return await start_agent_task(
            args.get("agent", "research"),
            args.get("topic", ""),
            channel,
            user_id,
        )
    return f"Error: Unknown tool {name}"


def _normalize_tool_args(args: dict) -> str:
    """Normalize tool arguments for deduplication comparison.
    
    Creates a stable representation of arguments that can be compared
    for similarity, ignoring formatting differences.
    """
    if not args:
        return ""
    
    # Sort keys and create a stable string representation
    try:
        # Handle common text normalization
        parts = []
        for key in sorted(args.keys()):
            value = args[key]
            if isinstance(value, str):
                # Normalize whitespace and strip
                value = " ".join(value.split()).strip()[:200]
            elif isinstance(value, (list, dict)):
                # Truncate complex structures
                value_str = str(value)[:200]
            else:
                value_str = str(value)
            parts.append(f"{key}={value_str}")
        return "|".join(parts)
    except Exception:
        return str(args)[:200]


def _near_duplicates(call_counts: dict, name: str) -> bool:
    """Has this tool been called with several different sets of arguments?

    The log showed the model running the same search over and over with
    the wording changed slightly each time. The results are the same, so
    the second and third are worth calling out.
    """
    return sum(1 for k, v in call_counts.items()
               if k[0] == name and v >= 1) >= 2


def _is_failure(result: str) -> bool:
    """Did this tool call fail? Used to break out of retry loops."""
    return (
        result.startswith("Error:")
        or "API error" in result[:120]
        or result.startswith("Wolfram Alpha could not")
    )


# Matches one sentence: a run of text ending in a full stop, a question
# mark or an exclamation mark, or any run without one.
_SENTENCE_RE = re.compile(r"[^.!?\n]*[.!?]+|[^.!?\n]+")


def _collapse_blocks(text: str, spam_at: int = 3) -> str:
    """Collapse a whole block (paragraph) that has been repeated."""
    blocks = text.split("\n\n")
    keys = [" ".join(b.split()) for b in blocks]
    counts = {}
    for key in keys:
        if key:
            counts[key] = counts.get(key, 0) + 1

    kept = []
    shown = {}
    for block, key in zip(blocks, keys):
        if not key or counts.get(key, 0) < spam_at:
            kept.append(block)
            continue
        seen = shown.get(key, 0)
        shown[key] = seen + 1
        if seen == 0:
            kept.append(block)
        elif seen == 1:
            kept.append(f"(the same paragraph was repeated {counts[key]} times; "
                        f"it is shown once)")
    return "\n\n".join(kept)


def _collapse_lines(text: str, spam_at: int = 3) -> str:
    """Collapse a line that has been repeated word for word."""
    lines = text.split("\n")
    keys = [" ".join(l.split()) for l in lines]
    counts = {}
    for key in keys:
        if key:
            counts[key] = counts.get(key, 0) + 1

    kept = []
    shown = {}
    for line, key in zip(lines, keys):
        # Short lines are structure ("---", "-", "|"), not a repeated
        # thought, so they are never touched.
        if len(key) < 40 or counts.get(key, 0) < spam_at:
            kept.append(line)
            continue
        seen = shown.get(key, 0)
        shown[key] = seen + 1
        if seen == 0:
            kept.append(line)
        elif seen == 1:
            kept.append(f"(the same line was repeated {counts[key]} times; "
                        f"it is shown once)")
    return "\n".join(kept)


def _split_sentences(line: str) -> list[tuple[str, str]]:
    """Split a line into sentences, keeping the space before each one."""
    out = []
    for m in _SENTENCE_RE.finditer(line):
        raw = m.group()
        stripped = raw.lstrip()
        out.append((stripped, raw[:len(raw) - len(stripped)]))
    return out


def _collapse_sentences(text: str, spam_at: int = 3) -> str:
    """Collapse a sentence that has been repeated across the answer.

    The model loops by writing the same sentence again and again, in the
    same line or in the next one. Matching the sentences rather than the
    lines catches both, and it is safe: two lines that merely look alike
    (three cluster bullets, say) carry different sentences and are left
    alone.
    """
    lines = text.split("\n")
    parsed = [_split_sentences(line) for line in lines]

    # How often does each sentence appear in the whole answer?
    counts = {}
    for line in parsed:
        for sent, _ in line:
            key = " ".join(sent.split())
            if len(key) >= 40:
                counts[key] = counts.get(key, 0) + 1
    repeated = {key for key, n in counts.items() if n >= spam_at}

    if not repeated:
        return text

    out_lines = []
    seen = set()
    for line in parsed:
        kept = []
        dropped = 0
        for sent, gap in line:
            key = " ".join(sent.split())
            if key not in repeated:
                kept.append(gap + sent)
                continue
            if key in seen:
                # A copy of a sentence already shown - drop it.
                dropped += 1
                continue
            seen.add(key)
            kept.append(gap + sent)
        if dropped:
            kept.append(f" ({dropped} repeated sentence"
                        f"{'s were' if dropped > 1 else ' was'} removed)")
        out_lines.append("".join(kept))
    return "\n".join(out_lines)


def _collapse_repeats(text: str, spam_at: int = 3) -> str:
    """Collapse a passage that has been repeated over and over.

    A model that loops can write the same sentence many times in a row, and
    the user ends up with several screens of the same paragraph. A passage
    that appears a few times is left alone - that can be deliberate - but
    one that is repeated over and over is shown once, with a note.

    The repeat is looked for at three levels, because the junk that reached
    Discord came in all three shapes: a whole paragraph repeated with a
    blank line between the copies, the same paragraph repeated with only a
    single newline between the copies, and the same sentence repeated with
    no separator at all.
    """
    if not text:
        return text
    text = _collapse_blocks(text, spam_at)
    text = _collapse_lines(text, spam_at)
    text = _collapse_sentences(text, spam_at)
    return text


# --- Answer-level loop breaker ---------------------------------------------
#
# Cleaning the stored history helps, but the model can still fall into the
# same groove from the conversation happening right now: it answers "Hi" with
# the same sentence it gave fourteen times before. So the finished answer is
# compared with the recent answers, and if it is a copy the model is asked
# for a different one - once.

_REPEAT_RATIO = 0.75
_REPEAT_MIN_CHARS = 40


def _norm_answer(text: str) -> str:
    return " ".join(re.findall(r"\w+", (text or "").lower()))


# A question that asks the bot to repeat what it said.
#
# The repeat check below is there to catch a model stuck in a groove, not
# to stop the bot from quoting itself on purpose. When somebody asks "what
# did you just say?", quoting what it said is the whole answer - and the
# check would otherwise call that a repeat, ask for a different one, and
# lose the very line the person was asking about.
#
# So a message that asks for a recall is exempt. Getting this wrong in
# the cautious direction only means one extra call and a rephrased answer.
_RECALL_WORDS = re.compile(
    r"(vừa nói|vừa mới nói|lúc nãy|lúc mới|nãy lúc|lát nữa|nói lại|"
    r"nói lại đi|ý mày là gì|ý bạn là gì|mày vừa nói gì|bạn vừa nói gì|"
    r"cái mày vừa nói|cái bạn vừa nói|what did you say|what did you just say|"
    r"what was that|what were you saying|you just said|say that again|"
    r"repeat that|what did you mean|which line was that)",
    re.IGNORECASE,
)


def _asks_for_a_recall(message: str) -> bool:
    """Is this person asking the bot to repeat what it said?"""
    return bool(_RECALL_WORDS.search(message or ""))


# ---------------------------------------------------------------------------
# The model's own decision to say nothing
# ---------------------------------------------------------------------------
#
# The bot is given the whole room now, and it decides for itself whether
# the message in front of it is for it. When it is not, it says so with
# one of these words, and the bot stays quiet.
#
# It is checked before everything else that happens to an answer: the
# repeat check would ask it to try again, and the guard would look for
# a voice in a word that does not have one. A refusal to speak is not
# an answer, and asking for a different one would make it speak.

SILENCE_MARKERS = ("NO_REPLY", "NO REPLY", "[NO_REPLY]", "SILENT")


TEXT_TOOL_CALL = re.compile(
    r"<\s*tool_call|<\s*function\s*=|\{\s*\"tool_calls\"\s*:",
    re.IGNORECASE,
)


def text_tool_call(text: str) -> bool:
    """Did the model write a tool call as prose rather than call the tool?

    Some models - step-5 in this room - accept the `tools` contract and then
    emit `<tool_call><function=web_search>...` as ordinary text. The stream
    has no `tool_calls`, so the loop takes it for the final answer, and the
    room sees nothing: a tool call printed as text is not an answer and the
    guard strips it. The live room of the fourteenth showed it - a direct
    question ("Khế ước xã hội tiếng anh là gì") got no reply at all, while
    the model behind it in the chain answered in one line.

    This detects that shape so the step can be retried on the next model.
    """
    return bool(TEXT_TOOL_CALL.search(text or ""))


def is_silence(text: str) -> bool:
    """Did the model decide that this message was not for it?

    The whole reply has to be the word - or start with it, followed by
    nothing but blank lines. A sentence that happens to contain the
    word is an answer, not a refusal.

    A footer does not count against it. The model has seen the room's
    own replies, and every one of them ends with a small grey line
    saying which model answered - so a model that refuses sometimes
    signs the refusal the same way it signs an answer:

        NO_REPLY
        -# nvidia/nemotron-3.5-super-vl-120b-a12b

    That is still a refusal. Reading it as an answer would post the
    word NO_REPLY in the room, which is the one thing the refusal is
    meant to prevent.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False
    lines = [line for line in stripped.splitlines() if line.strip()]
    if not lines:
        return False
    first = lines[0].strip().strip("*_`~ ").upper()
    if first not in SILENCE_MARKERS:
        return False
    rest = [line for line in lines[1:] if not line.strip().startswith("-#")]
    return not rest


def repeats_history(answer: str, prior: list) -> bool:
    """Does this answer copy one of the recent answers?"""
    a = _norm_answer(answer)
    if len(a) < _REPEAT_MIN_CHARS:
        return False
    for other in reversed(list(prior)[-6:]):
        b = _norm_answer(other)
        if not b:
            continue
        if a == b or difflib.SequenceMatcher(None, a, b).ratio() >= _REPEAT_RATIO:
            return True
    return False


# ---------------------------------------------------------------------------
# The arguments, validated against what the tool said it takes
# ---------------------------------------------------------------------------
#
# Neuro-sama's API has this as its central safety property: the game
# registers an action with a JSON schema, Neuro's reply is data that
# *should* match it, and "you are responsible for validating the JSON
# and returning an unsuccessful action result if it is invalid" - which
# retries the whole action.
#
# The bot had the schemas (the TOOLS table carries every tool's
# parameters) and did not use them. A malformed payload became `{}`, a
# missing field stayed missing, a wrong type stayed wrong - and the tool
# then ran with what it could salvage, which is how a search for nothing
# becomes a confident answer about nothing.
_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
}


def _tool_schema(name: str) -> dict:
    """The parameters one tool takes, from the shipped tool table."""
    for entry in TOOLS or ():
        if not isinstance(entry, dict):
            continue
        function = entry.get("function") or {}
        if str(function.get("name") or "") != str(name):
            continue
        return function.get("parameters") or {}
    return {}


def validate_args(name: str, args) -> tuple[dict, str]:
    """The arguments as the tool's own schema says they must be.

    Returns (args, ""). When they are wrong, the args are passed through
    anyway and the second value names what was wrong - the error goes
    back to the model as the tool's result, which is what makes it
    correct the call on the next step rather than run it broken.
    """
    if not isinstance(args, dict):
        return {}, (f"{name} takes an object of named arguments, and this "
                    f"was {type(args).__name__}.")
    schema = _tool_schema(name)
    if not schema:
        return args, ""
    properties = schema.get("properties") or {}

    wrong = []
    for field in schema.get("required") or ():
        if field not in args:
            wrong.append(f"'{field}' is missing")
    for field, value in args.items():
        spec = properties.get(field)
        if not spec or spec.get("type") is None:
            continue
        expected = _TYPES.get(str(spec["type"]))
        if expected is None:
            continue
        # A number is a valid integer, and a bool is an int in Python
        # and not in JSON - neither is worth failing a call over.
        if spec["type"] == "integer" and isinstance(value, bool):
            wrong.append(f"'{field}' must be a whole number")
            continue
        if spec["type"] == "number" and isinstance(value, bool):
            wrong.append(f"'{field}' must be a number")
            continue
        if expected is int and isinstance(value, float) and value.is_integer():
            continue
        if not isinstance(value, expected):
            wanted = {
                dict: "an object", list: "a list", str: "text",
                int: "a whole number", bool: "true or false",
            }.get(expected, spec["type"])
            wrong.append(f"'{field}' must be {wanted}, and this was "
                         f"{type(value).__name__}")
            continue
        choices = spec.get("enum")
        if choices and value not in choices:
            wrong.append(f"'{field}' must be one of "
                         f"{', '.join(repr(c) for c in choices)}")
    if not wrong:
        return args, ""
    return args, (f"{name} was called wrong: {'; '.join(wrong)}. "
                  f"Call it again with the arguments above.")


async def _fresh_answer(messages: list, max_tokens: int) -> str:
    """Ask for the answer again, with an instruction not to repeat itself."""
    request = list(messages) + [{
        "role": "user",
        "content": (
            "Your previous reply was almost word for word the same as an "
            "earlier reply in this conversation. Do not repeat it. Answer the "
            "message you were given directly and specifically. If the answer "
            "is the same information, say it differently and add whatever is "
            "new. Do not announce what you are about to do - just do it or "
            "answer."
        ),
    }]
    request = trim_context(request)
    for _name, client, model in provider_chain():
        try:
            content = await modelcall.complete(
                client, model, request, provider=_name,
                temperature=0.7, max_tokens=max_tokens)
            if content:
                return content
        except Exception as exc:
            print(f"could not get a fresh answer: {exc}")
            continue
    return ""


async def _voice_answer(messages: list, max_tokens: int, problem: str,
                        expected_term: str = "") -> str:
    """Ask for the same answer again, in the register this room uses.

    The voice is not fixed by rewriting the words - the bot might be
    writing a letter, or quoting somebody, and a mechanical substitution
    would break it. So the model is asked again, with the problem named,
    and it keeps the content and changes the voice.
    """
    term_note = ""
    if expected_term:
        term_note = (
            f" The person you are talking to is '{expected_term}' - that is "
            f"the word for them, and you are 'mình'."
        )
    request = list(messages) + [{
        "role": "user",
        "content": (
            f"Your reply used {problem}, which is the wrong register for "
            "this room. The people here talk as anh/em/a/e and say 'mình' "
            "for themselves; 'Bạn' and 'Tôi' make it sound like customer "
            f"service.{term_note} Say the same thing again, in their voice, "
            "and do not change what you are saying - only how you say it."
        ),
    }]
    request = trim_context(request)
    for _name, client, model in provider_chain():
        try:
            content = await modelcall.complete(
                client, model, request, provider=_name,
                temperature=0.5, max_tokens=max_tokens)
            if content:
                return content
        except Exception as exc:
            print(f"could not get an answer in the right register: {exc}")
            continue
    return ""


async def _summarise_at_limit(messages: list, max_tokens: int) -> str:
    """One last tool-free call, asking the model to report what it found.

    Used when the agent hits its step limit: the tool calls it already made
    hold real work, and throwing that away because the budget ran out is
    exactly the wrong outcome.
    """
    request = list(messages) + [{
        "role": "user",
        "content": (
            "You have run out of steps. Do not call any more tools. Write the "
            "final answer now, using only what you have already gathered: "
            "state what you found, what you did not get to, and point at any "
            "files you wrote. Be concrete and cite the sources you actually "
            "used."
        ),
    }]
    last_error = None
    for _name, client, model in provider_chain():
        try:
            content = await modelcall.complete(
                client, model, request, provider=_name,
                temperature=0.4, max_tokens=max_tokens)
            if content:
                return content
            last_error = "empty summary"
        except Exception as exc:
            last_error = exc
            continue
    print(f"could not summarise at the step limit: {last_error}")
    return ""


async def run_agent_loop(messages, user_id=None, channel=None, max_steps=MAX_AGENT_STEPS,
                         tools=None, persist=True, on_step=None, max_tokens=8192,
                         thinking: bool = True, require_tool: bool = False,
                         speaker_id: str = "", preferred_model: str = "",
                         reply_to_me: bool = False, should_stop=None):
    """Run the agent tool-calling loop until the model produces a final answer.

    `max_tokens` is the allowance for each step. The reasoning and the
    answer come out of the same allowance - the model thinks first and
    then answers, and both are counted - so the number has to leave room
    for both, or a hard question ends in a step that thinks for eight
    thousand tokens and says nothing.

    `thinking` switches the reasoning off for the turn. It is off for a
    passing remark: the answer is a line or two, and the reasoning is a
    large part of why a reply can take a minute to arrive.

    `require_tool` says the turn is a real job that should have looked
    something up. If the model answers without calling a tool, it is
    asked once more - not forced, but told what the choice is.

    `speaker_id` is who the reply is for. It is what lets the register
    check know which kinship term belongs in the answer.

    `preferred_model` is a model id somebody chose with !model. It is
    moved to the front of the chain, with the rest kept behind it as
    fallbacks - so choosing a model changes which one answers, not
    whether there is a backup when it is down.

    `should_stop` is called once per step, and when it returns True the
    turn is abandoned mid-flight: the answer that was being written is
    thrown away, nothing is posted, and the message that arrived gets
    its own turn. It is how the bot does not keep talking over a room
    that has moved on.

    Returns a dict with the answer, which tools were used, and how many
    steps it took - or with `stopped` set, when the room interrupted.
    """
    if tools is None:
        tools = TOOLS

    # A turn that carries a picture needs a model that can see one. MiniMax
    # cannot, so those turns go straight to Nemotron, which can; everything
    # else starts with Nemotron too.
    has_image = _has_image(messages)
    chain = (vision_models() if has_image else provider_chain())

    # A model chosen for this room goes first. A turn with a picture keeps
    # the vision chain: the chosen model may not be able to see one, and
    # the picture is the point of that turn - unless the model chosen is
    # one of the vision models, which then leads that chain.
    if preferred_model:
        from config import chain_with_model, provider_for_model

        if not has_image:
            chain = chain_with_model(preferred_model)
        else:
            entry = provider_for_model(preferred_model)
            vision_ids = [e[2] for e in vision_models()]
            if entry is not None and entry[2] in vision_ids:
                chain = chain_with_model(preferred_model, chain)

    # The request as it was before this turn started, and the answers the
    # model has already given in this conversation. The finished answer is
    # checked against them, so a reply that is a copy can be caught.
    base_messages = list(messages)
    prior_answers = [
        m.get("content") for m in messages
        if m.get("role") == "assistant" and (m.get("content") or "").strip()
    ]

    # The message this turn is about. The retry below puts it back in front
    # of the model: after the nudge the last thing in the conversation is
    # the nudge itself, and the model has been seen to answer an older
    # question instead of the one it was given.
    original_request = ""
    for _message in reversed(base_messages):
        if _message.get("role") == "user":
            _content = _message.get("content")
            if isinstance(_content, str):
                original_request = _content
            break

    final_answer = ""
    tools_used = []
    step_count = 0
    failed_count = 0
    continued = False
    # Which model actually produced the answer. The footer shows this, so
    # it has to be the model that really answered rather than the one that
    # was configured first.
    used_model = ""
    # How many times each exact tool call has been made, and how many times
    # each tool has been called at all.
    call_counts = {}
    tool_counts = {}
    warned_tool_count = set()
    # How many times the model has been asked to go and look something up
    # after answering from memory. It is asked once: a second ask costs
    # another full round of thinking for very little gain.
    nudged = 0
    # How many tool-calling rounds this turn has run in a row, and whether
    # the self-check has already gone in. The count is what triggers the
    # salt; the flag keeps it from being added twice.
    tool_rounds = 0
    salted = False
    # Whether the next step has to call a tool. The model is told to, and
    # the step is not allowed to end without one.
    force_tool = False
    # The models that finished a step without saying anything. A model
    # that has gone quiet is asked last, so the next attempt is made to a
    # different one.
    silent_models: set[str] = set()
    # How many times this turn has been tried again because it produced
    # nothing: no model would answer, the stream died half way, or the
    # model said nothing at all. The person who asked is still waiting,
    # so the turn goes round again after a short wait.
    no_answer_attempts = 0
    # Whether the next pass of the loop is a retry rather than a new step,
    # so it does not eat into the step budget.
    retrying = False

    while True:
        # The room moved on while this turn was writing.
        #
        # Neuro-sama has `speech/started` and `priority: critical`: while
        # somebody is speaking she does not start talking, and if she was
        # mid-response she stops. The bot had the hooks for the same thing
        # - `on_step` is called every step, and the room version is bumped
        # on every message - and nothing connected them, so a turn in
        # flight always wrote its whole answer, even after the room had
        # moved on to something else.
        #
        # The writer is asked once per step, which is often enough to stop
        # before the send and late enough that the work it had already done
        # is worth keeping.
        # The room moved on while this turn was writing.
        #
        # Neuro-sama has `speech/started` and the `priority` on her
        # actions/force: while somebody is speaking she does not start
        # talking, and if she was mid-response she stops - *how soon* is
        # the priority. The bot had the hooks for the same thing -
        # `on_step` is called every step, and every message records how
        # loudly the room asked - and nothing connected them, so a turn
        # in flight always wrote its whole answer, even after the room
        # had moved on to something else.
        #
        # The writer is asked once per step, which is often enough to stop
        # before the send and late enough that the work it had already done
        # is worth keeping.
        #
        # And the level says what is kept:
        #
        #   critical - the answer is thrown away and the new message gets
        #              the turn. "stop ur gibbering" is the room
        #              withdrawing, and a reply to that is the complaint.
        #   high     - finish the utterance soon: the turn stops here and
        #              what it already knows is said briefly, rather than
        #              the full answer it was building.
        #   ""       - nothing: the turn completes and they queue.
        level = should_stop() if should_stop is not None else ""
        if level == "critical":
            logger.info("the turn was abandoned: the room demanded it")
            return {
                "answer": "",
                "tools_used": tools_used,
                "steps": step_count,
                "model": used_model,
                "silent": True,
                "stopped": True,
                "stop_level": "critical",
            }
        if level == "high":
            logger.info("the turn was cut short: the room asked for it now")
            # Not thrown away - cut short. The steps it took already know
            # something, so they are gathered into one line, the same call
            # the step-limit uses, and the answer is that instead of the
            # full thing it was building.
            answer = await _summarise_at_limit(messages, max_tokens)
            return {
                "answer": answer or "",
                "tools_used": tools_used,
                "steps": step_count,
                "model": used_model,
                "stop_level": "high",
            }
        if step_count >= max_steps:
            if channel:
                await channel.send(f"⚠️ Reached maximum steps ({max_steps}). Stopping.")
            if not final_answer.strip():
                # The agent ran out of budget before producing an answer.
                # Rather than posting "(no response)", make one last
                # tool-free call so the work it did is not thrown away.
                final_answer = await _summarise_at_limit(messages, max_tokens)
            break
        if not retrying:
            step_count += 1
        retrying = False

        # Keep the request inside the model's context window.
        messages = trim_context(messages)

        # Try the models in order: Nemotron, MiniMax, then Groq. A turn with
        # a picture in it skips the one that cannot look at images.
        #
        # A step that has to call a tool keeps the same order: Nemotron
        # honours tool_choice="required" (checked against the live
        # endpoint - it comes back with the call, not with an answer), so
        # there is no model that has to be skipped to make the forcing
        # mean anything.
        step_chain = chain
        force_now = force_tool
        force_tool = False

        stream = None
        last_error = None
        # No model would take the call. A rate limit, a service that is
        # full, a connection that dropped: those clear on their own, so
        # the call is tried again - five seconds apart, for as long as it
        # takes. A bad key or a model that does not exist is not one of
        # those, and waiting does not help, so it is given up on at once.
        waited = 0.0
        while True:
            transient = False
            for _name, client, model in step_chain:
                try:
                    stream = await client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=0.6,
                        max_completion_tokens=max_tokens,
                        top_p=0.95,
                        stream=True,
                        tools=tools,
                        tool_choice="required" if force_now else "auto",
                        extra_body=extra_body_for(_name, thinking=thinking),
                    )
                    used_model = model
                    break
                except Exception as exc:
                    last_error = exc
                    if is_transient(exc):
                        transient = True
                    continue

            if stream is not None:
                break

            if not transient:
                # The provider said no, not "not now". Trying again would
                # only make the person wait for an answer that is not
                # coming.
                logger.warning(f"the model would not answer the call "
                               f"({str(last_error)[:120]}) - giving up")
                break

            if ANSWER_RETRY_MAX_WAIT and waited >= ANSWER_RETRY_MAX_WAIT:
                logger.warning(f"still getting no answer after "
                               f"{int(waited)}s of waiting - giving up")
                break

            waited += ANSWER_RETRY_DELAY
            logger.warning(f"the provider is not taking the call "
                           f"({str(last_error)[:120]}) - trying again in "
                           f"{ANSWER_RETRY_DELAY}s")
            await asyncio.sleep(ANSWER_RETRY_DELAY)

        if stream is None:
            if channel:
                await channel.send(f"⚠️ LLM API error: {str(last_error)[:150]}")
            return {
                "answer": final_answer or "LLM API error",
                "tools_used": tools_used,
                "steps": step_count,
                "model": used_model,
            }

        step_content = ""
        tool_calls_accum = {}
        finish_reason = None
        # How much thinking this step produced. The reasoning and the answer
        # come out of the same token allowance, so a step can spend all of
        # it thinking and answer nothing - and then the bot has nothing to
        # send. This is how much thinking was spent, so that case can be
        # spotted.
        step_reasoning = 0

        try:
            async for chunk in stream:
                # The provider sends a final usage-only chunk with an empty
                # "choices" list. Skip it instead of crashing on choices[0].
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    step_content += delta.content
                # The model's reasoning arrives in its own field. It is not
                # part of the answer, so it is read and dropped rather than
                # shown to the user.
                if getattr(delta, "reasoning_content", None):
                    step_reasoning += 1
                if chunk.choices[0].finish_reason:
                    finish_reason = chunk.choices[0].finish_reason
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tool_calls_accum:
                            tool_calls_accum[idx] = {"id": "", "name": "", "arguments": ""}
                        if tc.id:
                            tool_calls_accum[idx]["id"] = tc.id
                        if tc.function.name:
                            tool_calls_accum[idx]["name"] = tc.function.name
                        if tc.function.arguments:
                            tool_calls_accum[idx]["arguments"] += tc.function.arguments
        except Exception as exc:
            # A stream can fail mid-flight (rate limit, network drop).
            #
            # If the answer had already started, it stands - half an
            # answer is worth more than none. If nothing came of the step,
            # the step is tried again after a wait, because a turn that
            # ends in "LLM stream error" is not a reply to anybody. A
            # failure that a wait can fix is waited out, for as long as it
            # takes; one that cannot be waited out is given up on.
            if final_answer.strip():
                if channel:
                    await channel.send(f"⚠️ LLM stream error: {str(exc)[:150]}")
                return {
                    "answer": final_answer or "LLM stream error",
                    "tools_used": tools_used,
                    "steps": step_count,
                    "model": used_model,
                }

            if not is_transient(exc):
                if channel:
                    await channel.send(f"⚠️ LLM stream error: {str(exc)[:150]}")
                return {
                    "answer": final_answer or "LLM stream error",
                    "tools_used": tools_used,
                    "steps": step_count,
                    "model": used_model,
                }

            logger.warning(f"the stream died mid-answer ({str(exc)[:120]}), "
                           f"trying again in {ANSWER_RETRY_DELAY}s")
            await asyncio.sleep(ANSWER_RETRY_DELAY)
            retrying = True
            continue

        if tool_calls_accum:
            # This round used tools. The run of them is what the self-check
            # counts, so it goes up here and comes back down when a round
            # ends without a tool call.
            tool_rounds += 1
            tool_calls_list = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for tc in tool_calls_accum.values()
            ]
            if persist and user_id is not None:
                await db_add_message(user_id, "assistant", step_content or "",
                                     tool_calls=tool_calls_list)
            # The API requires the assistant turn that requested the tool calls
            # to precede the tool results, otherwise the next request is rejected.
            messages.append({
                "role": "assistant",
                "content": step_content or None,
                "tool_calls": tool_calls_list,
            })
            # Text emitted before a tool call is a preamble ("Let me gather
            # more data..."), not part of the answer. Keep it out of the
            # final answer but preserve it for the model's own context.
            step_content = ""
        else:
            # No real tool calls: this is meant to be the answer - unless it
            # is a tool call written out as text, which some models do. That
            # is a failure of the model, not an answer, and the room found
            # out the hard way: the question got no reply at all. Drop this
            # model for the rest of the turn and let the next one in the
            # chain answer.
            if text_tool_call(step_content):
                logger.warning(
                    f"{used_model} wrote a tool call as text - trying the "
                    f"next model")
                step_chain = [e for e in step_chain if e[2] != used_model]
                step_content = ""
                tool_rounds = 0
                retrying = True
                continue
            # No tool calls: this is the real answer. Discard any preamble
            # collected during earlier tool-calling steps.
            tool_rounds = 0
            if finish_reason == "length":
                # The answer was cut off by the token limit and will be
                # continued, so append rather than replace - otherwise the
                # earlier part of the answer is lost.
                final_answer += step_content
                continued = True
            elif continued:
                # The end of an answer that had to be continued: keep the
                # earlier parts too. Replacing them here used to throw away
                # the whole first half of the reply.
                final_answer += step_content
            else:
                final_answer = step_content

        if not tool_calls_accum:
            if finish_reason == "length":
                if persist and user_id is not None:
                    await db_add_message(user_id, "assistant", step_content)
                messages.append({"role": "assistant", "content": step_content})
                if not step_content.strip() and step_reasoning:
                    # The whole allowance went on thinking and nothing was
                    # said. The reasoning and the answer come out of the
                    # same budget, so asking it to think harder is the one
                    # thing that will not help: ask it to answer now.
                    messages.append({
                        "role": "user",
                        "content": (
                            "You used the whole token budget thinking and "
                            "produced no answer. Stop deliberating and give "
                            "the answer now, in a few sentences. If you "
                            "cannot say more, say what you know."
                        ),
                    })
                else:
                    messages.append({
                        "role": "user",
                        "content": "Continue your response from where you left off.",
                    })
                continue

            if not step_content.strip() and not final_answer.strip():
                # The model finished the step without saying anything.
                # That is not an answer, and posting "(no response)" in a
                # chat room is not a reply to anybody - so the turn is
                # asked again after a wait, with the message put back in
                # front of it.
                #
                # Some models reason first and finish the turn without
                # answering: the reasoning comes back, the answer does
                # not, and the stop reason is an ordinary end-of-turn.
                # The request succeeded, so nothing complains - the only
                # way to notice is to look. A model that has just done
                # that is moved to the back of the chain, because the
                # same empty answer comes back the same way, and the
                # next attempt asks a different model.
                silent_models.add(used_model)
                chain = ([e for e in chain if e[2] not in silent_models]
                         + [e for e in chain if e[2] in silent_models])
                if no_answer_attempts < ANSWER_RETRY_ATTEMPTS:
                    no_answer_attempts += 1
                    logger.warning(f"the model produced no answer, retrying "
                                   f"in {ANSWER_RETRY_DELAY}s")
                    await asyncio.sleep(ANSWER_RETRY_DELAY)
                    nudge = ("You produced no answer. Say it now - do not "
                             "think it through again.")
                    if original_request:
                        nudge += (
                            "\n\nThe message to answer is this one, and no "
                            f"other:\n\"{original_request[:1500]}\""
                        )
                    messages.append({"role": "user", "content": nudge})
                    retrying = True
                    continue

            if require_tool and not tools_used and nudged < 1:
                # The model answered a real job out of its memory. Before
                # making it do the work again, ask whether this message
                # asked for something that has to come from a source: a
                # question that needs a lookup, or a person talking about
                # their day. The model tells them apart, and a personal
                # message is left alone.
                nudged += 1
                wanted = False
                try:
                    from presence import needs_lookup

                    wanted = await needs_lookup(original_request)
                except Exception as exc:
                    print(f"the lookup check failed: {exc}")

                if not wanted or is_silence(step_content):
                    # It was conversation, or something that needs no
                    # source. The answer stands. A refusal to speak
                    # stands too: the message was not for the bot, so
                    # there is nothing to look up.
                    if persist and user_id is not None and not is_silence(step_content):
                        await db_add_message(user_id, "assistant", step_content)
                    break

                # It asked for something with an answer, so the answer has
                # to come from a source. The next step is not allowed to
                # end without a tool call.
                force_tool = True
                retry = TOOL_RETRY_NOTE
                if original_request:
                    retry += (
                        "\n\nThe message to answer is this one, and no "
                        f"other:\n\"{original_request[:1500]}\""
                    )
                messages.append({"role": "assistant", "content": step_content})
                messages.append({"role": "user", "content": retry})
                continue

            # A refusal to speak is not stored: the room's record is what
            # was said, and "NO_REPLY" was not said to anybody.
            if persist and user_id is not None and not is_silence(step_content):
                await db_add_message(user_id, "assistant", step_content)
            break

        # Send one status message per step, not per tool call. The model often
        # requests several searches in one step, which produced duplicate
        # "Step N - Searching the web..." lines.
        step_labels = []
        for tc in tool_calls_accum.values():
            label = STATUS_LABELS.get(tc["name"], f"Running {tc['name']}...")
            if label not in step_labels:
                step_labels.append(label)
            if tc["name"] not in tools_used:
                tools_used.append(tc["name"])

        if channel and on_step is None:
            # When a caller supplies on_step it does its own reporting (a
            # background job posts a throttled heartbeat). Sending both
            # meant two messages per step saying the same thing.
            #
            # No "Step 1 -" in front of it. The step number means nothing to
            # the person reading the room, and the bold formatting is the
            # loudest thing about it - it is the single most obviously
            # machine-written line the bot posts. A person waiting for an
            # answer says what they are doing, not which step they are on.
            await channel.send(" ".join(step_labels))
        if on_step is not None:
            await on_step(step_count, max_steps, step_labels)

        step_failed = False
        for tc in tool_calls_accum.values():
            try:
                args = json.loads(tc["arguments"])
            except (json.JSONDecodeError, TypeError) as exc:
                args = {}
                # An unsuccessful action result, which is what the model
                # needs to see: it names the tool and what was wrong, so
                # the next step corrects the call instead of running it
                # with nothing in it.
                result = (f"Error: the arguments for {tc['name']} were not "
                          f"valid JSON ({str(exc)[:80]}). Call it again "
                          f"with a single object of named arguments.")
                logger.warning(f"unparseable arguments for {tc['name']}")
            else:
                # What the tool says it takes, against what it was sent.
                # A failure here is not a reason to skip the call - the
                # args go through - but the error goes back with the
                # result, and the model corrects it.
                args, why = validate_args(tc["name"], args)
                if why:
                    logger.warning(why)
                # The model can get stuck calling the same thing over and over
                # - the log showed eighteen identical Kaggle runs in a row,
                # nearly two hours, because each one started from nothing.
                # A call that has already succeeded does not need doing again.
                # Enhanced deduplication: track by normalized args for smarter detection
                normalized_args = _normalize_tool_args(args)
                key = (tc["name"], normalized_args[:200])
                tool_counts[tc["name"]] = tool_counts.get(tc["name"], 0) + 1

                # Warn after 6 calls to same tool type
                if tool_counts[tc["name"]] >= 6 and tc["name"] not in warned_tool_count:
                    warned_tool_count.add(tc["name"])
                    messages.append({
                        "role": "user",
                        "content": (
                            f"You have called `{tc['name']}` {tool_counts[tc['name']]} "
                            f"times in this turn. Each call is expensive. Work with "
                            f"the results you have rather than running it again."
                        ),
                    })

                # The exact same call: it has already been made twice and
                # worked twice, so a third one would cost a minute and
                # change nothing.
                if call_counts.get(key, 0) >= 2:
                    result = (
                        f"This exact `{tc['name']}` call has already been made "
                        f"twice in this turn and produced a result both times. "
                        f"It was not run again. Work with the result you already "
                        f"have, change the arguments, or answer the user."
                    )
                    messages.append({
                        "role": "user",
                        "content": (
                            f"You have called `{tc['name']}` with exactly the same "
                            f"arguments three times. Repeating it will not change "
                            f"the result, so the last one was not run. Do something "
                            f"different: change the script, work with the files "
                            f"the earlier runs produced, or answer the user with "
                            f"what you already have."
                        ),
                    })
                # The same tool, different arguments, several times over. The
                # results are nearly always the same.
                elif tool_counts[tc["name"]] >= 3 and _near_duplicates(
                        call_counts, tc["name"]):
                    result = (
                        f"You are calling `{tc['name']}` multiple times with "
                        f"similar arguments in this turn. Use the tool results "
                        f"you already have rather than making more calls."
                    )
                else:
                    # A tool that raises must not kill the whole turn - the
                    # model needs to see the error so it can recover or answer
                    # directly.
                    try:
                        result = await _run_tool(tc["name"], args, channel, user_id)
                    except Exception as exc:
                        result = f"Error: {tc['name']} tool failed: {exc}"
                        if channel:
                            await channel.send(
                                f"⚠️ The `{tc['name']}` tool failed: {str(exc)[:150]}"
                            )
                    # What was wrong with the arguments goes back with the
                    # result, the way Neuro-sama's action result does: the
                    # tool did what it could, and the model is told what it
                    # got wrong so it can correct the call rather than
                    # build on a broken one.
                    if why:
                        result = f"{why}\n\n{result}"
                    # Only a call that worked counts towards the repeat limit:
                    # retrying a call that failed is exactly what should
                    # happen.
                    if not _is_failure(result):
                        call_counts[key] = call_counts.get(key, 0) + 1

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": tc["name"],
                "content": result,
            })
            if persist and user_id is not None:
                await db_add_message(user_id, "tool", result,
                                     tool_call_id=tc["id"], name=tc["name"])

            if _is_failure(result):
                step_failed = True

        tool_calls_accum.clear()

        # The salt. After a few tool rounds in a row the model is asked to
        # check itself, because that is where the loop starts and where
        # the output starts being taken for fact.
        #
        # It goes in here, after the tool results, rather than before the
        # call: the API needs the assistant turn that asked for the tools
        # to be followed by their results, and a message in between is a
        # rejected request. It goes in before the "the tools are broken"
        # note so that, when the tools really are broken, that note is
        # the last thing the model reads - it is the one that matters.
        if tool_rounds > TOOL_SALT_AFTER and not salted:
            salted = True
            messages.append({
                "role": "user",
                "content": TOOL_SALT.format(count=tool_rounds),
            })
            logger.info(f"the turn has used tools {tool_rounds} times in a "
                        f"row - asking the model to check itself")

        if step_failed:
            failed_count += 1
            if failed_count >= 2:
                # The tool is not working. Tell the model to stop calling
                # tools and answer with whatever it has.
                messages.append({
                    "role": "user",
                    "content": (
                        "The tools are returning errors and are not working right now. "
                        "Do not call any more tools. Answer the user directly with the "
                        "information you already have, and mention briefly that the "
                        "tool was unavailable if relevant."
                    ),
                })
                failed_count = 0
        else:
            failed_count = 0

    # The model read the room and decided this message was not for it.
    # This is checked before the repeat check and before the guard: a
    # refusal to speak is not an answer, and asking for a different one
    # would make it speak.
    #
    # Unless Discord says it IS for it. A reply to one of the bot's own
    # messages, or a mention of the bot, is a message for the bot - Discord
    # knows that exactly. When the model refuses one of those it has not
    # read the room; it has ignored the one fact that was certain, and the
    # refusal is not obeyed. It is asked again, told the answer is wanted,
    # and this time there is nothing to refuse.
    if is_silence(final_answer) and reply_to_me:
        logger.info("the model refused a message that is a reply to it - "
                    "asking again")
        for _name, client, model in provider_chain():
            try:
                content = await modelcall.complete(
                    client, model, base_messages + [{
                        "role": "user",
                        "content": (
                            "That message is a reply to one of your own "
                            "messages, so it is a message for you. Answer it "
                            "now. Do not write NO_REPLY - there is nothing "
                            "to refuse. Say whatever is true and useful."
                        ),
                    }],
                    provider=_name, temperature=0.7, max_tokens=max_tokens)
                if content and not is_silence(content):
                    final_answer = content
                    break
            except Exception as exc:
                print(f"could not get an answer to a reply to the bot: {exc}")
                continue

    if is_silence(final_answer):
        logger.info("the model decided this message was not for it")
        return {
            "answer": "",
            "tools_used": tools_used,
            "steps": step_count,
            "model": used_model,
            "silent": True,
        }

    answer = _collapse_repeats(final_answer or "(no response)")

    # The loop breaker. A reply that copies an earlier one is almost always
    # a model stuck in a groove rather than an answer, so it is asked for a
    # different one. If the second attempt is a copy too, the original stands.
    #
    # A question that asks the bot to repeat what it said is exempt: quoting
    # itself is the answer there, and the breaker would throw away the very
    # line the person was asking about.
    if (final_answer and not _asks_for_a_recall(original_request)
            and repeats_history(final_answer, prior_answers)):
        logger.warning(f"answer repeat detected, requesting fresh response")
        fresh = await _fresh_answer(base_messages, max_tokens)
        if fresh and not repeats_history(fresh, prior_answers):
            answer = _collapse_repeats(fresh)
            logger.info("received non-repeating answer, using it")

    # The voice check. A reply in the wrong register is asked for again,
    # because the bot's own old replies are in its context and a model
    # copies what it reads: one reply in the wrong voice pulls the next
    # one into the same voice, and the room gets a formal bot that cannot
    # stop being formal.
    expected_term = ""
    try:
        from config import kinship_for

        found = kinship_for(speaker_id)
        expected_term = found[0] if found else ""
    except Exception:
        expected_term = ""

    try:
        from guard import dig_problem, partner_problem, register_problem

        problem = register_problem(answer, expected_term)
        # The prompt asks for the daughter register and the model
        # occasionally answers as a girlfriend or as somebody taking a
        # rise out of Jade. Both were said live after the prompt had
        # banned them, so the same rule is checked here as a rule and
        # not only as a request.
        if not problem:
            problem = partner_problem(answer)
            if problem:
                problem = f"partner register ({problem})"
        if not problem:
            problem = dig_problem(answer)
            if problem:
                problem = f"reduces somebody in the room to a type ({problem})"
    except Exception as exc:
        logger.error(f"the register check failed: {exc}")
        problem = ""

    if problem:
        logger.warning(f"wrong register ({problem}), asking again")
        again = await _voice_answer(base_messages, max_tokens, problem,
                                    expected_term)
        if again and not register_problem(again, expected_term):
            answer = _collapse_repeats(again)
            logger.info("got an answer in the right register")
        elif again:
            # Still wrong. The first answer stands: a wrong-voice answer
            # is better than no answer, and the guard still has its say.
            logger.info("the answer came back in the wrong register again")

    # The guard. The prompt asks for a particular voice; this is what makes
    # sure the voice that actually arrives is that one. It strips the
    # bot-speak, the prompt echoes and the "let me know if you need anything
    # else" - and it leaves the substance of the answer alone.
    try:
        from guard import sanitize_reply

        answer = sanitize_reply(answer)
    except Exception as exc:
        logger.error(f"the guard could not check the reply: {exc}")

    # Log completion metrics
    logger.debug(f"turn completed: {step_count} steps, {len(tools_used)} tools, "
                 f"model={used_model}, answer_len={len(answer)}")

    return {
        "answer": answer,
        "tools_used": tools_used,
        "steps": step_count,
        "model": used_model,
    }


async def get_nvidia_response_full(user_id, user_message, channel=None,
                                   attachments=None, scopes=None,
                                   write_scope=None, shared: bool = False,
                                   speaker=None, roster=None, shape: str = "",
                                   bot_name: str = "", bot_aliases=(),
                                   write_scopes=None, news=None,
                                   preferred_model: str = "", language: str = "",
                                   reply: str = "", decides: bool | None = None,
                                   should_stop=None):
    """Answer a message, persist the exchange, and return the answer plus metadata.

    `scopes` are the context keys to read from. A channel with more than one
    person passes the person's own key and the channel's shared key, so the
    bot knows what everybody in the room has been talking about.

    `write_scope` is where the new rows are stored - the shared channel key
    when the room has more than one person, so the thread stays together.

    `write_scopes` is where a *memory* learned in this turn is stored, which
    is not always the same thing as where the conversation goes. It is a
    list because a shared room stores what it learns under both the room's
    key and the person's, so the fact is still known when somebody else
    asks. A detached room - one that knows the whole picture but shares
    nothing - writes only to its own key, so what is learned there stays
    there. It defaults to `scopes`, which is what an ordinary room wants.

    `speaker` and `roster` say who is being talked to and who else is in
    the room. They are read from the channel, not from a list in the code,
    so the bot always knows the names it needs.

    `shape` is what the presence classifier made of the message: "aside",
    "question" or "deep". It decides how long the reply should be, and
    whether the model needs to think before it answers.

    `bot_name` and `bot_aliases` are the bot's own names, so it knows what
    it is called.

    `news` is what the room's news channel has been given today. It goes
    into the prompt as knowledge, and it answers a question about the news
    better than a web search does - so a question the feed covers is not
    forced through a lookup.

    `preferred_model` is the model somebody chose for this room with
    !model. It is put first in the chain, with the rest kept behind it as
    fallbacks.

    `language` is what somebody asked for in this room. The room asked
    for English, got one English answer, and then went back to
    Vietnamese - because the language of a reply was read off the last
    few lines of chat rather than off what had been asked for. An
    explicit request is a rule, and it goes into the prompt next to the
    message.

    `reply` is what the message being answered is a reply to: "you",
    "somebody else", or "". Discord knows this exactly, and the model
    was left to guess it from the words alone. It is a fact, and it goes
    into the prompt with the decision.

    `decides` says whether this turn's model is the one deciding whether
    the bot answers. It is None when the caller has no opinion, and then
    the global MODEL_DECIDES switch decides. It is False for the
    messages that are plainly for the bot: there is nothing to decide,
    so the model is not asked, and it cannot talk itself out of
    answering.
    """
    _check_delegation_tool()
    scopes = [str(s) for s in (scopes or [user_id]) if s]
    write_scope = str(write_scope or user_id)
    write_scopes = [str(s) for s in (write_scopes or scopes) if s]

    # The answer cache. A question that has already been answered in this
    # room, by this person, does not need answering again.
    cache_key = _answer_cache_key(user_message, speaker, write_scope, user_id)
    if cache_key:
        cached = CACHES.get("answer", cache_key)
        if cached is not None:
            print(f"answer cache: served '{user_message[:60]}' from the cache")
            # The cached answer keeps its text and its footer, but it is not
            # a fresh run: it took no steps and no tools.
            served = dict(cached)
            served["steps"] = 0
            served["tools_used"] = []
            served["cached"] = True
            return served

    # The whole room, and a window of the rest.
    #
    # The window was the old way round: the bot read the last few hundred
    # rows, so the beginning of the room was invisible and the people in
    # it were only visible in the part of the room the bot had already
    # answered. Now the model is given the room as it was, and it decides
    # for itself what is in it and what it is for.
    #
    # A room's own scope is the conversation. A person's own scope holds
    # everything the bot has ever said to that person - in private, in
    # other rooms - and it is a different conversation, and a big one. So
    # the room is read whole and the rest is read as a window.
    if FULL_HISTORY and shared and write_scope and write_scope in scopes:
        room_rows = await db_get_history_all([write_scope])
        others = [scope for scope in scopes if scope != write_scope]
        other_rows = (await db_get_history_multi(others, limit=PERSON_ROWS)
                      if others else [])
        history = room_rows + list(other_rows)
        history.sort(key=lambda row: str(row.get("created_at") or ""))
    elif FULL_HISTORY:
        history = await db_get_history_all(scopes)
    else:
        history = await db_get_history_multi(scopes, limit=HISTORY_ROWS)

    # The tool calls from earlier turns are not part of the conversation
    # the model is continuing - they are the bot's own machinery, and they
    # are most of the room's rows. What was said is what goes in.
    history = strip_tool_rows(history)

    # The stored conversation can contain a wall of near-identical answers
    # from an earlier bug. Feeding that back is what taught the model to
    # repeat itself, so it is cleaned before it reaches the prompt.
    history = sanitize_history(history)
    user_facts = await db_get_user_facts_multi(scopes)

    # The live Kaggle status goes into the prompt. The model has to know that
    # the tool works right now, not what a remembered note says about it, so
    # the check is made against the real API before the prompt is built.
    kaggle_hint = ""
    try:
        import kaggle_backend

        kaggle_hint = await asyncio.to_thread(kaggle_backend.status_hint)
    except Exception as exc:
        print(f"kaggle status check failed: {exc}")

    system_text = build_system_prompt(
        user_facts, kaggle_hint, shared=shared, speaker=speaker,
        roster=roster, bot_name=bot_name, bot_aliases=bot_aliases, news=news)

    # Group the room into topics and focus the answer on the one this
    # message belongs to. In a room where several threads run together,
    # the full chronological history mixes them; this tells the model
    # which lines belong to the current thread and when they were said.
    if shared and history:
        try:
            from context import topic_context_block

            block = topic_context_block(
                history, user_message, show_names=shared)
            if block:
                system_text += "\n\n" + block
        except Exception as exc:
            print(f"topic context skipped: {str(exc)[:100]}")

    messages = [{"role": "system", "content": system_text}]
    messages.extend(history_to_messages(history, show_names=shared))

    # If the user attached pictures, hand them to the vision model.
    content = user_message
    stored = user_message
    if attachments:
        try:
            content, note = await build_image_content(attachments, user_message)
            stored = user_message + note
        except Exception as exc:
            print(f"could not prepare images: {exc}")
            content = user_message
            stored = user_message

    # Who said the message. In a room the model has to know that, because
    # the answer depends on it: the same words from Jade and from Damian
    # are two different messages, and the kinship terms are not
    # interchangeable.
    speaker_name = ""
    if speaker:
        speaker_name = str(speaker.get("plain") or speaker.get("name") or "").strip()

    if shared and speaker_name and not content.startswith(f"{speaker_name}:"):
        content = f"{speaker_name}: {content}"

    messages.append({"role": "user", "content": content})
    await db_add_message(write_scope, "user", stored,
                         name=(speaker_name or None) if shared else None)

    # The register decision, as the last thing before the question. Without
    # it, a conversation that has been personal for a while pulls the next
    # message into the same register - and a technical question gets
    # answered out of the model's memory instead of with a tool.
    try:
        from prompts import turn_note

        # Is this turn's model the one deciding whether the bot speaks?
        # The caller knows: for the messages Discord can place, there is
        # nothing to decide, and a model that is asked to decide a
        # message that is plainly for it sometimes talks itself out of
        # answering.
        the_model_decides = MODEL_DECIDES if decides is None else bool(decides)
        messages.insert(len(messages) - 1, {"role": "system",
                                            "content": turn_note(the_model_decides,
                                                                 language,
                                                                 reply=reply)})
    except Exception as exc:
        print(f"could not add the turn note: {exc}")

    # How big a reply this turn wants. A person answers in proportion: a
    # remark made in passing gets a line back, and the same note applied
    # to a question makes the voice worse, so only a passing remark gets
    # one. The note sits beside the message, where a note is read.
    if shape == "aside":
        messages.insert(len(messages) - 1, {
            "role": "system",
            "content": (
                "[This is a passing remark, not a prompt for an essay. "
                "Answer it at its own size: a line or two, then stop. No "
                "closing reflection, no summary of what they said.]"
            ),
        })

    # How the room actually talks. Examples beat adjectives: a model told
    # "be casual" writes a generic kind of casual, while a model shown three
    # real lines writes in the register of those lines. Neuro-sama gets this
    # for free from a live stream of chat; here it comes from the room's
    # own history, so the bot stops saying "Bạn" to people who have been
    # talking like friends all evening.
    try:
        from prompts import voice_examples, voice_note

        anchor = voice_note(voice_examples(history))
        if anchor:
            messages.insert(len(messages) - 1, {"role": "system",
                                                "content": anchor})
    except Exception as exc:
        print(f"could not add the voice anchor: {exc}")

    # The reasoning is what makes a reply slow, and a passing remark does
    # not need it. Everything else gets the full treatment.
    #
    # The shape is asked from the scanner, and the scanner does not
    # always give one - `Q5` came back for eleven of twenty answers in
    # the real room, which is a decision with a digit that is not a
    # shape. Written as "not aside", an empty shape is *thinking*, so
    # every one of those turns paid for reasoning it did not need and
    # got the long-reply treatment for a one-line remark. Written as
    # "one of the two that want it", an absent shape is what a missing
    # answer should be: the small one.
    thinking = shape in ("question", "deep")

    # If the question depends on the world as it is now, remind the model to
    # source and verify before answering. Cheap to add, and it stops the model
    # confidently answering from stale training data.
    #
    # Unless the room's own news feed already answers it. The feed is
    # today's news, about the things this room reads, and it is fresher
    # than anything a search would turn up in the next ten seconds. So a
    # question about the news is answered from what Lain has read, and
    # the lookup is skipped.
    try:
        from newsfeed import is_news_question

        digest_covers = bool(news) and is_news_question(user_message)
    except Exception:
        digest_covers = False

    if needs_fresh_data(user_message) and not digest_covers:
        messages.insert(1, {"role": "system", "content": FRESHNESS_REMINDER})

    # Pull in anything worth remembering from earlier conversations.
    try:
        from memory import format_memories, is_available, retrieve_memories

        if await is_available():
            # The relationship impressions come first, because they decide
            # the tone of the reply and everything else is easier to get
            # wrong once the wrong voice is set.
            try:
                from memory import build_impressions

                impressions = await build_impressions(
                    scopes, speaker=speaker, roster=roster)
                if impressions:
                    messages.insert(1, {"role": "system", "content": impressions})
            except Exception as exc:
                print(f"relationship impressions failed: {exc}")

            # The query carries the names of the people in the room, so that
            # what the bot knows about *them* comes back - not just what is
            # about the subject of the message. In a room, that is the
            # difference between knowing how the people relate and knowing
            # nothing about them.
            query = user_message
            if shared and roster:
                names = " ".join(
                    (entry.get("plain") or entry.get("name") or "")
                    for entry in roster
                ).strip()
                if names:
                    query = f"{user_message} {names}"

            memories = await retrieve_memories(
                user_id, query, top_k=6, scopes=scopes
            )
            memories_text = format_memories(memories, shared=shared)
            if memories_text:
                messages.insert(1, {"role": "system", "content": memories_text})
    except Exception as exc:
        print(f"memory retrieval failed: {exc}")

    # Keep the whole conversation, but compact it if it has grown too large.
    # Older turns are summarised rather than dropped, so the model keeps the
    # thread of what the user wants. The summary is cached per scope, so in a
    # room both people get the same summary.
    messages = await compact_history(messages, user_id=write_scope)

    # Track any files written during this turn so generated images (diagrams,
    # plots) can be attached to the reply automatically.
    tracker: list[str] = []
    token = written_files.set(tracker)

    # Whether this turn should have looked something up. The presence
    # classifier has already said whether the message is a real job ("deep"),
    # so this is a model's opinion and not a list of words; the freshness
    # check is the older one, kept for the turns that never reach a room.
    require_tool = (shape == "deep" or needs_fresh_data(user_message)) \
        and not digest_covers

    # Is this message one Discord says is for the bot? Discord knows it
    # exactly - a reply to one of the bot's own messages, or a mention of
    # it - and the agent loop needs that fact: when a message is that
    # plainly for the bot, a refusal to speak is not the model's call to
    # make, and the loop is asked once more instead of obeying it.
    reply_to_me = reply in ("you", "you mentioned")

    try:
        result = await run_agent_loop(
            messages,
            user_id=write_scope,
            channel=channel,
            max_steps=MAX_AGENT_STEPS,
            thinking=thinking,
            require_tool=require_tool,
            speaker_id=str((speaker or {}).get("id") or ""),
            preferred_model=preferred_model,
            reply_to_me=reply_to_me,
            should_stop=should_stop,
        )
    finally:
        written_files.reset(token)

    result["files"] = [p for p in tracker if os.path.exists(p)]
    result["footer"] = _footer_for(result)

    # Keep the answer, if this is the kind of answer worth keeping.
    if cache_key and _cacheable(result, user_message):
        CACHES.put("answer", cache_key, dict(result))

    # Learn from this exchange in the background, so it never delays the reply.
    _schedule_memory_update(user_id, user_message, result["answer"],
                             scopes=write_scopes,
                             person_name=(speaker or {}).get("plain")
                             or (speaker or {}).get("name"))

    return result

def _schedule_memory_update(user_id, user_message: str, answer: str,
                            scopes: list[str] = None, person_name: str = None):
    """Extract durable facts from the exchange and store them.

    Runs in the background so it never delays the reply, and skips
    exchanges that cannot contain a durable fact - otherwise every "hi"
    would cost an LLM call and an embedding call.

    `person_name` is who was talking. Memories are written with that name
    in them rather than with "the user", because in a room with more than
    one person "the user" is ambiguous - and a memory the model cannot
    attribute is a memory it will get wrong.
    """
    async def run():
        try:
            from memory import (
                extract_memories,
                is_available,
                store_memories,
                worth_extracting,
            )

            if not (answer or "").strip():
                # The model decided to say nothing. There is no exchange
                # to learn anything from.
                return
            if not worth_extracting(user_message, answer):
                return
            if not await is_available():
                return
            memories = await extract_memories(
                f"USER: {user_message}\n\nASSISTANT: {answer}",
                person_name=person_name,
            )
            if memories:
                await store_memories(user_id, memories, source="conversation",
                                     scopes=scopes)
        except Exception as exc:
            print(f"memory update failed: {exc}")

    try:
        asyncio.create_task(run())
    except RuntimeError:
        pass


async def get_nvidia_response(user_id, user_message, channel=None):
    """Answer a message and persist the exchange. Returns the answer text."""
    result = await get_nvidia_response_full(user_id, user_message, channel)
    return result["answer"]
