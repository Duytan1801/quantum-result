"""The room's memory as a graph, not a list.

This is Graphiti (getzep/graphiti) wired to this project. A short account of
what it buys us, because it is not obvious what a graph does that the flat
`memories` table does not.

**What the flat store cannot do.** The room's `memories` rows carry no
relationships and no time. "jade_m8 feels very tired today" is a row; six
weeks later it is the same row, asserted as confidently as on the day it was
written, because nothing ever invalidated it. The tell is in the live
database: the same fact stored up to three times, once per scope, because
there is no relationship to hold it together - so each scope has its own copy
to keep.

Graphiti's context graph holds a fact as an edge with a **validity window**
and an **episode** it came from. When what is true changes, the old edge is
invalidated rather than deleted, so a query can ask what is true *now* and
get a different answer from what was true in November. And every edge traces
back to the message it came from, which is the provenance this project has
wanted since the first time it could not explain why it believed something.

**How it is wired, and why it is not the only memory.** This is a second
layer behind a flag, not a replacement. Three reasons:

1. It needs a graph database to be up. The embedded Relate driver keeps the
   graph in a file on disk, so it is a dependency of the process rather than
   a service - but a dependency is a dependency, and a bot that cannot answer
   a question because its graph is broken is worse than a bot with the flat
   memory it had yesterday.
2. It needs an LLM that reliably emits structured output for extraction. The
   graph is only as good as the triples pulled out of a message, and the
   models this room actually uses are not the ones Graphiti is tuned against.
3. It is on the read path of every reply. Until it has been measured against
   the flat store on this room's own questions, it does not get to be the one
   thing between a message and its answer.

So: `GRAPH_MEMORY=1` turns it on, it ingests alongside the flat store, and it
is asked alongside it. The flat store stays until the graph has been shown to
be better on this room.

**Scopes.** An episode's `group_id` is this project's scope - the room, or
the person - so one room cannot read another room's facts, and the test-room
rule from `scopes.is_test_scope` applies here too: a test room contributes
nothing.
"""

import asyncio
import json
import os
import time

from config import NVIDIA_API_URL, NVIDIA_API_KEY

# Where the graph lives. A file, so a restart keeps what it learned; the
# alternative is a Neo4j or FalkorDB server, which this deployment does not
# have and should not need for a memory layer.
# The durable home for the graph, and the fallback.
#
# Render's blueprint could set GRAPH_MEMORY=1, but a blueprint env value
# only reaches a service when Render re-syncs the service definition - not
# on a plain git-push deploy - so the live status page read `{'on': False}`
# with the flag sitting in render.yaml. A switch that needs a dashboard
# click nobody was told about is not a default, so the default is on and
# the switch exists to turn it *off*.
GRAPH_MEMORY = (os.getenv("GRAPH_MEMORY", "1").strip().lower()
                not in ("", "0", "false", "no"))

# The graph is a file on the platform's disk, which is wiped every deploy.
# That is acceptable because the durable record is `conversation_history`:
# `backfill()` rebuilds from it. A lost graph is a rebuild, not a hole.
GRAPH_PATH = os.getenv("GRAPH_MEMORY_PATH",
                       os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    ".graph"))

# Ingest an episode without blocking the reply. Graphiti's extraction makes
# a handful of LLM calls per message; the room should not wait for them.
GRAPH_ASYNC = os.getenv("GRAPH_MEMORY_ASYNC", "1").lower() not in ("0", "false")

SEMAPHORE = int(os.getenv("GRAPH_SEMAPHORE_LIMIT", "4"))

_state = {
    "graph": None,          # the Graphiti instance, once built
    "failed_at": 0.0,       # when it last refused, so it is not retried hot
    "ingested": 0,
    "queries": 0,
}
RETRY_AFTER = 300.0


def _group(scope: str) -> str:
    """A scope this project uses, as a `group_id` Graphiti will accept.

    This project's scopes are `channel:<id>`, a bare id, or a
    `setting:...` key. Graphiti's `group_id` allows only alphanumerics,
    dashes and underscores, and a colon is not one of them - so the first
    attempt at ingest failed on every single message with `group_id
    "channel:1569..." must contain only alphanumeric characters`.

    The mapping has to be reversible, so the graph's group can be turned
    back into the scope it came from and the answer can be attributed.
    """
    text = str(scope or "")
    if not text:
        return ""
    # A channel is `channel:<id>` and a person is a bare id, so the two
    # cannot collide: after the swap a group is either `channel_<digits>`
    # or `<digits>`, and only one of them can have started with the colon.
    return text.replace(":", "_")


def _scope(group: str) -> str:
    """The scope a Graphiti `group_id` came from, if it was one of ours."""
    text = str(group or "")
    if text.startswith("channel_"):
        return "channel:" + text[len("channel_"):]
    return text


EXTRACTION_INSTRUCTIONS = """You are reading one message from a chat room between
friends who are a family. They write in lowercase, in Vietnamese and English
mixed together, and most of what they say is affection, teasing, and things
that happened to them today.

Extract a fact even when it is small. These all count:

  - who said something to whom: "anh told em to rest"
  - how somebody is: "em is tired today", "em is feeling better now"
  - what somebody is doing or plans to do: "em is studying for an exam"
  - what they like or dislike: "em hates that song"
  - what happened to them: "em's phone broke again"
  - what is going on between two of them: "em and anh had a fight"

A message of only affection - "lob u", "i miss you" - is a fact about how
somebody feels about somebody. Say it that way.

Do not invent a relationship that is not in the message. If the message is
one person saying something about themselves, the fact is about that person.
"""


def _clients():
    """The LLM and the embedder, pointed at this project's own endpoints.

    Graphiti defaults to OpenAI. This project has NVIDIA keys and no OpenAI
    one, and a second LLM account for one subsystem is a second thing to keep
    working - so both are pointed at the URL the rest of the bot already
    uses.

    The embedder is not Graphiti's. Its OpenAI-compatible client sends a
    plain `input`/`model` body, and this account answers that with HTTP 410 -
    it wants `input_type` and `truncate`, which is what `memory.embed` already
    sends and has been sending for weeks. So the embedder is this project's
    own, wrapped in the interface Graphiti expects: one embed call per query,
    the same model the flat store ranks with, so both layers agree on which
    words are near each other.
    """
    import memory as flat_memory
    from graphiti_core.embedder.openai import (
        OpenAIEmbedder,
        OpenAIEmbedderConfig,
    )
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.llm_client.openai_generic_client import (
        OpenAIGenericClient,
    )

    class NvidiaEmbedder(OpenAIEmbedder):
        """Graphiti's embedder interface, this project's embed call.

        One method is different: `create`. Graphiti's posts a plain
        input/model body to the configured URL; this project's account
        answers that with HTTP 410 because it wants `input_type` and
        `truncate`. So `create` defers to `memory.embed`, which sends
        them, retries, and returns nothing on failure.
        """

        async def create(self, input_data):
            """One vector for one query - the shape Graphiti searches with.

            `input_type="query"` is this account's, not OpenAI's: the model
            has an asymmetric query/passage mode, and the flat store asks for
            "query" when it searches and "passage" when it stores. Using the
            same split here means the graph's search query and the flat
            store's are the same shape.
            """
            texts = [input_data] if isinstance(input_data, str) else list(input_data)
            vectors = await flat_memory.embed(texts, input_type="query")
            if len(vectors) != len(texts):
                raise RuntimeError(
                    f"the embedder came back with {len(vectors)} of {len(texts)}")
            return vectors[0][: self.config.embedding_dim]

        async def create_batch(self, input_data_list):
            """One vector per text, embedded as passages.

            `memory.embed` shortcuts the "query" case to the first text only,
            because the flat store only ever embeds one query at a time - so
            a batch must not ask for "query". It is a set of passages being
            stored or looked up by content, which is the other mode.
            """
            texts = [str(t) for t in (input_data_list or []) if str(t).strip()]
            if not texts:
                return []
            vectors = await flat_memory.embed(texts, input_type="passage")
            if len(vectors) != len(texts):
                raise RuntimeError(
                    f"the embedder came back with {len(vectors)} of {len(texts)}")
            return [v[: self.config.embedding_dim] for v in vectors]

    # Graphiti's OpenAI-compatible clients read the key from the environment
    # as well as their config, and the embedder insists on it. This project
    # keeps one key - so it is put where this library looks, for the life of
    # the process, rather than a second account being opened.
    os.environ.setdefault("OPENAI_API_KEY", NVIDIA_API_KEY or "none")

    llm = OpenAIGenericClient(config=LLMConfig(
        api_key=NVIDIA_API_KEY or "none",
        model=os.getenv("GRAPH_LLM_MODEL", "stepfun-ai/step-5-preview"),
        small_model=os.getenv("GRAPH_SMALL_MODEL", "stepfun-ai/step-5-preview"),
        base_url=NVIDIA_API_URL,
    ))
    embedder = NvidiaEmbedder(config=OpenAIEmbedderConfig(
        api_key=NVIDIA_API_KEY or "none",
        embedding_model=os.getenv("GRAPH_EMBED_MODEL",
                                  "nvidia/nv-embedqa-e5-v5"),
        embedding_dim=int(os.getenv("GRAPH_EMBED_DIM", "1024")),
    ))
    return llm, embedder


async def graph():
    """The graph, built once, or None when it cannot be.

    A failure is remembered for five minutes rather than retried on every
    turn: a bot that rebuilds its memory layer on every message is slower
    than one that has none.
    """
    if _state["graph"] is not None:
        return _state["graph"]
    if time.time() - _state["failed_at"] < RETRY_AFTER:
        return None
    try:
        from graphiti_core import Graphiti
        from graphiti_core.driver.relate_driver import RelateDriver

        llm, embedder = _clients()
        driver = RelateDriver(GRAPH_PATH)
        built = Graphiti(graph_driver=driver, llm_client=llm,
                         embedder=embedder)
        await built.build_indices_and_constraints()
        _state["graph"] = built
        return built
    except Exception as exc:
        print(f"graph memory is not available ({str(exc)[:120]})")
        _state["failed_at"] = time.time()
        return None


def is_available() -> bool:
    """Is the graph memory switched on and built?

    The switch is the honest answer to "is this running": a module that has
    been installed is not a module that is working.
    """
    return _state["graph"] is not None


def enabled(scope: str) -> bool:
    """Should this scope be ingested and read from?

    A test room contributes nothing, exactly as in `scopes.scope_plan` - a
    graph built from a test's messages is a graph that remembers a test.
    """
    if not GRAPH_MEMORY:
        return False
    from scopes import is_test_scope

    return not is_test_scope(scope)


async def ingest(scope: str, who: str, text: str, when=None) -> bool:
    """Write one turn into the graph as an episode.

    `scope` is the group the fact belongs to - the room, or the person - so
    the graph's isolation is this project's isolation. `who` is carried in
    the episode body, because a fact about Jade learned from Damian is not
    the same fact about Jade learned from Jade, and the graph should be able
    to tell them apart.

    Returns whether it was written. An empty message is not an episode.
    """
    if not enabled(scope):
        return False
    body = (text or "").strip()
    if not body:
        return False

    async def _go():
        built = await graph()
        if built is None:
            return False
        from datetime import datetime, timezone

        try:
            await built.add_episode(
                name=f"{who} in {scope}",
                episode_body=f"{who}: {body}",
                source_description=str(scope),
                reference_time=datetime.fromtimestamp(
                    when if when else time.time(), tz=timezone.utc),
                group_id=_group(scope),
                custom_extraction_instructions=EXTRACTION_INSTRUCTIONS,
            )
        except Exception as exc:
            print(f"graph ingest failed for {scope}: {str(exc)[:120]}")
            _state["failed_at"] = time.time()
            return False
        _state["ingested"] += 1
        return True

    if GRAPH_ASYNC:
        try:
            import asyncio

            asyncio.create_task(_go())
            return True
        except RuntimeError:
            return await _go()
    return await _go()


async def recall(scope: str, query: str, limit: int = 6) -> list[str]:
    """What the graph knows about this room that bears on the query.

    A list of one-line facts, newest sense first - the shape the flat store
    already returns, so the two can be read the same way by the caller.

    The point of asking a graph rather than a vector store is the question
    "what is true *now*": an edge that was invalidated because something
    later contradicted it is not returned, and the fact that replaced it is.
    """
    if not enabled(scope):
        return []
    built = await graph()
    if built is None:
        return []

    try:
        edges = await built.search(query, group_ids=[_group(scope)],
                                   num_results=limit)
    except Exception as exc:
        print(f"graph recall failed for {scope}: {str(exc)[:120]}")
        _state["failed_at"] = time.time()
        return []

    _state["queries"] += 1
    out = []
    for edge in edges or []:
        fact = getattr(edge, "fact", None) or ""
        if not fact:
            continue
        # An edge that has been invalidated is not something to tell the
        # model is true now. It is kept in the graph - that is the whole
        # point of a validity window - it is just not current.
        if getattr(edge, "invalid_at", None) is not None:
            continue
        # And it is written the way the room writes people. The extraction
        # pulls names out of the message, so a message about Jade by her
        # Discord handle produces a fact saying `jade_m8` - which would be
        # handed straight to the prompt and reintroduce the exact defect
        # `handle_problem` refuses. Same repair, same reason.
        from proactive import _people_pairs, clean_subject, state_for
        out.append(clean_subject(str(fact).strip(),
                                 _people_pairs(state_for(scope))))
    return [f for f in out if f][:limit]


async def backfill(scope: str, limit: int = 0) -> int:
    """Rebuild this room's graph from the record that survives.

    The embedded driver keeps the graph in a file, and a file on a hosting
    platform's disk is not a durable thing - the live path is
    `/opt/render/project/src/.graph`, which is wiped on every deploy. So the
    graph is not where the room's memory lives; it is an *index over* the
    memory that lives in the room's own record.

    That is also the honest answer to the latency problem below: the graph
    does not need to be built one message at a time in the hot path, because
    it can be rebuilt from the durable store whenever it is lost. A lost
    graph is a rebuild, not a hole.

    `limit` is a bound on the work, and 0 means "the last few minutes" - a
    start-up rebuild that ingests everything would take hours at several
    LLM calls a message. Measured on this room at 282 seconds a message,
    so the old bound of 40 was three hours of standing LLM calls on
    every deploy. Five is about twenty-five minutes and recent enough
    to be useful; a positive number builds that many rows.
    for an explicit one-off rebuild.

    Returns how many rows went in.
    """
    if limit == 0:
        limit = int(os.getenv("GRAPH_BACKFILL_LIMIT", "5"))
    if not enabled(scope):
        return 0
    built = await graph()
    if built is None:
        return 0
    try:
        from storage import db_get_history_all
        import context

        rows = await db_get_history_all([scope])
    except Exception as exc:
        print(f"graph backfill could not read {scope}: {str(exc)[:100]}")
        return 0

    said = [r for r in (rows or [])
            if (r.get("content") or "").strip()
            and r.get("role") != "tool"][-limit:]
    said = context.strip_tool_rows(said)
    if not said:
        print(f"graph backfill: nothing in {scope} to rebuild from")
        return 0
    went = 0
    for row in said:
        text = (row.get("content") or "").strip()
        if not text:
            continue
        who = (row.get("name") or "the bot" if row.get("role") == "assistant"
               else row.get("name") or "someone")
        when = row.get("created_at")
        from datetime import datetime, timezone

        try:
            stamp = (datetime.fromisoformat(str(when)).timestamp()
                     if when else time.time())
        except Exception:
            stamp = time.time()
        try:
            await built.add_episode(
                name=str(who),
                episode_body=f"{who}: {text}",
                source_description=str(scope),
                reference_time=datetime.fromtimestamp(stamp, timezone.utc),
                group_id=_group(scope),
                custom_extraction_instructions=EXTRACTION_INSTRUCTIONS,
            )
            went += 1
        except Exception as exc:
            # One message that will not go in is not a reason to stop; the
            # rest of the room is still worth having.
            print(f"graph backfill: skipped one message ({str(exc)[:70]})")
            continue
    _state["ingested"] += went
    print(f"graph backfill: {went} of {len(said)} messages from {scope}")
    # And the whole thing goes into the changelog, because the room treats
    # that channel as the bot's brain and wants to watch it being built.
    if went:
        await publish(scope)
    return went


def status() -> dict:
    """What the graph has been doing, for the status page."""
    return {
        "on": GRAPH_MEMORY,
        "built": is_available(),
        "path": GRAPH_PATH,
        "ingested": _state["ingested"],
        "queries": _state["queries"],
    }


async def dump(scope: str) -> str:
    """The whole graph for this room, as something a person reads.

    Jade asked to see what is in the bot's brain. The first version was a
    developer's dump - `node -> node: fact`, four counts, an id in every
    line - and the second named two people's relationship as
    "connected by", which is how a database reads, not how a person reads.

    So it is this:

      - one line per fact, and the line is the sentence. The graph's job is
        to hold the fact; a reader does not need the join spelled out.
      - grouped under the person the fact is about, with the room's word for
        them - `em`, `anh` - because a handle in a sentence the bot says is
        the exact defect `handle_problem` refuses.
      - "right now" and "used to be true" as the two sections, since that
        split is the whole feature and it should be the first thing anybody
        sees.
      - a shape at the end, in a code block so it stays lined up in a chat
        window, for whoever reads a diagram faster than a list.
    """
    built = await graph()
    if built is None:
        return "the graph is not up"
    group = _group(scope)
    driver = built.driver
    try:
        nodes = await driver.entity_node_ops.get_by_group_ids(driver, [group])
        edges = await driver.entity_edge_ops.get_by_group_ids(driver, [group])
    except Exception as exc:
        return f"could not read the graph ({str(exc)[:100]})"

    from proactive import _people_pairs, clean_subject, state_for

    people = _people_pairs(state_for(scope))
    pairs = {name.lower(): term for name, term in people}

    def say(name: str) -> str:
        """A name the way the room writes it."""
        plain = str(name or "").strip()
        return pairs.get(plain.lower(), plain)

    by_uuid = {n.uuid: n.name for n in nodes or []}
    live = [e for e in edges or [] if getattr(e, "invalid_at", None) is None]
    dead = [e for e in edges or [] if getattr(e, "invalid_at", None) is not None]
    live.sort(key=lambda e: str(e.valid_at or ""))
    dead.sort(key=lambda e: str(e.valid_at or ""))

    lines = ["WHAT I KNOW ABOUT THIS ROOM", ""]

    if live:
        groups = {}
        for edge in live:
            who = say(by_uuid.get(edge.source_node_uuid, "?"))
            fact = clean_subject(str(getattr(edge, "fact", "") or ""), people)
            groups.setdefault(who, []).append((fact, by_uuid.get(
                edge.target_node_uuid, "?")))
        for who, facts in groups.items():
            lines.append(who)
            for fact, about in facts:
                other = say(about)
                if other and other.lower() not in fact.lower():
                    lines.append(f"  · {fact} ({other})")
                else:
                    lines.append(f"  · {fact}")
            lines.append("")
    else:
        lines.append("nothing yet")
        lines.append("")

    lines.append(f"right now: {len(live)} thing"
                 f"{'s' if len(live) != 1 else ''} I still believe")
    lines.append(f"used to be true: {len(dead)} thing"
                 f"{'s' if len(dead) != 1 else ''} I have changed my mind about")
    if dead:
        lines.append("")
        lines.append("things that used to be true:")
        for edge in dead:
            who = say(by_uuid.get(edge.source_node_uuid, "?"))
            fact = clean_subject(str(getattr(edge, "fact", "") or ""), people)
            when = str(getattr(edge, "invalid_at", "") or "")[:10]
            lines.append(f"  · {who}: {fact} — true until {when}")

    if edges:
        lines.append("")
        lines.append("the shape of it:")
        lines.append("```")
        for edge in edges:
            a = say(by_uuid.get(edge.source_node_uuid, "?"))
            b = say(by_uuid.get(edge.target_node_uuid, "?"))
            fact = clean_subject(str(getattr(edge, "fact", "") or ""), people)
            mark = "  (changed)" if edge.invalid_at is not None else ""
            lines.append(f"  {a} -- {fact} -- {b}{mark}")
        lines.append("```")
    return chr(10).join(lines)


CHANGELOG_CHANNEL = "1579723411557449778"


def _post_changelog(body: str) -> bool:
    """One message into the changelog, from the bot's own token.

    The same poster push.py uses: the token is read from the environment and
    never written anywhere, because a bot's token does not belong in a script
    that goes up to GitHub.
    """
    import urllib.request

    env = _read_env()
    token = env.get("DISCORD_TOKEN")
    if not token:
        return False
    payload = json.dumps({
        "content": body,
        "allowed_mentions": {"parse": []},
    }).encode()
    request = urllib.request.Request(
        f"https://discord.com/api/v10/channels/{CHANGELOG_CHANNEL}/messages",
        data=payload, method="POST",
        headers={"Authorization": f"Bot {token}",
                 "Content-Type": "application/json",
                 "User-Agent": "changelog/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as resp:
            return resp.status in (200, 201)
    except Exception:
        return False


def _read_env() -> dict:
    env = {}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return env
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                env[key] = value.strip().strip('"').strip("'")
    return env


async def publish(scope: str) -> bool:
    """Put the whole graph in the changelog.

    The room treats the changelog as the bot's brain, and wants to watch it
    being built - which is the right instinct: a graph you cannot see is a
    graph you cannot tell is broken. So every rebuild posts the whole thing.

    It is posted as a snapshot, in chunks, because a Discord message is two
    thousand characters and a graph that grows is not. The chunks are sent
    oldest-first with a gap, so the channel reads as one document rather
    than as a burst.
    """
    if not enabled(scope):
        return False
    text = await dump(scope)
    if text.startswith("(") or not text.strip():
        _post_changelog(f"graph {scope}: {text}")
        return False
    from proactive import _people_pairs, clean_subject, state_for

    text = clean_subject(text, _people_pairs(state_for(scope)))
    chunks = []
    while text:
        if len(text) <= 1900:
            chunks.append(text)
            break
        cut = text.rfind("", 0, 1900)
        cut = cut if cut > 400 else 1900
        chunks.append(text[:cut])
        text = text[cut:].lstrip("")
    for i, chunk in enumerate(chunks):
        head = f"graph {scope} ({i + 1}/{len(chunks)})" if len(chunks) > 1 else ""
        if not _post_changelog(head + chunk):
            return False
        await asyncio.sleep(1.5)
    print(f"graph: published {scope} to #changelog in {len(chunks)} messages")
    return True
