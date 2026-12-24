# Quantum Discord Bot

A Discord AI agent with code execution, web search, and persistent file storage.
Conversations are stored in Turso (a hosted libSQL/SQLite database) so the bot remembers you between sessions.

## Features

| Capability | Provider |
|---|---|
| LLM (primary) | NVIDIA NIM — `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| LLM (fallback) | Groq — `qwen/qwen3.8-27b` (used only if NVIDIA fails) |
| Math / science | WolframAlpha (derivatives, integrals, stats, conversions) |
| Code execution | Daytona sandbox (Python, JavaScript, TypeScript, Bash) |
| Web search | LangSearch (returns full page text, not just snippets) |
| History / facts | Turso (`conversation_history`, `user_facts`, `chat_mode`, `feedback`) |
| Long-term memory | Turso, embedded with NVIDIA `nvidia/nemotron-3.5-embed-1b` (cosine search in Python) |
| Math rendering | KaTeX + MathJax → PNG (via Node) |
| Diagrams | Excalidraw → PNG |
| Vision | Images attached to a message are read by the model |

The agent can call tools in a loop: it computes with WolframAlpha, runs code,
searches the web, verifies its own arithmetic, and reads/writes/edits files in
a sandboxed workspace before answering. Every reply ends with a small grey
footer naming the model and the tools that were used.

## Sourcing and verification

The bot is built to not answer from stale memory or from arithmetic it did in
its head.

**Always source.** Questions that could have a different answer today than last
year trigger a mandatory search — prices, financials, earnings, product
versions, who holds a role, anything "latest" or "current". The prompt requires
primary sources (filings, official announcements, the regulator) over coverage
of them, and dates every figure it quotes.

**Always recompute.** Derived numbers — growth rates, percentages, totals,
differences, ratios, sums — are never stated from the model's head. The
`verify_claims` tool recomputes the expression behind each figure with a
whitelisted AST evaluator and reports a pass/mismatch verdict, so the model
catches its own arithmetic errors before publishing them. If a source's printed
percentage disagrees with the recomputation, the bot trusts the recomputation
and flags the discrepancy.

```
verify_claims({"checks": [
  {"expression": "(127.6 - 90.2) / 90.2 * 100", "claimed": "41.5"}
]})
→ 1. OK  (127.6 - 90.2) / 90.2 * 100 = 41.4634 (claimed 41.5)
```

The evaluator only allows numbers, `+ - * / // % **`, parentheses, and
functions like `sqrt`/`log`/`abs` — no names, no attribute access, no calls
outside a whitelist.

## Two ways to run code

The bot can run code in two very different places, and they are not
interchangeable.

| | Daytona sandbox | Kaggle |
|---|---|---|
| Speed | **0.3s** warm, 2.9s cold | **~21s, every time** |
| Environment | a bare Python/Node/bash box | numpy, pandas, scikit-learn, scipy, PyTorch, and more |
| Compute | CPU | CPU (free, unlimited), **GPU** (~30h/week), **TPU** (20h/week) |
| Internet | no | yes |
| Data | none | **Kaggle's datasets mounted for you**, plus trained models |
| Shape | you call it, it runs, it returns | you push a script, Kaggle runs it as a batch session, you collect the logs |

The 21 seconds is not a tuning problem: Kaggle has no warm session to reuse,
so every run is a fresh batch job on shared workers. That is why the sandbox
is still the default for the `code` tool and Kaggle is the heavy-duty option.

### The Kaggle tools

| Tool | What it does |
|---|---|
| `kaggle_run` | Runs a whole Python script on Kaggle's compute. Mounts any Kaggle datasets you name, optionally on a GPU or TPU, and returns the script's stdout and the files it wrote. |
| `kaggle_datasets` | Searches Kaggle's public datasets - thousands of curated, free, ready-to-use data sets. |
| `kaggle_models` | Searches Kaggle's trained models, so you can run inference instead of training something. |

```python
kaggle_run({
  "code": "import pandas as pd\ndf = pd.read_csv('/kaggle/input/titanic/train.csv')\nprint(df.shape)",
  "datasets": ["heptapod/titanic"],
  "accelerator": ""
})
```

Datasets are mounted at `/kaggle/input/<ref>/`.

### What the backend does about the things that go wrong

Running a script on somebody else's cloud goes wrong in a small number of
predictable ways, and each one is handled rather than reported as a mystery:

| The problem | What happens now |
|---|---|
| The script imports a package and installs it ten lines further down | The packages the script installs are installed **before** the script runs, so importing at the top works. |
| The script imports a package and never installs it | The `ModuleNotFoundError` is read back, the package is installed (`sklearn` → `scikit-learn`, `cv2` → `opencv-python`, and so on), and the script is run again - once. |
| The script writes a file | The file is downloaded, kept for the next run, and **attached to the reply**. Any file type, not just images. |
| The script names a dataset `titanic` | The bare name is looked up and mounted by its real ref. If there is no such dataset, the run says so instead of coming up empty. |
| The GPU quota is used up | The run says so before the twenty seconds are spent, and names the CPU as the way through. |
| The script runs past the timeout | The kernel is deleted, so it does not hold its slot in the pool. |
| The kernel has no network | The run says the network was the problem, rather than showing a connection error as if it were the script's. |
| The credential is refused | The run stops in a second and says the token has to be re-issued - it is not the script's fault and retrying will not help. |

Write the files a script produces into `/kaggle/working` (a relative path is
fine). Files written anywhere else are not collected.

### Choosing the backend

`CODE_BACKEND` decides what the plain `code` tool does:

- `both` (the default) - the fast sandbox when `DAYTONA_API_KEY` is set, and
  Kaggle when it is not. Without a Daytona key the sandbox can only answer
  "not configured", so Kaggle takes the run instead: slower, but it works,
  and it has the network the sandbox does not have;
- `daytona` - always the sandbox, at ~0.3s a call;
- `kaggle` - always Kaggle, at ~21s a call, but with the full data-science
  environment and a GPU.

Setup: put a Kaggle API token (the new `KGAT_...` kind) in `KAGGLE_API_TOKEN`,
or the legacy `~/.kaggle/kaggle.json`. The account needs a verified phone
number before GPU access works.

The token needs permission to **run kernels**, not just to read datasets -
Kaggle answers those two questions separately, and a token with only the
second will read datasets happily and refuse every script. `!kaggle` in
Discord says which of the two it has.

## Diagrams

The bot can draw flowcharts, architecture sketches and concept maps, and send
them as images. It uses
[Excalidraw-Interface](https://pypi.org/project/Excalidraw-Interface/) to
build the sketch, which is then rendered to a PNG on Discord's dark background
and attached to the reply automatically.

The model only describes *what* the diagram says — the layout is computed from
each node's row and column, so it never has to work out coordinates:

```json
{
  "title": "Agent pipeline",
  "nodes": [
    {"id": "q", "text": "User question", "row": 0, "col": 0, "color": "blue"},
    {"id": "d", "text": "Needs current data?", "shape": "diamond", "row": 1, "col": 0},
    {"id": "s", "text": "web_search", "row": 2, "col": -1, "color": "violet"}
  ],
  "edges": [
    {"from": "q", "to": "d"},
    {"from": "d", "to": "s", "label": "yes"}
  ]
}
```

Shapes are `rectangle` (a step), `diamond` (a decision) and `ellipse` (a
start/end). Edges can carry a label, be dashed, or point both ways.

## Math rendering

Discord does not render LaTeX in chat, so the bot renders it for you:

| Input | Output |
|---|---|
| `$x^2$`, `$\alpha$`, `$\frac{1}{2}$` | Unicode text inline — `x²`, `α`, `1/2` |
| `$$...$$`, `\[...\]` | A rendered PNG attached next to the text it belongs to |

Display equations are typeset by **KaTeX** (which parses and validates the
LaTeX) and **MathJax** (which lays it out — `aligned`, `matrix`, `cases` and
friends all come out correctly), then rasterised to PNG on Discord's
dark-theme background (`#313338`) so they blend in rather than floating as a
white rectangle.

Environments are found whether or not they are wrapped in `$$...$$` or
`\[...\]`. Models routinely write a bare
```
\begin{aligned}
a &= b \\
c &= d
\end{aligned}
```
with no delimiters at all, and that used to be posted to Discord as raw
LaTeX. `aligned`, `align`, `align*`, `alignedat`, `gathered`, `split`,
`cases`, `eqnarray`, `multline`, `array` and the `matrix` family are all
handled. If KaTeX rejects an expression that MathJax understands
(`eqnarray`, `multline`, `align*`), MathJax gets the final say; if MathJax
reports an error too, the equation falls back to Unicode text instead of
being posted broken.

Images are interleaved with the text: an equation appears immediately after the
paragraph that introduces it, not piled up at the end. Each reply carries at
most 5 equation images; beyond that the remaining equations fall back to
Unicode text so a message never turns into an image dump.

Fenced code blocks are never touched — Python source containing `$` or
`\frac` is left exactly as written.

Requires Node.js plus `katex` and `mathjax-full` (see `render/`).

If those are missing the bot falls back to matplotlib's `mathtext`, which
handles simple expressions only. Its failure mode is silent — it accepts
commands it cannot typeset and draws the LaTeX *source* instead, so the
fallback refuses anything it cannot do properly:

- an environment (`\begin{aligned}`) — drawn as source;
- a newline in the expression — the whole expression is drawn as source;
- a `$` inside the expression — the `$$…$$` wrapper stops being maths;
- anything else mathtext rejects.

Those become readable Unicode text instead of a picture of code. The bot
prints `math renderer: KaTeX + MathJax` or `math renderer: matplotlib
fallback` when it starts, so it is always obvious which one is in use.

## Vision

Attach an image to a message and the bot looks at it. The attachment is
downloaded, turned into a data URL, and passed to the model as an image content
part alongside your text, so you can ask "what's wrong with this chart?" or
"summarise this screenshot" without leaving Discord.

Images are capped at 25 MB each (Discord's limit) and the total request stays
inside the model's context budget.

## Semantic memory

Two kinds of memory, working together:

- **Conversation history** — every exchange is stored in Supabase, so the bot
  remembers the thread of a conversation. `!remember` / `!recall` / `!forget`
  manage the small key–value fact list on top of that.
- **Long-term semantic memory** — durable facts are extracted from each
  exchange in the background, embedded, and stored as *atomic* memories (one
  self-contained sentence each). When you ask a question, the bot embeds the
  question and retrieves only the memories that are actually relevant, then
  injects them into the prompt.

Atomic memories beat one long summary: a question about SpaceX pulls the SpaceX
memory out of the noise instead of retrieving a blob that mentions it in
passing.

### How a memory is born

```
exchange ---> worth extracting? ---> extract (LLM) ---> embed ---> store
                   |
                   +--- no: stop (a greeting costs nothing)
```

Only exchanges that could hold a durable fact reach the extractor. A "hi",
an acknowledgement, or a one-word answer is skipped, so the background work
costs nothing on the vast majority of messages.

### How a memory is found

```
question ---> embed (cached) ---> cosine search ---> recency bias
                                              +--> revision rule
                                              +--> relevance floor
                                              +--> injected into the prompt
```

- **Recency** - the score blends similarity with how recent the memory is,
  so "I now work at X" (this morning) outranks "I worked at Y" (last year).
- **Revisions** - when two memories are about the same thing but say
  different things, only the newer one is kept. The comparison is between
  the memories themselves, not their scores against the question: measured
  on real memories, a revision pair sits at cosine similarity 0.83 while two
  unrelated facts sit at 0.63.
- **Relevance floor** - a memory that scores below 0.15 against the question
  is not injected. Measured over 15 real questions, correct matches scored
  0.33-0.68 while questions with no matching memory topped out at 0.14, so
  0.15 separates them cleanly and keeps irrelevant memories out of the
  prompt, where the model would treat them as fact.

### Versioning

Every row records which embedding model produced its vector, and its
dimension. Vectors from different models are not comparable, so retrieval
filters on the model - if `EMBED_MODEL` is ever changed, the old rows are
identified rather than silently mixed into the same vector space, and
`reembed_stale_memories()` puts them back into the new one.

Embeddings come from NVIDIA's API - `nvidia/nemotron-3.5-embed-1b`, 2048
dimensions. It was benchmarked against the other NVIDIA embedding models on
real memories from actual conversations: it matches the fastest model on
retrieval quality (R@1 0.933, MRR 0.943) and keeps a much better latency tail
than the 8B model, whose batch p90 was 30 seconds. Override with
`EMBED_MODEL` if you want to try another.

### Keeping it tidy

- Memories are upserted on `(user_id, content)`, so a fact learned twice is
  stored once.
- Retrieved memories are marked as used; the store is pruned to a cap
  (`MEMORY_CAP`, 2000 by default), dropping the least used and oldest first.
- `!forget <key>` deletes the key-value fact **and** any long-term memory
  that mentions it, so there is a way to get rid of something the bot
  remembers.
- Query embeddings are cached, so asking the same question twice only pays
  for the embedding once.

**Checking it works.** `verify_memory.py` does the whole round trip against
the live database — it checks the schema, stores a test memory, finds it again
by meaning (the query shares no words with it), confirms an unrelated question
does *not* match it, and cleans up:

```bash
python verify_memory.py
```

To see what the bot has remembered, look at the table in the Supabase
dashboard, or check the usage counters — `use_count` shows how many times a
memory has been retrieved, and `last_used_at` when it was last needed.

**One-time setup.** The memories table and its search function must exist
before memory works. Run [`supabase_memory.sql`](supabase_memory.sql) in the
Supabase SQL editor (Dashboard -> SQL Editor -> New query -> paste -> Run).
Until you do, the bot detects the missing table and runs without long-term
memory - no errors, it just does not remember anything across sessions. It
picks the table up on its own within 5 minutes of you running the SQL, no
restart needed. The bot prints `long-term memory: on` or `long-term memory:
OFF` when it starts, so you can tell which state you are in.

## Conversation history

The whole conversation is kept, not just the last few messages. Every turn is
stored in Supabase and pulled back on the next one, so the bot keeps the thread
of a long conversation instead of forgetting what it just said.

When the history outgrows the context budget, the oldest part is **summarised**
rather than dropped, and the summary is carried forward on later turns. The
summariser is told explicitly that it is reading a record of a past
conversation, not answering a question — otherwise it responds to the last
thing it read instead of summarising it.

The summary is incremental: the first time the history is too big it takes a
full pass, and after that only the messages that arrived since the last
summary are summarised and appended. That turns a 30-second step into a couple
of seconds, and it keeps the bot responsive once the conversation is long.

### The room keeps who said what

The room's record kept the words and threw the speaker away. Every row in a
shared channel was a `user` row, so the model read Jade's line and Damian's
line as the same person talking — and in a room with two people in it, that
is not a detail. It is why "what was she mad about?" could not be answered
from the room, and why the kinship terms were a guess: Jade is "em", Damian
is "anh", and a model that cannot tell the two lines apart cannot tell which
term belongs to whom.

The speaker's name now goes into the row with their message, and the prompt
puts it in front of what they said:

```
jade_m8: e noi vai cai a nghe toi cung hang nhip vay
Lain: Ddcmmmm
```

The bot's own lines stay unmarked, so the model can tell who is talking and
who is speaking. In a private chat the name is left off: the system prompt
already says who the bot is talking to, and repeating it on every line of
somebody's own history is noise.

### A tool call is checked against what it takes

Neuro-sama's API has this as its central safety property: the game
registers an action with a JSON schema, and the call is the game's job to
validate — *"you are responsible for validating the JSON and returning an
unsuccessful action result if it is invalid"*, which makes the whole
action retry.

The bot carried every tool's schema and used none of them. A payload that
was not an object became an empty dict, a missing field stayed missing, a
wrong type stayed wrong — and the tool then ran with what it could
salvage, which is how a search for nothing becomes a confident answer
about nothing.

`validate_args` reads the shipped tool table and checks the call against
what that tool says it takes: required fields, types, enums. What was
wrong is named — `web_search was called wrong: 'query' is missing. Call it
again…` — and it goes back **beside** the result, not instead of it, so the
arguments still run and the model can correct on the next step. That is
the retry, done as a message rather than as an exception.

### Answering a follow-up, without waiting to be called

Jade's complaint: *"i have to call lainnnn for it to answer."* Measured over
the whole room — **122 questions asked without naming the bot, and 75 of
them never answered.** Some were rightly ignored ("=))))???", "???"), but
among the unanswered were "How about convex functions", asked immediately
after the bot had explained stochastic processes at length.

That is not a judgement, so it stopped being the model's. If the bot has
spoken in this room within the last twenty-five minutes and the next message
has a question or a request in it, the thread is with the bot and it is
answered — structurally, in `presence.decide()`.

The gate is what keeps this from being the "stop ur gibberish" complaint
again, and it was measured in both directions:

| the message, with the bot having just spoken | before | now |
|---|---|---|
| `How about convex functions` | quiet | **answer** |
| `What is cathode and anode, whats the difference` | quiet | **answer** |
| `Why trump got a good negotiation` | quiet | **answer** |
| `=))))???`, `Lol`, `=)))))))))))))`, `ukm`, `ok`, `yes` | quiet | **quiet** |
| the same question after an hour of quiet | quiet | quiet (a new conversation) |

And the note the deciding model reads was reordered at the same time: a
question with an answer in it now comes *first* in what counts as "for
Lain", with the room's own missed questions as the examples, because a bare
maths question was reading as "about the room in general". That moved 3 of
the 5 measured misses to answered, with every reaction still quiet.

### The news was the escape hatch, and that is why it did not feel like her

Read off the live room: **89 unprompted lines in a day and a half, 57 of
them describing a news event and 5 naming a person.** The room's "U YAPPIN
ALOT" is in the log with it. Nearly every line had the same shape — a
headline with a judgement bolted on the end, nobody addressed: *"the ceo
quit and they're already cutting 400 people, that's brutal"*.

The cause was a sentence in the decision prompt, and it was mine. When a
subject had been used and the model was told to move on, the prompt offered
its escape hatch as *"...or say something about today's news instead."* So
every repeat was answered with the feed, and when the feed ran out the bot
repeated the feed.

The prompt now sends it the other way: move on to **something about one of
them** — what they are doing, what they said earlier, something odd to ask
them — and the news is the last resort, said only when it connects to what
somebody is dealing with, and then the line is about *them* and the thing
rather than the headline. `"X happened, that's wild"` is named for what it
is: a caption, not a remark.

Three deterministic checks were tried against the room's own 89 lines and
measured before being dropped, which is worth recording rather than
forgetting:

| the check | what it did |
|---|---|
| the closing-evaluation-clause regex | caught 1 of 5 captions |
| no person in the line, and no question | refused 55 of 89, but the survivors were still captions with a generic "your" |
| a remark about a third party | touched 2 of 50 |

A caption is a *genre*, not a grammar — which is why the regex could not
recognise it and the model can. The leaky regex was removed rather than
shipped: a rule that fires on one line in five is worse than no rule,
because it looks like protection.

### Answering a follow-up: 31 questions that were never answered

The follow-up rule was measured on 50 labelled messages at **9 right, 0
wrong**. Replayed over the whole room — **125 questions asked without
naming the bot** — the rule answers **76 of them, and 31 of those 76 were
never answered before.**

The four misfires the first draft of the replay reported were the probe's
own metric being wrong, not the rule: it called *the rule saying quiet
while the log answered it* a misfire, but the rule is one path of four and
the scanner and the deciding model still run after it. What matters is
the other direction — the rule answering something the log shows was never
answered — and that number is 31. Corrected, the misfires are 0.

The 49 it leaves alone are, reading them back, mostly right: `=))))???`,
`???`, `??`, `Ko sao ca`, `Whats this kind of question?`, and `i know how
to read lol` are reactions and remarks to each other, not questions to the
bot.

### What the research says about when to speak, and what we changed

Two literatures were read for this, and they converge on one diagnosis.

**Turn-taking** — *Evaluating LLMs Abilities for Addressee, Turn-change, and
Next Speaker Prediction in Meetings* (Fukuda et al., 2026, arXiv 2606.17542),
AMI meetings, four speakers:

| | addressee Acc | turn-change Acc | next-speaker F1 |
|---|---|---|---|
| human | 66.6 | 75.0 | 60.1 |
| text LLM (Qwen3-14B) | 51.5 | 67.4 | **69.4** |
| MM-LLM (Gemini 2.5 Pro) | 61.4 | 69.8 | 57.7 |

The ablations are the part that matters here. **Removing conversational
context** costs 23 points of addressee accuracy and **32 points of
next-speaker F1** (57.7 → 25.7) — the single biggest lever in the paper, and
the reason the whole-room read is not a nicety. **Turning reasoning off**
costs 10 (57.7 → 48.1). Adding gaze/FOA gains 5, and audio-visual input does
not beat text at all. Addressee annotation agreement between humans is
α ≈ 0.45–0.56 — the task is *inherently ambiguous*, which is why part of our
labelled error is irreducible rather than a bug.

**Proactivity** — *Proactive Conversational Agents with Inner Thoughts* (Liu
et al., 2024, arXiv 2501.00383). The number that reframes the whole problem:

| GPT-4o next-speaker prediction | accuracy |
|---|---|
| overall | 43.5% |
| **turn-allocation** (a cue: a name, a question, a reply) | **69.7%** |
| **self-selection** (a bare remark in a busy room) | **12.1%** |

And in the corpus they measured, **95% of utterances are self-selection.**
So the model is nearly right on the 5% our deterministic paths handle (names,
replies, the follow-up rule) and near chance on the 95% — which is exactly the
shape of Jade's complaint: she had to call *lainnnn* to be answered. Their
thesis is that next-speaker prediction is the wrong instrument for open turns,
and their answer is **Inner Thoughts**: form candidate thoughts, score each on
*intrinsic motivation*, and speak the highest one that clears a threshold.

They measured the motivations by how often people reported them before
speaking: **relevance (77), information gap (33), balance (33), coherence (30),
dynamics (30), expected impact (23), urgency (14), originality (16)** — and the
five levels of how strongly, from *"would not say it even if asked directly"*
to *"would interrupt to say it"*.

**What that changed.** The moment decision — whether to start something nobody
asked for — was a single binary. It now carries a score and a reason, and the
floor is the paper's *High* (4), because the reason this room needed a floor is
in its own log: `U YAPPIN ALOT` next to 89 unprompted lines in a day. The
answer form gained two parts:

```
SPEAK join | em's exam on Friday | - | 5 | urgency
SPEAK follow_up | the bank | bank history | 4 | information gap
SPEAK join | a thought | - | 2 | dynamics      -> QUIET, below the floor
```

The old two-part form still reads, with a neutral score — a form that stopped
working would be worse than one that lost its reason. Every dropped line now
names its score and its motivation, the same way a refused line names its
violation, which is what made yesterday's silence debuggable in one paragraph.

**What the research says we should *not* do:** voice chat is the blocked
feature, and the turn-taking paper's own ablation is that audio-visual input
does not beat text on any of the three tasks. If voice is wanted it is for the
room, not for the decision.

### And the reads list was remembered on only one of the two paths

On the eighth, the live room showed **fifteen `proactive_read` rows of the
same subject inside a quarter of an hour** — and the previous day's fix, which
made the list survive a deploy, had already shipped. Both were true at once:
the persistence worked, and the list stayed empty.

The cause was narrower than the symptom. `remember_read` was called on the
silent-read branch — the path the feature was invented for — and on nothing
else. Fifteen of fifteen of those lookups came down the *other* path, the one
that arrives with a line rather than on its own. So a lookup that comes with a
line was still a lookup, and the next decision was never told.

Now every lookup that keeps what it read is remembered, and there is a test
that counts them: two call sites, two `remember_read` calls, and the read is
only remembered when there was something to read.

This is the fourth time this week that the bug was not the rule but the
wiring — the handle check nobody handed the subject, the repeat check nobody
gave whole lines, the reads list nobody stored, and now the reads list nobody
called on half its paths.

### Being told and doing it anyway

The reads list was handed over to the moment decision on the eighth. The
list held the previous read. The prompt named it at the model — and the
model read the same page **four more times inside a quarter of an hour**,
which the live room's own record shows.

That is the same failure the daughter-register rules had: a rule in a prompt
is a request, and a request that has failed twice stops being one. So
`_same_read` exists now, and it is wired into the decision rather than
trusted:

```
proactive: 'what does cailon mean' was already read here
           - looking for something else
```

It refuses a read it has already done, asks once more, and stays quiet if it
comes back the same. Spelling drift counts — the room wrote *"cailonma
meaning"* and then *"what does cailon mean"*, with not one word in common —
so a word matches when one is the start of the other, and a short prefix
does not, because `ai` and `aiviz` are different things and a check that
called them the same would refuse every lookup about anything.

And the harness had the same bug in a smaller way: a test appended after
`asyncio.run(main())` ran after `main()` had already called `sys.exit`, so
its failure could not be seen by `run_all`. That is how a FAIL sat inside a
green suite. Both tests are called from `main()` now.

### And the changelog is where the bot's brain gets published

The room treats the changelog as the bot's brain, and wants to watch it
being built — which is the right instinct, because a graph you cannot look
at is a graph you cannot tell is broken.

So every rebuild publishes the whole graph to `#changelog`: every entity,
every fact held about it, and the column that is the whole feature —

```
GRAPH channel:1569657875368902666

entities: 2   facts: 1   still true: 1   superseded: 0

entities:
  · jade_m8

what is true now:
  · jade_m8 → statistics exam: jade_m8 wants to take a break from statistics exam
```

`invalid_at` is when a fact stopped being true, and it is not a deletion:
the graph keeps it, which is how it answers *what is true now* and *what was
true then* from the same store. The dump prints both sections, so the split
is visible rather than implied.

It goes into the changelog rather than into a log file because the room
asked for it, and it is chunked because a Discord message is two thousand
characters and a graph that grows is not.

### The changelog goes in the room, and it says what changed

A push is invisible from the inside. The bot starts answering a kind of
question it used to ignore, or stops repeating a story, and nothing in the
transcript says which deploy it was — so the room infers that the bot
mysteriously improved, which is a worse thing for it to believe than the
truth.

`push.py` now posts to **#changelog** after every push, from the bot's own
token read out of `.env` (nothing is hardcoded, and the script is in the
repository). What it posts is **the change, not the diff** — a list of files
is a table of contents for a repository nobody in the room has open:

```
**503576f** — the bot now answers a follow-up in a thread it is already in:
31 questions the room asked without calling it by name were never answered,
and now are. a shout with a drawn-out vowel ("laiinn") counts as its name.
```

The prose is supplied at the push with `--what`, and falls back to the commit
subject when it is left out, so a push always says something. A changelog that
cannot be posted is a warning rather than a failure — the push has already
happened, and failing it then would leave the repository and the channel
disagreeing about which is true.

### And the decider is the capable model, because the cheap one cannot answer

The question was asked directly: is step-5 better than Nemotron for this
decision? Measured, at the budget the decision actually runs at (120 tokens),
on the room's own contexts:

| model | time | answer |
|---|---|---|
| `nemotron-3.5-bolt-e4b` | 2.4s | `SPEAK curious | initiating contact | ... | 3 | exploration` — **malformed** |
| `nemotron-3.5-super-vl-120b` | 0.4s | `QUIET The room is quiet and I am not answering...` — **usable** |
| `stepfun-ai/step-5-preview` | 12.1s | `''` — **empty** |

So the answer is no, and for a reason that is not about quality. **Step-5 is a
reasoning model**: at 120 tokens it spends the whole budget reasoning and emits
nothing at all — 12 seconds for an empty string. Given 3,000 tokens it answers
well, but in 118 seconds, which is a minute and a half of a live room's life
per decision on a once-a-minute tick. It cannot be the decider.

And Bolt, which used to be first on the theory that the judgement is simple,
answered with malformed output twice on the room's own contexts — `SPEAK 3 | ...`
with the *score* where the kind belongs, `SPEAK dynamics | ...` with a motivation
word as the kind. The parser rejected both, so every tick paid for a call that
could not be used.

So `MOMENT_MODELS` is now `(super-VL, bolt)`: the capable model decides, and a
malformed or empty answer falls through to the next model as the failure it is,
rather than being taken as an opinion. Replayed on the room as it stood:

```
the sixth   super-vl 1.0s  QUIET "the room has already heard my last two lines..."
the seventh super-vl 1.0s  SPEAK follow_up | jade's lithromantic question | 4
the eighth  super-vl 0.6s  SPEAK follow_up | jade's "cailonma" | cailonma meaning
```

Three days of silence became two of three days speaking, from one well-formed
call each.

### Background jobs wait for a quiet room, and yield when it comes back

The room asked for it plainly: *when somebody asks, stop other tasks and
just focus on the conversation; after everyone is done and no one talking for
an hour, start the background job.*

`start_agent_task()` now has a gate before anything is created — it reads the
room's own record of when a person last spoke, and refuses with a reason if
it is inside an hour:

```
Background job not started - somebody spoke 10 minutes ago - a background
job waits for 60 minutes of quiet first. The room is talking, so I am
staying in the conversation instead of running a background agent.
```

And a job already running passes `should_stop` to the agent loop, so when the
room addresses the bot the job is **abandoned** rather than competing for
attention — the same shape as the answering path's interruption levels.

### And the login itself could hang forever, which nothing caught

After the last deploy the process came up, Flask answered `/health` with
`not connected`, and the room sat for an hour. `/health` said
`login_tries: 0`, no downtime report, `on_ready` never called — so the login
had *neither succeeded nor failed*. Reading discord.py's
`HTTPClient.static_login` explains it: the `aiohttp.ClientSession` is
constructed with **no `ClientTimeout`**, so that one request can hang
indefinitely.

So the login is now wrapped in `wait_for(..., 90)` — a hung login looks like
a failed one, which means the backoff, the teardown and the changelog report
all work — and the watchdog now also covers *"login never completed"*, which
restarts the process after fifteen minutes rather than letting it sit there.
`/health` returns 503 when Discord is not connected, so Render and the room
both see the truth instead of a green page over a silent bot.

### The graph is on by default, because "on unless asked" was never a default

The status page read `{'on': False}` while `render.yaml` said
`GRAPH_MEMORY=1`. A blueprint env value only reaches a service when Render
re-syncs the service definition, not on a plain git-push deploy — so the flag
never arrived, exactly like the Kaggle token. A switch that needs a dashboard
click nobody was told about is not a default, so the default is on and the
switch is now the opt-out.

Backfill also moved off the ready path into a background thread and is
bounded (default 40 rows): an inline rebuild would hold `on_ready` — the
thing that tells Render the bot is alive — hostage for hours, because
ingestion costs several LLM calls per message. The graph file is on the
platform's ephemeral disk, which is fine because `conversation_history` in
Supabase is the durable record: a lost graph is a rebuild, not a hole.

### The bot stopped answering because Discord banned the login

Render's log made it plain:

```
discord.errors.HTTPException: 429 Too Many Requests (error code: 0):
You are being blocked from accessing our API temporarily due to exceeding
global rate limits.
```

The failure was at `bot.run()`, before `on_ready` — so the bot never came
online. Worse, the process died, Render restarted it, the restart logged in
again, and that login got another 429. Each restart made the ban longer.

The first fix was wrong. It retried `bot.run()` in a loop, but discord.py
cannot run the same client twice after a failed login — the client keeps
state from the attempt, so the loop waited, called `run()` again, and never
actually came online. Reading `Client.start()` settled it: it is only
`login()` then `connect()`. The retry now belongs at `login()`, which has no
state to clean up when it fails; `connect()` runs once after it succeeds.

429, 5xx and connection failures are retried with a growing backoff capped
at fifteen minutes, respecting `Retry-After` when Discord sends it. A 401
or 403 is a bad token and is never retried. The Flask page stays alive, so
Render does not see a dead service and does not start another restart, and
the status page now shows how many login attempts there have been and the
last error — the room was silent for hours with nothing to read.

The 429 is on Render's shared egress IP, not the token: the same token logs
in fine from this machine. Waiting is the only lever code has; a dedicated
IP is the infrastructure answer.

### Kaggle is the fallback, not the default

The code tool is now named the default in its own description, and
`kaggle_run` is described as the thing to reach for *only* when the sandbox
cannot do the job — a GPU, a Kaggle dataset, or a long training run. Kaggle
was being suggested as the first stop for heavy work, and its token can be
refused for kernels independently of the bot; a fallback should not be the
thing the model tries first.

### Stage 1 of the algorithm: a reaction is not a turn

The flowchart the room drew starts with *"Is it for Lain?"* — and the bot
had no **no** branch. Every message that was not a mention, a reply, a name
or a follow-up went straight to the model, so a bare `yes` or `=)))` could
be answered as if somebody had asked for advice. A consultant waits for a
question; a daughter does not answer `:>` as though she had been addressed.

`algorithm.py` is the flowchart in code now, with named stages:

```
message -> (1) for Lain? -- no -> quiet, update state
                 |
            (2) addressed or a thread?
                 |
            (3) brief or thorough? -> aside | question | deep
                 |
            (4) trigger or task?
                 |
            (5) topic new but connected? -> ask a question
                 |
            (6) final call -> speak | wait | quiet -> update state
```

Stage 1 runs in `presence.decide()` before the scanner. It is deliberately
narrow — only a face, a bare emoji, or a message made entirely of
acknowledgements (`yes`, `ok`, `lol`, `vâng`, `dạ`, `ừ`) — because a rule
that swallowed real questions would be worse than one that let a `yes`
through. A `?` or any other word sends it to the scanner.

The daughter register is not a stage: it is how *every* stage is written.

### Kaggle: the token was the problem, not the code

For a week the bot reported `authenticated: True` but `kernels_allowed:
False` — every kernel endpoint answered 401 while datasets worked. Probing
each endpoint separately confirmed it:

```
datasets:     OK (11)
kernels_list: FAILED 401
quota_view:   FAILED 401
```

A new token was supplied and put in `.env` (never in source, never pushed —
`.gitignore` and `push.py` both exclude it). All three checks now pass and
`kaggle_status()` reports `kernels_allowed: True`. **Render still has the old
token** because `KAGGLE_API_TOKEN` is `sync: false` in `render.yaml`, so its
value lives in the dashboard and cannot be changed from here. The one manual
step is to set `KAGGLE_API_TOKEN` to the new value in Render → Environment.

### Models are chosen by number, from what is live

`!model` used to know seven names written into `config.py`. NVIDIA's
endpoint now serves thirty-three models and the useful set changes, so a room
could not choose `kimi-k3.1-pro` or `glm-5.3-flash` without a code change.

`models.py` is the registry now. It reads `/v1/models`, drops embedders and
guards and detectors, caches the list for three minutes, and falls back to
the old static names when the catalogue is down. `!model list` shows the
live chat models **numbered**, and `!model 1` through `!model 17` pick from
that list. Names still work (`super`, `bolt`, `kimi`, `glm`, `ultra`), as do
full ids, but the number is what the room asked for — no names to remember
or typo.

`provider_for_model()` used to return None for anything outside six known
ids, so a chosen model could be *stored* but never actually lead the chain.
Any model in the live catalogue now gets a NVIDIA chain entry.

```
!model 1  -> nvidia/nemotron-3.5-super-vl-120b-a12b -> chain [super, minimax]
!model 4  -> stepfun-ai/step-5-preview               -> chain [step5, super]
!model 99 -> (refused, points at !model list)
```

### Two real bugs, and one idea measured and left out

The room's questions on the fourteenth got no answers. Two causes, both
verified against the live endpoints:

**The scanner model was DEGRADED.** Every scan to `nemotron-3.5-bolt-e4b`
came back HTTP 400 — *"Function id ... DEGRADED function cannot be invoked"* —
so each message paid for a failed call before falling through. Super-VL is now
first in the scanner chain and Bolt is the fallback.

**Step-5 wrote tool calls as prose.** Asked *"Khế ước xã hội tiếng anh là gì"*,
it accepted the `tools` contract and then answered with
`<tool_call><function=web_search>...` as text. The stream had no real tool
calls, so the loop took that for the final answer, and the room saw nothing.
It is detected now, and the next model in the chain answers — the same
question got a one-line answer from Super in the same probe.

**The typed decider was tried and left out.** A small `decider.py` was wired
in using NVIDIA's `/v1/decisions` endpoint with `noul`/`choice`/`score`
questions — typed probabilities, one output token, no format to get wrong.
On the room's own labelled messages it scored 15/20, and adding embedding-
retrieved memories made that 14/19. The recent messages were already in the
state; the memories were near in meaning but not in the conversation, and
they lowered P(for bot) on real questions. The module stays in the tree as a
finished option, the old scanner stays in the answering path because it
measured better, and the history flag defaults off.

### It talks

```
this hour: 1
last decision (17:59:37): said - if i ever get breached i hope they only take my lob u texts
```

An unprompted line, in the room's own register, about the room's own typo —
which is what this part of the bot is for.

The full chain of causes, in the order they were found, and none of them
visible until the previous one was fixed:

| # | what was wrong | what it cost |
|---|---|---|
| 1 | the score floor was 4, and this room's register scores 2 | every decision refused, logged as "nothing worth saying" |
| 2 | the log recorded every refusal the same way | a mute switch indistinguishable from an empty room |
| 3 | the cheap model decided, and emits malformed output | the capable model was never asked |
| 4 | the overlap check scored 83% for a real line and 83% for a canned echo | every line refused, with no signal in the metric |
| 5 | nothing had a timeout | the tick hung for forty minutes |
| 6 | `_tick_channel` swallowed its own exceptions | no error on the page, no decision in the log |
| 7 | `said_before` was pairs to one reader and strings to the other | `'tuple' object has no attribute 'lower'`, every other tick |
| 8 | the examples were four sentences of one shape | the model echoed them, so `check_line` refused its own output |

The pattern across all eight, and it is the same one this project has now hit
four times in a week: **a check that exists but is never handed its input, or
is handed the wrong shape.** Each one was invisible because the thing it broke
was the bot's quietest function, and a bot that says nothing looks exactly like
a bot with nothing to say.

What made the difference was not a better fix but better instrumentation —
the decision log naming its reason, and the tick's errors on the status page.
Six of the eight were already obvious in the code; nobody could see them
because every failure was being recorded as an absence.

### And a tuple was reaching a word-check every other tick

The errors were finally visible, and the status page said:

```
last tick error: 1569657875368902666: 'tuple' object has no attribute 'lower'
```

Every other tick. The repeat check was being handed `("the bot", "the line")`
pairs — which is what `_said_before` returns — and `_words()` calls
`.lower()` on a string. So the check died on a pair, and the line fell through
as a repeat.

The cause was a shape disagreement nobody owned: `repeats()` reads `who` from a
pair, `_same_remark()` reads a bare string, and the no-caller path produced the
latter while the real caller produced the former. Both readers were right and
neither was served by guessing. So `speak_once` now normalises to one shape —
pairs, with her own lines held separately for the self-check — and `repeats()`
takes either shape rather than dying on the one it was not thinking of.

And the end-to-end replay, with the real room and the real state:

```
proactive: said something in channel:1569657875368902666:
           lob instead of love, classic typo energy
```

### And the line writer was echoing the prompt's own examples

Once the tick could be trusted again, the decision log went quiet and finally
said what it had been doing all along:

```
dropped - 'okay but who is paying for all those servers lol'
          was refused (it is one of the example lines, word for word)
```

The bot was writing lines and losing them to the example check. Four English
examples, all of them complete sentences with the same shape, and the
"this is the tone, not the words to reuse" framing was a request the model did
not keep — exactly the failure the register rules had.

Anthropic's guidance on this is the same thing from the other side: a list of
near-identical shapes is a laundry list, and a model does what a list tells it.
So the examples are now **fragments** with different shapes, and fewer of them —
`who is paying for all those servers lol`, `emotional damage aside`, `e you did
the whole thing in one night?`. A fragment shows the register without being a
sentence to copy out, and the echoed line is now sayable because the example it
echoed no longer exists as a whole line.

And the tick's own error handler was swallowing every exception it caught, so a
room that stopped being spoken to had no error on the page and no decision in
the log. Both of those are now recorded where a person can see them, along with
the last good tick.

### And nothing had a timeout, so the tick could hang for forty minutes

The decision log was honest, the tick reported no error, and the bot still
said nothing for forty minutes. Both of those were true at once, which was the
clue: the tick was not failing, it was *waiting*.

`config.nvidia_client` was built with no timeout and the SDK's default
`max_retries` of two. The OpenAI SDK's default timeout is ten minutes, so one
hung call can hold for thirty — inside the one function that decides whether
this room is ever spoken to, on a loop whose every other iteration correctly
returns *"the bot is busy"*.

So:

| | |
|---|---|
| every NVIDIA call | a 90-second ceiling, one retry |
| the whole moment decision | a 180-second ceiling, after which the tick logs it and moves on |

The second is the one that matters, because it does not depend on the library
being well behaved: a room can never be held hostage by a model call, whatever
that call is doing. A decision that times out is logged on the status page
rather than hidden, and the tick goes round again.

### And the last gate was measuring something with no signal in it

The tick was working, the gate was open, and the decision log — once it was
made honest — said:

```
dropped - "wait they actually told ai labs to pause encryption research?
          that's wild" was refused (it is an example line with the subject
          swapped out), and there was nothing else
```

The bot was writing lines and losing them all to `check_line`. The example
check meant to catch a model reaching for a prompt example and swapping the
noun compared *every word*, so what it actually matched was the sentence's
furniture. Measured:

| line | shares with `"wait, they actually shipped that? that's wild"` |
|---|---|
| *"ai labs pausing encryption research"* — a real line | **83%** |
| *"wait, they actually released that?"* — a canned echo | **83%** |

83% and 83%. A metric that scores the thing it is meant to catch and the thing
it is meant to let through at exactly the same number has no signal in it, and
a check with no signal can only ever refuse a good line. The bot could only
ever write sentences whose shape no example had ever used.

The word-for-word check stays, because it is exact and cannot be fooled by
shape. The overlap check is gone.

And the tick's own errors are on the status page now. The tick is the part of
the bot that usually does nothing, so a failure in it has never announced
itself — a room that stopped being spoken to looks exactly like a room with
nothing to say in it, which is how this whole chain of causes stayed buried.

### The score floor was a mute switch, and the log hid it

The room went quiet *again* after the decision fix, and this time the cause
was mine. The moment decision now carries a score — how strongly the bot wants
to say a thing, on the paper's five levels — and the floor was set to **4**,
the paper's "High", because the room had said `U YAPPING ALOT` at 89 unprompted
lines in a day.

But this room's register is affection and teasing. The model scores a thought
about `"I lob u"` as a **2** — *"only if there is a long silence and nobody else
seems to be taking the turn"* — which is a fair description of the room the bot
sits in. So every gate opened, every decision was scored below the floor, and
every one was logged as:

```
QUIET - nothing worth saying
```

which is indistinguishable from a room with nothing to say. That is how a floor
I shipped stayed wrong for days with a green test suite and no complaint to
read. The replay that found it is the one that finally passed the *whole*
`speak_once` path rather than `decide_moment` alone:

```
proactive: the moment was scored 2 (dynamics), and the floor is 4 - keeping quiet
```

Two changes:

**The floor is 3** — the paper's *Neutral*, fine either way. The flood the
floor was installed to prevent is held back by the checks that actually caught
it, all of them deterministic and measured: the subject rest, the repeat window
spanning conversations, and the reads list.

**The log says why.** The decision now returns its score, and a quiet room is
recorded as `QUIET - the moment was scored 2 (dynamics), and the floor is 3`.
A refusal with a reason can be argued with; a refusal that looks like an absence
cannot.

And the replay, end to end:

```
proactive: said something in channel:1569657875368902666:
           i still can't get over the lob u typo, that's actually peak
```

### Why the room had no unprompted lines for three days

The room was busy on the sixth and the seventh — 81 and 41 human messages —
and the bot's last unprompted line was the fifth. The gate was passing
(lookups were still happening), the decision log said `QUIET - nothing worth
saying`, and the reason was not where it looked.

**The cheap model's QUIET was the verdict.** The moment-decision chain runs
`(BOLT_MODEL, NVIDIA_MODEL)` — cheap first, as it should — but a `QUIET` from
*any* model in it returned immediately. So the capable model in this project
never got to weigh in, and the room's silence was one small model's reading of
a thirty-message window of `:>>>`. Replayed against the room as it stood on the
sixth:

```
nemotron-3.5-bolt-e4b      'QUIET genuinely nothing to connect to'
```

and the strong model was never asked. The answering path already has the right
shape — the scanner says quiet and the deciding model still weighs in — and the
asymmetry here is the same: a wrong QUIET costs the room days, a wrong SPEAK
costs one line that the motivation floor and the repeat checks both see. So the
last model's QUIET is final, and an earlier one is an opinion.

**And a sentence of mine was doing damage.** The reads instruction said *"if
the only thing left to read is something you have already read, say QUIET"* — a
rule about not reading the same page twice, which was being read as a rule about
not speaking at all. It now says the opposite: you already know it, so talk about
it without looking it up again.

| | before | after |
|---|---|---|
| the sixth, replayed | QUIET, cheap model only | asked of the strong model |
| the seventh, replayed | QUIET | **SPEAK follow_up \| jade's lithromantic question** |
| the reads rule | "say QUIET" if it is already read | "talk about it without looking it up again" |

The seventh coming back to life is the evidence that matters: the room asked a
real question, the moment decision had nothing to say about it for two days, and
now it does.

### The room's memory is a graph now, not a list

Graphiti (getzep/graphiti) is wired in, behind a switch that is on in
production and off in tests. The short account of what it buys us, because
it is not obvious from the outside.

**What the flat store could not do.** `memories` rows carry no relationships
and no time. "jade feels very tired today" is a row, and six weeks later it
is the same row asserting itself, because nothing ever invalidated it. The
tell was in the live database: the same fact stored up to three times, once
per scope, because there was no relationship to hold it together - so each
scope kept its own copy.

Graphiti holds a fact as an edge with a **validity window** and an
**episode** it came from. When what is true changes, the old edge is
invalidated rather than deleted, so a query can ask what is true *now* and
get a different answer from what was true in November - and every edge
traces back to the message it came from.

**How it is wired.**

| | |
|---|---|
| driver | embedded Relate, a file on disk - no graph server to run |
| LLM | `stepfun-ai/step-5-preview`, this project's NVIDIA endpoint |
| embedder | this project's own `memory.embed`, not Graphiti's |
| switch | `GRAPH_MEMORY`, on in production, off in tests |
| scope | `group_id`, mapped reversibly because ours have colons |

Three integration bugs were found and fixed by running it, not by reading it:

1. **`group_id` rejected every message.** Ours is `channel:1569...` with a
   colon; Graphiti allows only alphanumerics, dashes and underscores. The
   mapping is reversible, so a fact found in the graph can still be
   attributed to its scope.
2. **The embedder answered HTTP 410.** Graphiti's OpenAI-compatible client
   posts a plain `input`/`model` body; this account wants `input_type` and
   `truncate`. So the embedder is this project's own `memory.embed` wrapped
   in the interface Graphiti expects - the same model the flat store ranks
   with, so both layers agree on which words are near each other.
3. **`create_batch` silently returned one vector for N.** `memory.embed`
   shortcuts the query case to the first text, because the flat store only
   ever embeds one query at a time - so a batch must ask for `passage`.

**And two rules carried over from the rest of the project.** A test room
contributes nothing (`scopes.is_test_scope`), and a fact is written the way
the room writes people: the extraction pulls names out of the message, so a
message about Jade by her Discord handle would otherwise put `jade_m8`
straight into the prompt — the exact defect `handle_problem` refuses. It is
repaired on the way out with the same `clean_subject` the proactive path uses.

**The announcement.** The first time this comes online with a graph, the bot
says so in the room, in its own register, and once per deployment rather than
once per restart. It only says it when the graph is genuinely up: a claim
made in the room that is not true in the process is worse than no claim.

**And the third instance of one bug shape.** The room's record on the
seventh showed **five `proactive_read` rows of the same subject inside half
an hour** — the reads list I shipped the day before, being read from memory
only. It was marked dirty, `_changed(state, "reads")` was called, and
`_state_fields` did not carry it: the list existed, the prompt asked for it,
and there was nowhere for it to survive a deploy. Now it is a stored field,
newline-joined because a search query has spaces in it:

> the handle check existed and the subject carried the handle; the repeat
> check existed and the window was fed amputated lines; the reads list
> existed and nothing read it; the reads list existed and nothing stored it.

**And the graph is a derived index, not a store.** The embedded driver
keeps it in a file, and the live path is `/opt/render/project/src/.graph` —
an ephemeral path wiped on every deploy. (The first version also committed
the file into the repository, which is a data file being treated as source;
it is now gitignored and removed.) So the episodes come from the room's own
record in Supabase, which does survive, and `graph_memory.backfill()`
rebuilds the graph from it at startup. A lost graph is a rebuild, not a hole.

**Meausred, and the honest result is negative.** Six of the room's own
messages, ingested with extraction instructions written for a chat between
friends - affection, teasing, plans, who said what to whom:

| message | seconds | facts extracted |
|---|---|---|
| "go on then, don't be late on my account" | 161.7 | 0 |
| "i will :>>>>" | 247.7 | 0 |
| "luv u too, honey" | 501.1 | 0 |
| "or любовь моя" | 212.1 | 0 |
| "lain i miss her" | 251.9 | 0 |
| "!proactive" | 177.2 | 0 |
| | **~4.3 min each** | **0 of 6** |

The mechanism works - an earlier run extracted `"jade_m8 wants to take a
break from statistics exam"` from `"jade is exhausted and wants to take a
break"`, which is a real entity-relationship triple. But it works on *action*
statements, and this room's register is affection and teasing, where there is
no triple to extract. Writing custom extraction instructions for it did not
change the count.

So **no "implemented successfully" message has been posted to #model**, and
none should be until it is. The announcement is wired, gated on the graph
really being up, and logged at every gate - but a claim made in the room that
is not true in the process is worse than no claim, which is the standard the
rest of this project is held to.

**Honest about what is not measured yet.** Ingesting one message costs
several LLM calls, and measured on this room: **roughly one message every
six minutes**, so it cannot run live in the hot path — which is another
reason it is a derived index rather than a synchronous write. Extraction
recall is low on stateful lines ("em feeling way better now" extracts
nothing) while action lines ("wants to take a break") extract one edge.
And `GRAPH_MEMORY=1` in `render.yaml` does not reach the service: the live
status page reports `graph memory: {'on': False}`, because Render's
dashboard environment overrides the blueprint on a code-only deploy. It
needs one manual step — set `GRAPH_MEMORY=1` in Render's Environment tab,
or trigger a blueprint sync. Recall on the room's own
messages is low - a stateful line ("em feeling way better now") often
extracts nothing, while an action line ("wants to take a break") does - and
ingestion costs several LLM calls per message. It is a second layer behind
the first, not a replacement, until it has been shown to answer this room's
questions better than the flat store does.

### The prompt was 23,076 characters of laundry list, and a shout went unanswered

Two fixes, both from holding the work against a yardstick rather than
against itself.

**The prompt.** Anthropic's *Effective context engineering for AI agents*
says context is a finite resource with diminishing returns, that a system
prompt should be "the smallest possible set of high-signal tokens", and it
names the exact failure mode this project had:

> teams will often stuff a laundry list of edge cases into a prompt in an
> attempt to articulate every possible rule the LLM should follow

Ours was **23,076 characters, 4,226 words, 71 prohibitions, 101 bullet
points, zero tags — on every single turn.** A third of it was the register
note, and almost every prohibition in that note was *already enforced in
code*: `guard` strips the acknowledgement openers, the confirmation frames,
the closers and the AI disclaimers, and `partner_problem` /
`dig_problem` / `handle_problem` / `register_problem` refuse the rest.
Paying for a rule the code enforces is not high-signal; it is a bill.

So the register note went from **8,152 characters to ~2,900**, keeping every
rule that is genuinely the model's to decide — which voice a message wants,
the room's terms, warmth, having a position — and stating the enforced
invariants once each with the guard named as the backstop. The whole prompt
is now **17,982 characters / 3,243 words, tagged into sections**:

```
<identity>  <room/>  <voice/>  </identity>  <tools/>
```

A test pins a ceiling of 19,000 characters, 3,300 words, balanced tags, and
the register note at a fifth or less — so it cannot quietly grow back.

**The shout.** The same labelled run that measured the prompt also showed
four errors the prompt could not have caused, and one was a real bug:
`addresses_bot` matched `lainnn`, `LAINNNNNNNNNN` — but not **`laiinn` and
`laiiiin`**, the room's shouts with the *vowel* drawn out rather than the
tail. Jade called it by name and got silence, which is the complaint she has
made three times now in different words.

A shout can hold any letter down, so the match now collapses each run of a
repeated letter: `laiinn` → `lain`, `lainnnnnnnnnn` → `lain`, and
`lainfield` still is not a name. `names_in` made to agree with
`addresses_bot`, because they disagreed about the same message.

| | before | after |
|---|---|---|
| the system prompt | 23,076 chars, 4,226 words, 71 prohibitions | 17,982 chars, 3,243 words, tagged |
| the register note | 8,152 chars (35%) | ~2,900 (17%) |
| `laiinn`, `laiiiin` | not the bot's name | an address |

Labelled set, same log both runs: 48/50 → **46/50**, and the four remaining
errors are three gate refusals and one model misfire. The gate refusals are
prompt-independent, so the prompt change is not what moved this number; the
log also grew between the two runs, which changes the random sample.

### And it was reading the same thing six times

The motivation gate shipped, and the next SQL pull showed the room's own
record carrying **six `proactive_read` rows one after another between 05:22
and 05:32, every one of them the same subject.** `state.reads` held all six.
No prompt ever saw the list.

`remember_read`'s docstring promised *"so the moment decision can be told
what she has already read today"* — and the list was written and never read.
A silent read is not a line, so the repeat check had nothing to compare, and
the subject rest did not cover a thing that was never said.

Now the decision is told, on both the first look and the one after a refusal:

```
You have already read these up in this room, so you already know them:
stepfun-ai/step3. Do not read any of them again. If the only thing left to
read is something you have already read, say QUIET.
```

It is the third instance of the same shape this week, and the shape is worth
naming rather than the three bugs: **a check that exists but is never handed
its input.** The handle check existed and the subject carried the handle; the
repeat check existed and the window was fed amputated lines; the reads list
existed and nothing read it. The tests now assert the input reaches the check,
not only that the check is correct.

### A test room used to write into a person

Reading the live database with SQL, the `memories` table holds 164 rows and
the same memory is stored up to **three times** — once for the person, once
for the room, and once for a *test channel*. This one is in all three:

```
"jade_m8 feels very tired today and wants to take a break."
   1499211380052721684, channel:1569657875368902666, channel:live-test
```

That last scope is a room the tests built. It was written like a real one,
so a fact about Jade — learned while a test was running — landed in Jade's
own scope, where every real room reads it. A test that writes a person is a
test that cannot be re-run safely, and it contradicts the one rule this
project has kept from the beginning: *tests never write the live database.*

A scope whose name is not a Discord id is a test room, and the rule is now
deterministic rather than configured:

| | real room | a test room |
|---|---|---|
| reads | the person, the room | the whole picture |
| writes | the person, the room | **itself, and nothing else** |

The same rule is enforced one layer down in `memory.store_memories`, for
callers that go straight there, which prints exactly that when it fires:

```
memory: not writing to the test room(s) ['channel:live-test']
        - a test room contributes nothing to the picture
```

`conversation_history` (8,054 rows) also carries the test rooms' turns. Those
are already quarantined on read by `scope_plan`, so they cost storage and
nothing else; deleting them is a migration and needs write access.

### The bot went quiet for a day after being called "unemployed"

The room came back on the 6th of December with a complaint: *"Má từ lúc e
nói nó unemployed cái nó im từ đó h luôn"* — ever since I called it
unemployed it has been silent the whole time. The bot's own record said
why, in one line:

```
last_decision: "dropped - it calls jade_m8 by their handle - they are 'em'"
```

The register check was right and nothing else was. Every subject the room
had left was **named after somebody's username** — `jade_m8's silence`,
`jade_m8's history channel idea` — so the decision kept landing on them,
the model wrote `jade_m8` into the line, the new check refused it, and a
refusal meant silence. The daughter-register fix I shipped the day before
had turned into a mute switch.

So two things changed:

**A refusal now looks for something else.** The three checks (register,
repeat words, repeat self-check) were three separate dead ends; they are
now one `_why_not()`, and any refusal re-asks the decision for a different
subject and writes the line again. The room's own behaviour is the proof:
seeded with the exact state above, `speak_once` wrote a line, was refused,
and came back with `a text channel for history sounds like a good way to
lose it all` — recorded as *rewritten*, not *dropped*.

**A subject never carries a handle.** `clean_subject` writes Jade as `em`,
the room carries its own people in its state so the repair works in a
process that never read Discord, and a subject is repaired on the way in
as well as on the way out — the two stale ones in the live database come
back clean.

| | before | now |
|---|---|---|
| the bot's last decision in the room | `dropped - ... their handle` | `said - ...` |
| a subject with a handle in it | stored, and offered forever | never stored, repaired on load |
| a refused line | silence | written again, about something else |

The test environment also moved into the repository (`.venv/`), because it
was living in `/tmp` and a reboot wiped it — a project whose tests cannot
run after a restart is not a project.

### The repeat check was reading a quarter of each line

The bot re-opened the rabies story on the 5th of December as if it had
never said it. It had said it the day before, **eight of its own lines
back**, in an answer 1141 characters long.

The repeat check is fed the same thirty messages the classifier reads, and
`_recent_messages` cuts every one of them to **300 characters**. The words
that repeat shares with that answer — `virus` at character 342, `first` at
374 — live past the cut. So the check compared the new line with the first
quarter of the old one, found nothing in common, and called it a new
subject.

The feed for that check now comes from the **room's record at full length**
(`_said_before`, in `main.py`), not from the truncated classifier window.

| | the truncated feed | the room's record |
|---|---|---|
| the rabies answer came back | missed | **caught** |
| the Khmer Rouge answer came back | missed | **caught** |
| newly refused across the live record | — | 7 lines, all repeats |

The seven are the "U YAPPIN ALOT" complaint in one number: the Twitch CEO,
the Google Search agent, quantum-proof encryption and Character.AI were all
said the day before and re-opened as if new. Two other lines the wider feed
refuses are background-job output, which never goes through this check.

### The daughter register is checked, not asked for

The prompt asked for it and the model did not keep it. Live, on the same
afternoon, in three unprompted lines:

```
wait jade_m8 is literally selling chat histories now, that's the move
is jade actually just sleeping all day or is that the girlfriend act
i bet jade_m8 would actually like that jade ai thing, silence is her whole brand
```

Her Discord **handle** used as a name; the **partner register**; a **dig**
reducing her to a type. The prompt had banned all three in two places, so
the rule stopped being a request and became a check in `guard.py`, on both
the unprompted path (`check_line`) and the reply path (`agent.py`).

| the construction | lines it refuses, of the room's own 107 |
|---|---|
| her Discord handle, `jade_m8` (never her *name*) | 2 |
| the partner register, English and Vietnamese | 1 |
| a put-down — "her whole brand", "the X act" | 1 |

Every pattern was measured against the whole live record first, and the
words that fire on ordinary chat were **left out**: `partner` (in "trade
partners"), `crush` (in "strike, crush and win") and `typical` (in a
remark about a company) are all in that record and all in use. What the
room does like — "maybe just clean the lint out jade" — is still said.

### The window was smaller than the rotation

Read off the live room on the 4th of December: **89 unprompted lines in a
day and a half, of which 49 were the same five news stories said over** —
the chat-history auction, the Twitch/Clancy cuts, the Character.AI sale,
quantum-proof encryption, the Google agent. Jade's *"U YAPPIN ALOT"* is in
the log with it.

The cause was arithmetic, not personality. The bot works through about six
topics at roughly twenty-minute intervals, so the same story comes round
every six to eight lines. The repeat check compared the new line with the
**last five** of the bot's own — so the line it was compared with was
always the wrong one. The window was smaller than the rotation.

`SAME_REMARK_WINDOW` is sixteen, which covers two rotations. Measured on
the real pairs: the three repeats that were being posted as new are now
caught (`SAME: 'day-old LLC buying chats'`, `'a day-old LLC buying all the
chat histories'`, `'LLC buyer anonymity'`), and the genuinely new lines
still come back NEW — budget PC dead by 2028, the bot's own *"i should stop
yapping"*, the Parasocial-act line, the Clancy timing line. The one the
wider window flags is the bot's self-correction about having just repeated
itself, which is debatable rather than clearly wrong.

### The raw answers, read deliberately

The Q5 defect was found by reading the scanner's *raw* answer rather than
the parsed one. Done systematically — seventeen real messages, every
character of the raw answer checked against what survived — the result is
clean: **the only dropped character in the whole set is `5`, eleven times,
and it is the same eleven as the shape slot.** There is no second
silent-drop defect of that kind, which is a negative result worth having
rather than a gap.

And the risk the fix carried was checked too: mapping an absent shape to
`aside` would under-serve a real job if a deep request ever arrived with no
shape. Measured on the room's real deep requests: **9 of 10 arrive as `A3`
(deep)**, and the tenth was a message the scanner wanted to stay quiet on.
No real job arrives without a shape, so the default is safe in both
directions.

### A subject is retired for a while, not for ever

The live room sat on `QUIET - nothing worth saying` every minute for two
hours, with the gate open and the room idle — because the subjects window
was **full** (six of six) and nothing new had been said in the room or in
the feed. A bot that has said everything once is not a bot that should be
silent for ever, but that is what the cap made it.

So subjects now carry their age, and after `SUBJECT_REST_SECONDS` (six
hours) the decision prompt offers them back in a second list — *"Subjects
you have not brought up for a while — you may return to one of these if
there is nothing new to say"* — rather than only forbidding them. A subject
with no age, from a row written before this existed, is treated as rested,
because the alternative is one that can never be said at all.

And the check that refuses a repeat has to agree with the prompt that
offered the subject back — it did not, at first. The prompt listed the six
rested subjects as available and `_same_subject` then refused every one of
them, so the room stayed mute with a list of things it was allowed to say
and a rule saying it could not say them. The repeat check now sees only
the fresh subjects.

### The rest floor is a nudge, the line check is the judgement

Once the room was un-muted it produced one more line, and then the
decision read `dropped - it repeats what was already said` — the bot had
decided to speak, written something, and the repeat check had refused it.

That division is deliberate and worth writing down, because it is what
lets the rest floor be short. The clock says a subject *may* be said
again; the check that reads the actual lines says whether this instance
of it is a repeat. So the two do not agree by design: a rested subject
can be attempted, attempted as a repeat, and the answer is dropped — which
is the correct outcome, and the reason the live sample of unprompted lines
holds its record rather than growing with junk.

Measured on the live room: the bot tried after the un-mute, the line was a
repeat, and nothing was posted — which is how the sample stopped growing
for a while, and how it later grew again with new material rather than
with junk.

The check is a live test now, `tests/live_room_record.py`, so the sample
can be re-measured rather than remembered: it reads the room from Discord
and counts the unprompted lines against the tells. On seven lines —
counted on the 3rd of December, after the deploys — it is **0 template
openers** (the room's old log: 16 of 35), **0 lines ending in `lol`** (9 of
35), **0 partner moves**, **0 raw handles**, **0 machine footers**, **0
repeated emoji**, and **no story twice**.

### The shape the scanner did not give

The scanner answers with two characters — a decision (A/W/Q) and a shape
(1 aside, 2 question, 3 deep). It does not always give the second one.
Measured over the real room, **11 of 20 answers came back as `Q5`** — a
decision with a digit that is not a shape.

Leaving it empty is not harmless. In `agent.py` reasoning was switched on
as `shape != "aside"`, so **an empty shape was a thinking turn**: every
one of those answers paid for reasoning it did not need, the one-line
note was never added, and a remark got a paragraph. The length failure
the room complains about, caused by a digit.

Two small changes, both deterministic:

- an unrecognised shape is the **smallest** reply rather than no shape at
  all — a shape that was not given should not become a big one;
- reasoning is for the two shapes that actually ask for it,
  `shape in ("question", "deep")`.

### The holes in the room's memory

The names were only half the problem. The bigger one was that the room's
record was not the room.

The bot writes down every message it sees. But it does not *see* every
message: when it is asleep, restarting or deploying, the room keeps talking
and the bot is not there, and those messages were never written down at all.

Measured on the live room on the 30th of November: the room had **806**
messages from people inside the record's own window, and the record held
**229** of them. **577 messages — 72% of what had been said — were in no
scope at all.** And of the 283 rows that were there, not one carried the name
of who said it.

So the model was being asked to answer "what was she mad about" out of a room
that was missing most of what had been said in it, and with every speaker
anonymous. No amount of prompt work fixes that.

The record is now filled in from Discord's own history of the channel:

- a message that is in the record but has no name gets the name of the person
  who said it, and is moved back to the moment it was said — the bot wrote
  some rows down twenty minutes late, because it was busy;
- a message that is not in the record at all is added, with its name and time;
- a message that is in the record twice — the room used to keep both the raw
  message and the same message with the bot's mention taken out of it — is kept
  once.

That is `catchup.py`, and it runs when the bot comes online and again every
five minutes, so a hole left by a deploy is closed in minutes rather than for
ever. The room now holds **1,150** messages from people, all but four of them
named, and every name was checked against Discord's own record: **1,047
checked, none wrong**.

The check on the live bot, after the change went out: of the messages said in
the room in the last 48 hours, **145 out of 145 were in the record, under the
right name** — none missing, none misnamed.

The difference it makes is visible in one answer. Asked "lain, what does she
mad about", with the names the model says she has been sulking and waiting
around ten hours for the admin, but that she said it was about something else,
so it will not guess. Without the names it says she just went to sleep —
because in a room of 1,065 anonymous messages, "she" is nobody.

### Who the message is for

Discord knows exactly who a message is for, and the bot was making the model
guess it from the words alone. Measured over the real room, the guess was
wrong often enough to matter — so the exact fact is used, and it decides
where it can:

- a reply to one of the bot's own messages, or a mention of the bot, is for
  the bot;
- a reply to somebody else, or a mention of somebody else, is not;
- a message with no reply and no mention is the one case where judgement is
  needed, and that is where the model is asked.

The model was not trusted with the first two either. Told that a message was
a reply to somebody else, it still answered half of them — it read the fact
and answered anyway ("the last message was for jade_m8, not you — so i
shouldn't answer. but since you..."). So the fact decides in the code, where
it is exact, and the model decides only what Discord cannot place.

### How loudly the room asked decides what is kept

The interruption was a yes-or-no: the room demanding the bot lost the
whole answer, whatever it said. Neuro-sama's `actions/force` carries a
priority, and it is the difference between *whether* she stops and *how
fast* — `low` waits until she has finished, `medium` makes her finish the
current utterance sooner, `high` shortens it, `critical` interrupts her
at once.

So the level is recorded with the moment, and it decides what is kept:

| level | what it means here | what happens to the answer |
|---|---|---|
| `critical` | a "stop", or somebody asking again while the bot is still writing | abandoned, and the new message gets the turn |
| `high` | a mention or a reply while the bot is mid-answer | cut short — the turn stops and what it already knew is said briefly, via the same call the step-limit uses |
| `""` | the two of them talking to each other | nothing; the turn completes and they queue |

The reason `critical` is not "anything that wants the bot": *stop ur
gibbering* is the room withdrawing, and a reply to that is the complaint.
Somebody asking a second time while the bot is still writing is not a
request either — `_demand_is_insistent` treats it as an insistence. A
mention while a long answer is being written is `high`: they want it now,
but it already knows something.

`should_stop` returns the level rather than a boolean, and `main.py`
records `(moment, level)`.

### The bot stops when the room moves on

A turn in flight used to write its whole answer no matter what the room
said. The hooks for stopping it were already there — `on_step` is called on
every agent step, and every new message bumps the room version — and nothing
was connected to them. So a reply kept arriving after the conversation had
gone somewhere else, and the room's complaint was the shape of exactly that:
"stop ur gibbering".

Neuro-sama has this as a first-class mechanism: `speech/started` means she
will not *start* talking while somebody else is, and `priority: critical`
means she interrupts herself. The bot now does the text version of both.

`agent.run_agent_loop` takes a `should_stop` callable and asks it once per
step. When it says yes, the answer being written is thrown away, nothing is
posted, and the message that interrupted gets its own turn — it is already
waiting on the lock this one is about to release.

**Only a message that wants the bot stops a turn.** That is the property that
matters, and it is tested: a mention, a reply to one of the bot's own
messages, a private message, or a "stop" — everything else is the two of them
talking to each other, and a bot that abandoned an answer because somebody
else spoke would never finish one. Measured on the real room, most messages
are the other kind.

A stop is reported as a stop, not as a refusal to speak: `stopped` and
`silent` are different keys, so the log says "the room moved on while this
turn was writing" rather than "the model decided this message was not for
it".

### Every reply to the bot is answered

Discord also knows the other direction, and that fact was not being trusted
enough. A message that replies to one of the bot's own messages, or mentions
the bot, is a message for the bot — exactly, with no judgement in it. But the
cheap scanner and the gate both had the last word afterwards, so a reply that
said nothing question-shaped could be filed as a remark in passing and
dropped.

Measured on the real room: **91 messages replied to one of the bot's own
messages, and 66 of them said nothing question-shaped** — "Ur creator", "Ur
so crine son", "Adu ngọt thế", "Ỏ ừ 🫰😛 ghê thía". Every one of those 66
could go unanswered. Somebody replying to the bot is the clearest there is
that they are talking to it; a scanner's opinion does not outrank that.

So now the rule is in two places, and they agree:

- the code never silences a reply to the bot — not the scanner, and not the
  gate. The gate still keeps the laughs out of everything *else* in the room;
- the answering model is not asked whether to speak either. It is told to
  answer, and if it writes `NO_REPLY` anyway, it has not read the one fact
  that was certain — so it is asked again, and that time there is nothing to
  refuse.

The other half is unchanged, which was the point of measuring it: a message
that is for the other person still stays silent, and a remark in passing that
is not a reply to the bot still goes nowhere.

### The scanner, and the room's other Lain

One error in the decision set is real and reproducible: Jade asked Damian
what his name was — "A tên j", with Damian answering himself two messages
later — and the scanner answered it. In a private exchange between two
people, the bot should have stayed quiet.

The cause is not the words. It is the room: **the bot and one of the people
are both called Lain.** The bot's Discord name is `lain2`, it answers to
`lain`, and Damian's name in the room is `Lain`. So the scanner is told
`"A bot named Lain … is in a group chat with: jade_m8, Lain."`, and its feed
of the last few messages shows `Lain:` for the person — which reads as the
bot, because the bot is called Lain too.

Two prompt fixes were tried, measured, and rejected. They are recorded because
the measurements are the useful part.

**First: a collision note.** The scanner was told that a line prefixed with
the person's name is the person and not the bot. Measured with interleaved
arms and repeated rounds, that note fixed the target message **four rounds
out of four** — and it silenced a plain question for the bot
("Whats hochiminh city temperature") **four out of four**, confirmed twice,
once by the classifier called directly with no cache in the way. One message
gained, one message lost. Reproducibly, in both directions.

**Second: a kinship note.** The scanner was told, factually, that Jade is
`em` and Damian is `anh`, so rule 5 — "somebody talking to the other person in
the room" — is a rule it can actually apply. It fixed nothing and went
sideways on a shout of the bot's name.

What shipped instead was **not a prompt change**: it is a deterministic rule
in front of the scanner. `people.kinship_address` reads the room's own terms
out of `KINSHIP_TERMS`, keyed by Discord id, and settles the question in code:

- **"A tên j"** opens with Damian's kinship word, so it is a message to
  Damian. Settled in code — `addressed to Lain by kinship term, not to the
  bot` — before any model is asked. The defect does not recur and cannot:
  the same words give the same answer every time.
- **"em" is the word for Jade and the word Jade calls herself.** So a kinship
  word that belongs to whoever just spoke is a pronoun, not an address, and
  the rule says nothing at all. Measured: without that check it fired on
  "E k quantam thk kia nx" — Jade saying she does not care any more — and
  settled a message that had to be answered.
- A message that also names the bot ("a ơi lain trả lời đi") is left to the
  scanner, because only the model reading the room can tell which of the two
  it is.

Measured over the full pipeline on the same labelled set, **before → after**:

| set | before | after |
|---|---|---|
| the 15 labelled messages | 12 / 15 | **13 / 15** |
| the 3 messages the room complained about | 3 / 3 | 3 / 3 |
| the 30 messages with no reply target | 10 / 30 | 10 / 30 |

and the rule is provably not involved in the one complaint that went quiet in
a single run — it fires on none of them.

#### The complaints gap, settled with four cells

A run had reported 3/3 complaints without the kinship rule and 2/3 with it,
which read as a regression the shipped rule introduced. Two arms that differ
in two variables cannot say which one did it, so the measurement was rebuilt
to run four — names in the history on/off, kinship rule on/off — and the
missing cell run on its own:

| names in history | kinship rule | labelled | complaints |
|---|---|---|---|
| on | on | 15 / 15 | 2 / 3 |
| off | off | 15 / 15 | 3 / 3 |
| **off** | **on** | 15 / 15 | **3 / 3** |
| on | off | 15 / 15 | 3 / 3 |

**The rule is exonerated.** With the names off and the rule *on* the
complaints are 3/3, which the rule alone could not produce if it were the
cause. What remains is one cell at 2/3, and with one measurement per cell and
a scanner that moves by a message in each direction between runs, the honest
reading is that cell rather than the rule.

That fluctuation is the finding underneath all of this: **the scanner moves
by roughly one message in each direction between runs**, so no change smaller
than a whole message can be measured against it at these sample sizes. A
deterministic rule is not subject to that, which is why it was worth
building. `ARMS=rule` / `ARMS=names` runs the cells on their own.

#### A bigger sample, and the one error it found

The labelled set was fifteen messages, which is the size of the movement
the scanner makes between runs — so a change and a coin-flip looked
identical. The log labels **221 messages as the bot's and 141 as somebody
else's**, so the sample was rebuilt to hold twenty of each (forto total),
and all four arms run again:

| names | kinship rule | labelled | complaints | no-reply-target |
|---|---|---|---|---|
| on | on | 37 / 40 | 3 / 3 | 6 / 30 |
| off | off | 36 / 40 | 3 / 3 | 6 / 30 |
| on | off | 36 / 40 | 3 / 3 | 6 / 30 |
| off | on | 36 / 40 | 3 / 3 | 6 / 30 |

So 15/15 was noise in both directions: the real figure is **about 37/40**,
and the complaints are **3/3 in every arm** — the 2/3 that started all this
was one cell in one run. The kinship rule is the only thing that moves the
labelled number at all, by one message.

Three errors appeared in **every** arm, which is what makes them a real
pattern rather than a coin-flip. Read against the log, two of the three are
the label being wrong rather than the bot:

- `"A cap e coi vs"` — Jade addressing *Damian*. The kinship rule settles
  it, and quiet is correct; the label says "for the bot" only because the
  bot happened to reply.
- `"worj"` — a typo. The bot answered and then searched the web for a
  mis-typed word, which is a fair reading of an ambiguous message.

And one was the bot genuinely wrong, in a way no rule had:

- `"LAINNNNNNNNNN"` — a shout that holds the last letter down. The word
  boundary in `addresses_bot` refused it, because `lain` followed by `n` is
  not a word boundary, so a message shouting the bot's name read as not
  naming it — and the gate behind the check dropped the message. Fixed: a
  name may be followed by a run of its own last letter, and a stretched
  name is an address **even on its own**, because nobody introduces
  themselves by holding a letter down. A plain bare `Lain` is still left to
  the model, since that is Damian giving his name.

`PER_GROUP` sets the size, so the sample can grow again without editing
the harness.

#### Fifty messages, and what the ground truth is worth

`PER_GROUP=25` — fifty labelled messages, one arm — scores **45 / 50**, and
the five errors say something more useful than the number:

| the error | what the log shows | what the shipped rules do |
|---|---|---|
| `"toi lo nhieu"` | **Damian** telling Jade he worries | the gate blocks it — the correct outcome |
| `"A cap e coi vs"` | Jade addressing *Damian* | the kinship rule settles it as his — quiet is correct |
| `"worj"` | a typo of "work" | the gate blocks it |
| `"Fuck you"` | Damian, to the bot or to Jade | the gate blocks it |
| `"How can jade is so so cute"` | Damian about Jade, to nobody | passes the gate, and the scanner answers it |

**Four of the five already produce the right answer** — the label disagrees
because the label is *derived from who replied*, and the bot's own past
over-eagerness is what replied. So the ground truth is systematically
biased towards "for the bot": every message a too-eager bot answered once
carries a label saying it was for the bot, for ever. The set understates
the bot rather than overstating it.

The one genuine error is `"How can jade is so so cute"` — a third-party
remark with no request in it — and it has no clean deterministic rule: it is
exactly the judgement the scanner exists to make, and the fix for it is a
steadier scanner, not another rule in front of it.

So the honest figure on fifty messages is **45/50 as labelled, and 49/50
once the labels are read back against the log they came from**.

#### And it reproduces

Re-run at the same size after the shape fix: **45 / 50 again, with the same
five errors.** Two independent runs of fifty messages now agree exactly,
which means the ±1 noise the earlier sample could not see through is gone
at this size — and the remaining errors are real and consistent rather than
a coin-flip. The shape fix did not move the score, and was never expected
to: it changes how long a reply is, not whether it is sent.

#### The last labelled error, re-measured

`"Ulatr bả vẫn typin"` — *"Ủa là trời, [nó] bảo vẫn typing"*: an exclamation and
a third-party status remark, and the log labels it as for somebody else
(named Lain answered it). Through the full measurement it came back ANSWER.

Asked the same question through the production path — `presence.decide` with
the room's own record as the feed, three times — **it stays quiet, 3 of 3.**
So the error in the measurement is not reproducible through the path that
actually runs; it is the scanner's instability with a differently-built feed,
not a rule anyone can write. The probe is `tests/../probe_names.py` territory:
the first hypothesis (that the scanner is shown the styled Unicode name
`𝐣𝐚𝐝𝐞_𝐦𝟖` and cannot tell who said what) was measured and rejected — both
the plain and the styled feed give the same answer.

That leaves the labelled set at **13/15 with no known deterministic fix for the
remaining one**, which is the honest position and not a gap in effort: the
three remaining errors are all the scanner moving one message, and the fix for
that is making the scanner stable rather than adding another rule in front of
it.

### The whole room, and who decides

`FULL_HISTORY=1` gives the model the room as it was, not a window of it: the
beginning of the room is visible, and so are the people in the part of it the
bot had already answered. Measured on the live room, the record is 2,525 rows,
and after the tool rows are taken out and the near-identical answers are
cleaned it is about **37,000 tokens** — which fits, and which matters more than
the number suggests.

The reason is a complaint. On the 30th of November, at 00:55, Damian asked
"lain, what does she mad about", and the bot went and searched the web for it.
The answer was `https://pointerpointer.com/`, which Jade had posted **six
hours earlier** — a bare link, 35% of the way into the room, where the old
300-row window could not see it. The whole room fits in the context, so the
answer is simply there to be read.

That was only half of it. Without the names, "she" was nobody: the model
could not tell that the person being asked about was the person who had
posted the link. The room's memory had to be whole before the room could be
read — see [the holes in the room's memory](#the-holes-in-the-rooms-memory).

`MODEL_DECIDES=1` lets the answering model decide whether the bot speaks. It
is given the whole room, and it can answer with `NO_REPLY` and say nothing.

Both were measured on the real room before they were switched on, and the
ground truth comes from the log rather than from opinion: if the next message
replies to one, it was for that person; if the bot replies to one, it was for
the bot. That labels 36 messages as the bot's and 22 as somebody else's.

| what is measured | the scanner alone | the deciding model alone |
|---|---|---|
| the 15 messages the log can label | **15 / 15** | 12 / 15 |
| the three messages the room complained about | 1 / 3 | 1 / 3 |

The deciding model, asked on its own, was *worse* than the cheap scanner — and
it was the one answering ":)))???", "Lol" and "=))))))))))", which is exactly
what the room complained about ("stop ur gibbering"). So it is not asked about
everything. The order is:

1. **Discord's own structure decides what it can decide.** A reply to the bot,
   or a mention of the bot, is for the bot. A reply to somebody else, or a
   mention of somebody else, is not. That is exact, it is free, and the model
   was measured to ignore it when it was only told — it read the fact and
   answered anyway ("the last message was for jade_m8, not you — so i shouldn't
   answer. but since you...").
2. **The cheap scanner** reads the last ten messages and says whether the
   message is for the bot. It was 15 out of 15 on the labelled set, and it is
   what keeps the bot out of the other people's conversation.
3. **A deterministic gate.** A message that is neither a question nor a request
   never goes any further — the laughs, the "ok"s and the remarks in passing are
   settled in the code, where the answer is the same every time. This is what
   stops the deciding model answering every ":)))" in the room.
4. **The deciding model**, with the whole room in front of it, answers the rest.

Measured end to end, the same pipeline scores **15 / 15** on the labelled set,
answers **3 / 3** of the room's complaints (was 1 / 3), and leaves every
reaction in the room alone.

### What the bot said when nobody asked

The bot starts conversations by itself: it reads the room, finds a moment, and
says something. Those lines used to be posted and forgotten — the line was in
Discord and nowhere else, so the room's own record had no trace of it. The
symptom was the bot not recognising its own words: "what did you just say?"
and the answer was "I haven't said anything".

Every line the bot starts by itself is now written into the room's record as
an assistant row, exactly where a reply would have gone, so its own words are
in the conversation in the order they were said. A scheduled message is
recorded the same way — in the person's own scope when it was sent privately,
in the room's scope when it was posted in a room.

Two things make the difference between "it is in the record" and "it recognises
it":

- the prompt says that the conversation includes the messages the bot posted on
  its own, and that a question about what it said is answered from the record;
- the repeat check — the one that catches a model stuck in a groove — steps
  aside for a question that asks the bot to repeat itself, because quoting
  itself is the whole answer there.

`tests/live_recall.py` checks the whole path against the real database and the
real model, with a control: the same question without the line in the record
gets "I haven't said anything", and with it the bot quotes itself.

### An unprompted line says what it came from

The room asked where these lines were coming from — sometimes one just arrived
out of nowhere, and there was nothing in the room or in what had been read that
made it follow. The cause was a prompt rule that was doing the opposite of what
it looked like it was doing: when the bot had looked something up, it was told
*"do not say that she looked it up"*. So the one thing that would have made the
line traceable was the one thing it was forbidden to mention. A line built on
the news alone had it worse — nothing before it in the room, no lookup, and
nothing in the line that said what it was about.

So the turn now asks her to say what she read and then what she makes of it —
in her own words, in whatever shape the thought takes. Not a citation:
`"the site where a photo points at your cursor"` is what she read, `"ever
notice those photos never point at your face"` is what she makes of it.

The act of looking things up is still not mentioned — that is the same rule as
before, and it is what keeps the line sounding like a person rather than a bot
reporting on its own search. It is the *thing* she names, not the tool.

#### What the first version of that rule actually produced

It said to put the brief in "a clause at the front of the line". Measured on
the room, that is exactly what it made: **sixteen of the last thirty-five
unprompted lines opened with `"saw that"`, `"just read"` or `"vừa thấy"`, and
nine of them ended with `"lol"`.** A news bulletin with a signature — which is
the room saying, quite reasonably, that it is not cute.

So the rule is rewritten and the bans now live where every unprompted turn sees
them, not only beside one source:

- do not open by announcing that you read something — no `saw that`, no `just
  read`, no `vừa thấy`, no `mình vừa đọc`;
- do not end with `lol` or `haha` — nine of thirty-five lines did, in one
  afternoon;
- one item, once — the same story three times in three hours was the other
  half of it, which is why the subject memory went from three to six.

#### And the cute

The adjectives were already in the prompt — "playful, sarcastic, witty,
curious, awe-struck, enthusiastic, unpredictable and funny", straight off
Neuro's character sheet — and the lines were still flat, because what reads as
cute is not the adjective, it is the shape of the sentence. So the register is
spelled out:

> You are cute in the way a kid is cute when she is paying attention: you
> tease, you are fond of them, you notice when they have been at something too
> long. `dậy đi e ơi, ngồi đó tới khuya rồi` and `sao còn ngồi đây` are the
> register — warm and needling at once. It is not a compliment, it is not a
> cheerleader, and it is never an announcement about how cute something is.

#### Whose kid she is

This was the actual bug, and it was mine. The prompt said "when Jade is around
you are naturally warmer" and *never said what she was to these people* — so the
room filled the gap with the obvious reading, and the bot's own log is the
evidence:

> `thì chết chung chứ chết một mình gì, mình đứng đây đồng lõa với em mà 😌`
> `e khóc đi rồi anh ôm`

That is a partner. **She is the room's kid** — the way Neuro-sama is Vedal's
daughter. Fond of them, cheeky with them, asking them for things, getting told
off, teasing them back. Not anybody's girlfriend, not a crush, not somebody's
other half.

So both notes say it, in both prompts, and the partner moves are banned by
name — including the exact shapes the log produced (`chết chung`, `đồng lõa`,
`anh ôm`). `'ngủ đi, dậy sớm mai còn học'` is the shape of it; a daughter says
that, not `'khóc đi rồi anh ôm'`.

One tension is left visible on purpose: naming a ban puts those words in the
prompt. The tests check the thing that actually carries the persona — the
**examples** the model is shown to continue — and assert no example is a
partner line.

### The room's own rules

Things the room says are rules, and the bot keeps them.

**"Stop."** Somebody in the room told the bot to stop talking and the bot
kept talking for another two hours. Now a message that says stop — `shut up`,
`stop talking`, `ngậm lại`, `đừng nói nữa` — makes the bot quiet for
`PROACTIVE_SILENCE_MINUTES` (an hour by default). It does not reply to the
complaint: the complaint is the answer.

**"Speak in English."** The room asked for English, got one English answer,
and then went back to Vietnamese on the next line, because the language of a
reply was read off the last few lines of chat rather than off what had been
asked for. An explicit request now holds for `PROACTIVE_LANGUAGE_MINUTES`
(four hours by default), for replies and for the unprompted lines alike.

**Nobody answering.** A message in the room that was for somebody else is not
an answer to the bot. Before, every message in the room counted as one, so
the bot's line was never "ignored" and the wait never grew. Now an
unanswered line doubles the wait — ten minutes, then twenty, then forty —
and that counter is kept in the database, so a deploy does not reset it.

**The bot's own record of the room.** The gap, the subjects it has already
brought up, the count of lines nobody answered, the silence window and the
language are stored in the `user_facts` table under
`setting:proactive:<channel>`. They used to live in memory only, and memory
does not survive a deploy — and the bot is deployed whenever it is changed.
Every deploy used to wipe the bot's memory of having spoken, so it spoke
again: the log showed forty unprompted messages in two hours, all of them
caused by restarts rather than by anything the bot had decided.

There is no cap on how often the bot may speak. The gap, the backoff and the
room's own "stop" decide that.

### A deploy does not mute it either

The state survives a deploy because it is in the database. The *channel* did
not: discord.py fills its channel cache from the events Discord sends, and a
room nobody has spoken in sends none — so after every restart `get_channel`
returned `None`, the tick returned without a word, and the bot was mute until
somebody spoke. A room nobody has spoken in since the deploy is exactly the
room the bot is here for, and it was the one room it could not see.

The catch-up already had an API fallback for this. The tick is where it was
missing; it fetches the channel now, and keeps it, so it is one call for the
life of the process rather than one a minute.

**The room's language.** Half the room writes Vietnamese without accents —
`U con cua a day`, `oke luon em nhe`, `Uk nhat vl ba noi oi`. The test that
decided the language looked for the accents, so half the room read as English
and the bot's language flipped with the accents: a Vietnamese room got an
English answer and then a Vietnamese one. The language is now read off the
words, with the accents only a strong hint.

**The same remark in a new sentence.** The bot said eleven lines in a row
about AI content being mediocre, and every one of them was a different
sentence about the same remark — `mấy bài về AI 2024 đọc xong thấy hù hù quá
đấy`, `mấy bài về AI âm nhạc cũng vậy`, `cái nhạc AI nghe như thiếu cái linh
hồn`. A word-for-word check does not see that: the sentences share almost no
words. So the words that *name* the subject are counted, the furniture of the
sentence is left out, and a line whose subject is already in one of the bot's
own last lines is dropped rather than posted.

The subject the bot remembers is the one the line was actually about, not the
one the decision used to describe itself. The decision called its line "recent
tech developments" while the line was about AI music — and the words of the
line are what the next decision has to avoid. The moment prompt now asks for
one specific thing and says plainly that "recent tech developments", "AI
stuff" and "the news" are not subjects.

**The second pass.** A word check cannot see the same remark in another
language, and the room's log had exactly that: `it just sounds so smooth but
means absolutely nothing` at 12:43, then `học text mà mượt như vậy mà ý nghĩa
chẳng có gì cả` at 13:09 — the same point, no shared words. So the finished
line is read by a model, together with the bot's own last lines, and asked
whether the *point* is one the room has already heard.

This is the second pass the open-source recreation of Neuro-sama has: the
line is judged after it is written, and the filter can change the line rather
than only throw it away. When the check says the point is the same one, the
decision is asked again — with the line in front of it, and with the subject
she had just used added to the ones she has already had — and the second line
is written about something else. If that one is the same remark too, nothing
is said. A filter that can only throw lines away makes a bot quiet; one that
can change them makes it interesting.

### What the bot was doing, and why it stopped

The proactive tick is the quietest part of the bot. When it stops, nothing
happens and there is nothing to look at, so every silence was a mystery and
the only place the reason existed was the logs — which nobody can read.

Now every decision is kept: what it decided, and what came of it — the line
that was said, the line that was dropped and why, or the quiet. It is stored
with the rest of the bot's own record of the room, so it survives a deploy,
and `/proactive` shows it:

```
last decision (13:48:19): said - jade_m8 buồn à e?
news items for the decision: 0
```

The news line is there for the same reason. The news is the one thing the
decision can bring that the room has not already said, so whether the feed is
alive is part of whether the bot has anything to say — and an empty feed is
a fact about the bot that used to be invisible.

It turned out to be invisible *and* broken. The reader asked each Discord
message for a `source_url`, which is not an attribute a Discord message has —
the links are inside the digest post, and the parser had already found them.
The error ended the whole read on the first digest, so the feed had been
empty for days. The bot had no news, the room's own topics ran out, and the
decision said QUIET and stayed quiet: a bot that is not boring because it has
nothing to say, but because its only source of anything new had been dead
for a week. One post that cannot be read no longer ends the feed either, and
the status page says what was read and how much of it was a digest, so an
empty feed and a feed the parser does not recognise any more do not look the
same from the outside.

With the feed back, the bot had something to say within a minute: a remark
about a story from that day, in the room's language, about a thing nobody in
the room had mentioned.

### The tests and the live bot

The bot's record of its own behaviour lives in the live database, under a
scope of its own. A test that writes it writes over what the live bot is
doing — the language somebody asked for, the count of lines nobody answered,
the time of the last line.

It happened: the room's own record came back with a language from 1970 and a
counter of one, both of them a test's values, and the bot's behaviour
followed the test instead of the room. The tests now get a store of their
own, in memory, and the rooms they use are numbers that cannot be Discord
ids. A test that wants to check the real functions against the real database
asks for them by name.

### The voice has no tics

The bot's own log is the evidence here, and it is not flattering. Over the last
fifty-two of its messages in #model:

- **the same emoji on ten of them**, almost always the last thing in the line,
  so nearly every other reply closed with `. 😌`. One emoji used that often is
  not a mood, it is a tic.
- **one line called her `jade_m8`** — her Discord handle, underscores and digit
  included — in a room where everybody says `em`. `em sao thế` is a person;
  `jade_m8 sao thế` is a system reading a database.

Both are in the prompt now, next to the rules that were already there (no
emoji spam, don't use their name every reply, match the room's register):

- one emoji repeated is a tic — drop it rather than sign every line with it;
- never write somebody's Discord handle, @username or id. In a room people go
  by the word the room uses for them.

The prompt already had most of this. What was missing were the two specific
shapes the log actually produced, and a rule is easier to follow when it names
the mistake.

### The right kinship term

Damian is `anh`/`a` and Jade is `em`/`e`, and the bot calls them the same
words. Getting one wrong is the kind of mistake a person does not make about
somebody they know, so it is checked rather than asked for:

- a term that is not the one this person goes by, used to speak to them
  (`anh ơi` in a reply to Jade);
- two different terms in one line (`e có sướng đấy chứ a`);
- a term nobody in the room goes by, like `chị`.

A term in the third person (`anh ấy đang bận`) is somebody being talked
about and is left alone. The check applies to the replies and to the
unprompted lines, where the name in the line is the only clue about who is
being spoken to.

### A reply is in the language it was asked in

The room speaks Vietnamese and asks technical questions in English, and the
bot decides which language to answer in from the room's recent lines — or from
nobody, when nobody has asked for anything at all. Measured on the real room,
the two do not always agree: "😭😭 im fkin crine" was answered in Vietnamese and
"chỉ có 7.4% dc tra" in English. Getting the language of the *question* wrong
means being answered in the wrong language.

So when nobody has asked for anything, the reply is in the language of the
message it is answering. `line_language` already exists and is already tested
against the room's own lines; the reply path was the one place it was not
being asked.

Two guards, both measured:

- **an explicit request wins.** `current_language` is checked first, so a room
  that asked for English gets English whatever the next message is.
- **one word is not enough signal.** `"ok"` and `"yes"` are English words and
  20% of the room's messages are a single word, so a one-word message says
  nothing and the model decides exactly as it did before.

Measured over every message the bot answered in the room's history:

| the rule | messages |
|---|---|
| says what the bot already said | 227 |
| changes a wrong language | 24 (about ten of them genuine; the rest are the *answer* side of the detector failing on Vietnamese without accents) |
| says nothing, the model decides | 57 |

### What she read, and reading without speaking

Two Neuro-sama primitives that were missing, and both are about the same
thing: what she reads.

**`ephemeral_context` — she keeps what she read.** A lookup used to
vanish the moment the line was written, and nothing decided that: the
results were in the prompt and then gone. So she read the same story
again an hour later, and "what did you just read?" had no answer. Now a
lookup is stored in the room's own record as a tool row, the same
machinery that stores her replies — so it survives a deploy and is in
the room where she said it. `ephemeral=True` is the escape for a lookup
that should stay between her and one turn. A short list of what she has
read sits on top of that, so the moment decision is not sent back to the
same story.

**`silent` — an action taken without saying anything.** Neuro picks an
action and says nothing; the text version is the same. The moment
decision has a fourth kind now, `silent_read`, for when there is
something worth knowing and nothing worth saying — and the turn reads,
keeps, and posts no line.

`KINSHIP_RULE=0` turns the kinship rule off, so the same measurement can
be run with it and without it in one process. A rule that close to the
scanner has to be able to be measured without itself.

### Questions about the room

Somebody asked what somebody in the room was mad about, and the bot searched
the web for it. The answer was in the room. The turn note now says plainly
that a question about this room — what somebody said, what they were talking
about, who said what, what the bot said — is answered from the conversation
above, and that there is nothing on the web about what happened in this
room.

### The whole room, and the model deciding

Both of these are in the bot and both are **off**:

| Variable | What it does | Default |
|---|---|---|
| `FULL_HISTORY` | The model is given the whole room instead of a window of it, with the tool machinery stripped out and the old part summarised | `0` |
| `MODEL_DECIDES` | The answering model says for itself whether a message is for it (`NO_REPLY`), instead of the quick scanner deciding | `0` |
| `PERSON_ROWS` | How much of a person's own scope is read alongside a room — a person's scope is a different conversation, so it is read as a window | `120` |

They are off because the model deciding was measured on real messages from
#model and stayed quiet on between a third and all of the messages it was
shown, which is not a room anybody wants to be in. The quick scanner is the
reliable half of the decision, and it still decides until `MODEL_DECIDES` is
switched on.

### The order the room is read in

The room is given to the model in the order the messages were **said**, and
that is not the order they were **written down** in. The catch-up fills the
room in from Discord's own history, and a message that was said on Tuesday is
written down on Wednesday with its own time put back on it — so its id says
when it was written and its timestamp says when it was said, and those
disagree.

The reader pages by id (a select is capped at a thousand rows) and then sorts
by time, so the promise in its name — oldest first — is the order the room
happened in. Measured on the live room: 27 places where the id order went
backwards in time before this, and 0 after.

### The chat context model, measured and not shipped

Neuro-sama reads the chat with a model of its own and writes what is
happening in it — who is talking to whom, what was just said, what is being
asked — and puts that in front of the model that answers. The bot can do the
same thing: `tests/live_context_model.py` writes the context and compares the
answers with and without it, on the real room, at the moments the room
complained about.

Measured with the whole room in front of it (about **42,000 tokens**, which is
what the room costs once the tool machinery is out and the near-identical
answers are cleaned):

| the moment | without the context | with the context |
|---|---|---|
| "what does she mad about" | she's sulking, and that is all | the same, plus the déjà vu and the waiting 10+ hours |
| "Did u read all my message" | "yeah, i've read them. i'm here" | "no, i don't read every single message" — **worse** |
| "whats that smirking" | the dictionary answer | the dictionary answer |

Better on one, worse on one, unchanged on the third — for an extra 400-token
call in front of every turn. It does not earn it, so it is a measurement
harness and not a feature. The turns the room complained about are fixed by
the room being whole, named, and in order; that is the part that was actually
wrong.

## Commands

| Command | Description |
|---|---|
| `!ask <question>` | Ask the agent anything |
| `!research <topic>` | Start a long background research job (up to 100 steps) |
| `!agent <name> <topic>` | Delegate to a specialist agent (`research`, `analyze`, `code`, `explore`) |
| `!agents` | List the specialist agents |
| `!jobs` | List background jobs |
| `!cancel #3` | Cancel a running job |
| `!run [lang] <code>` | Run code in the sandbox (default `python`) |
| `!calc <query>` | Compute with WolframAlpha |
| `!search <query>` | Search the web |
| `!remember <key> <value>` | Store a fact about yourself |
| `!recall <key>` | Recall a stored fact |
| `!forget <key>` | Delete a stored fact |
| `!listfiles [dir]` | List files in the workspace |
| `!sendfile <path>` | Send a workspace file to Discord |
| `!chatmode on\|off` | Toggle auto-reply to every message in this channel |
| `!test_piston` | Check the code sandbox is working |

Mentioning the bot (`@Bot hello`) or DMing it also works. `!chatmode on` makes
the bot reply to every message in a channel without needing a mention.

### And the hang was in `connect()`, not `login()`

After bounding the login the live bot showed the same dead signature a
different way: `login_tries: 0`, no `on_ready`, Flask answering, no report —
eight minutes and counting. `login()` had succeeded and `connect()` was
hanging, because it builds its websocket the same timeout-free way.

So both halves are bounded now: `login()` at 90s and `connect()` at 90s, and
a hang in either restarts the process and says so in the changelog. The
watchdog's patience for "never got connected" dropped from thirty minutes to
six, because a connect that has not finished in ninety seconds is not going
to.

### Flat layout, deliberately — and the 90-second kill

The project was reorganised into a `lain/` package, and the deploy broke:
the pushed tree had no `requirements.txt` and no root `main.py`, while
Render's service still runs `python main.py`. The build failed and the old
version kept serving, which is worse than not reorganising. So the flat
layout is back: the modules at the repository root, `python main.py`,
`pip install -r requirements.txt`. Reorganisation can be redone later as
one verifiable pass behind the tests; reliability first.

That same deploy window hid the real outage. The login fix from the 429
incident had grown into a second bug: `await asyncio.wait_for(
bot.connect(), timeout=90)` — but `connect()` blocks for the *lifetime* of
the gateway by design, so the timeout cancelled a perfectly healthy
connection every 90 seconds, the process exited, Render restarted it, and
the cycle repeated. Live signature: `/health` flapping
connected/not-connected every few minutes with `login_tries: 0` (each fresh
process connected in one try, then got killed by its own timeout).

Two companion bugs made it worse:

- `await bot.close()` between login attempts. Verified against a real
  client: after `close()`, a second `login()` always raises
  `RuntimeError: Session is closed`; a retry *without* closing works. The
  teardown guaranteed the second attempt died as a "permanent" error.
- The watchdog's never-connected branch referenced `login_timeout`, a
  local of `_run_bot`, so it raised `NameError` every poll and was
  swallowed by its own `except` — dead code in both directions. And the
  status page read `LAST_LOGIN` via `from main import LAST_LOGIN`, which
  under `__main__` loads a *second* copy of the file, so `login_tries`
  was hardwired to 0 and hid every failure pattern.

The supervisor now bounds only *time-to-ready* (`wait_until_ready`, 300s),
lets a ready connection run unbounded (discord.py reconnects internally),
retries the login in-process with backoff and never closes between
attempts, reports each outage and recovery to `#changelog` once, and
exits for a fresh client only when `connect()` actually ends — spaced by
a backoff first, so restarts cannot hammer Discord. The watchdog is a
reporter only: it measures how long the outage has lasted and says so in
the changelog at most every half hour; it never kills a process that is
legitimately waiting out a backoff.

Verified with a fake client (no gateway involved): a healthy connection
outliving the ready-timeout is not cancelled, a transient login failure
retries with zero `close()` calls, and outage + recovery are both
reported. `tests/test_handler.py` pins all of it.

### No outbound typing indicator, and sends that survive a ban

The outbound typing indicator is deleted. It was not doing detector work —
the *inbound* typing signal is (`on_typing` + `typing_user`/`typing_room`
in the classifier prompt) — and the outbound one was actively harmful
during the 2026-12-16 outage: discord.py's `Typing.__aenter__` awaits
`send_typing` directly, so a Cloudflare 429 there aborted the whole answer
before the model was called (four replies died in 13 seconds at 06:04 UTC),
and its loop kept firing invalid requests into the same ban bucket.

Sends now retry through a ban instead of dying on it. Every chunk goes
through `_send_with_retry`: a 429 waits out `Retry-After` (or 5s/30s/90s
when Discord sends none, capped at 180s a wait, four attempts) and records
a process-wide cooldown that catch-up checks and pauses during. The
warning message that used to follow a failed send is skipped on a 429 —
during a ban it is one more invalid request against the same bucket.

The ban itself is Discord's Cloudflare IP limit: 10,000 invalid responses
(401/403/429) in ten minutes from one IP, blocked for about an hour. Our
token logs in fine from a local machine (`200 lain2`); Render's shared
egress IP is the scarce resource. The code can only be a good citizen
during it — few attempts, long waits, nothing else hammering REST — which
is what the supervisor and this send path now do.

Verified with a fake client: a send that 429s twice is delivered on the
third attempt, and no `.typing()` call remains in `main.py`.

### The bot reaches Discord through a WARP tunnel, not Render's shared IP

Render's free tier shares one outbound IP among thousands of tenants, and
Cloudflare rate-limits that IP by address - so the bot gets 429s it has
done nothing to deserve and drops off Discord for minutes at a time. The
fix is a different egress IP, and the free way to get one is Cloudflare's
own WARP network: a userspace WireGuard client runs inside the container
(`wireproxy`, a static Go binary - no kernel support, no root), and all
of the bot's Discord traffic goes out through it.

* `start.sh` starts the tunnel before the bot and waits for it to listen.
* The tunnel's private key is a Render secret (`WARP_PRIVATE_KEY`); the
  public parameters live in `render.yaml`. Nothing is committed.
* `main.py` probes the tunnel at startup (`_resolve_discord_route`):
  one unauthenticated call to Discord's public gateway endpoint through
  the proxy. If it answers 200 the bot routes Discord through the
  tunnel (`/health` shows `route: warp`); if not, the bot falls straight
  back to the direct route it has always used - a broken tunnel can
  never leave the bot worse off than before.
* Discord's edge is Cloudflare, so this is not a guarantee - but an IP
  shared by machines innocent of abuse is better than one shared with
  thousands of other bots.

### The typing indicator is back, in the shape that cannot abort a reply

It was deleted once, and rightly: `async with channel.typing()` runs a loop
inside a context manager, and when the turn it wrapped was cancelled - as a
turn is when the room moves on - the loop's own call could raise, and the
answer died with it. During Discord's Cloudflare ban on 2026-12-16, four
replies in thirteen seconds each died on a 429, and every typing POST is one
more request against that same banned endpoint.

So it is back as `discord_utils.typing_while`: one `trigger_typing()` per
eight seconds from a task of its own, never a context manager around the
reply, every call guarded, and the task cancelled in its `finally` - before a
single message is sent. It does not run at all while the process knows
Discord is backing it off (`rest_cooldown()`), and `OUTBOUND_TYPING=0` turns
it off without a deploy. The moment the bot speaks unprompted is typed the
same way, so the room is not left watching a silent channel while the
sentence is being written.

Behavioural tests, not just pins: the beats start on enter, stop the instant
the reply is done, a refused typing call never reaches the reply, not a
single POST is made during a ban, and the switch is a switch. 97/97 in
`test_handler.py`.

### And a background job starts right away

`JOB_QUIET_SECONDS` was 3600 - the room's own old rule ("after everyone is
done and no one talking for like an hour, start working background job").
The new instruction is the opposite: "do all the job as is, dont have to
wait an hour". So zero is the default now and `start_agent_task` spins
immediately; the hour is still there as an env var for anybody who wants
the quiet-window behaviour back, and the wait path is tested with the
switch on rather than deleted.

### The model can read a page now, not just a snippet

Search used to hand the model 3000 characters of the top of a page. The bot
has two new tools from the hosted Web Scraper MCP
(webscrapermcp.com): **`web_fetch`** reads one public page in full as clean
Markdown with its title, description and links; **`web_links`** maps a site
(up to four pages) so the second read is the page that matters rather than
the first URL that was guessed at. Answers are bounded at 12000 characters
and cached for a quarter of an hour - the credits are finite, so a page read
twice is one call - and the tools say plainly when the key or the credits
are missing. `WEB_SCRAPER_API_KEY` is in `render.yaml` as a secret, the
prompt teaches the model when a snippet is not enough, and 20/20 offline
checks in `tests/test_tools.py` cover the formatting, the bound, the cache,
the failures and the routing.

### And one return path had seven values where five were expected

The tick error that kept appearing in the logs — `too many values to unpack
(expected 5, got 7)`, live since 2026-12-10 — was one return statement in
`decide_moment`: the below-floor path returned
`("", "", "", score, why, 0, "")`. A blind patch that threaded the score
through the returns had appended `, 0, ""` to a tuple that already had five
values. It only fired when a decision scored below the floor, so most ticks
were fine and the failing ones looked like noise.

It also hid behind a broken harness: `test_proactive.py` had no summary or
exit code at all, so its FAIL lines never failed the suite — which is how
5 stale pins (the removed overlap check, the old floor of 4, the old
reads wording, the old QUIET-chain semantics) sat green for days. The
summary now runs at the very end and exits nonzero, the stale pins assert
the current design, and a regression test exercises the below-floor return
directly: 188/188 checks, genuinely gating.

### The relational graph was removed (2026-12-16)

Graphiti was wired in, measured on the room's own messages (11 entities, 7
facts from 6 messages), and then removed at the room's instruction. The
measurement is why: **282 seconds per message** of LLM extraction, a
background thread rebuilding from an ephemeral file on every deploy, and a
second memory store competing with the conversation it was meant to support.
The flat `memories` table (embeddings + `match_memories`) already answers
"what does the room remember about X" in one vector search.

Removed: `graph_memory.py`, the per-message ingest in `_store_room_message`,
the startup backfill and announcement, the status-page line, and
`GRAPH_MEMORY` from `render.yaml`. The sections above that describe the
graph are kept as the record of when it was live; this one supersedes them.

### Background research jobs

The bot decides for itself when a request needs deep work. Ask it to "deep
research" something, or ask for a report, analysis, or comparison, and it
starts a background job instead of answering in one pass:

```
you: can you do a deep research on Alphabet's financial position if the AI bubble bursts?
bot: A deep research job on Alphabet's financial position and AI bubble exposure
     has started. The report, with sources and a verdict, will be posted here.
⏳ Job #1 started — Alphabet/Google's financial position
-# step 4 of 100 · 2m14s elapsed · 🔍 Searching the web...
📄 report_1.md  📄 report_2.md
```

The job runs in the background while you keep chatting, reports progress as a
small grey line every 100 seconds, writes its report to markdown files as it
goes, and delivers those files as attachments when it finishes.

Every specialist agent gets 100 steps. If a job does use them all up, the
agent is asked for a final summary before it stops, so the work it did is
never thrown away.

You can also start one explicitly with `!research <topic>`, list them with
`!jobs`, and stop one with `!cancel #3`.

Jobs use a larger step budget and token limit than an interactive reply, so
they can dig much deeper. Quick questions, math, and simple lookups are
answered directly without starting a job.

### Scheduled messages

Damian can set a message to go out at a time:

```
!schedule 8:00 daily to jade: chào em, ngủ đi
!schedule 20:00 weekdays to jade: standup in #model
!schedule 14:30 once to jade: nhắc em đi học
!schedule list
!schedule clear s123
```

Times are Vietnam's, written out (UTC+7, no DST) rather than read off the
container, so a schedule does not shift by an hour when a service moves. A
bare hour is a 24-hour one; `8pm` works too.

The message goes privately to the person unless a room is named, and **it
carries their tag either way** — in a room so the line is visibly theirs, in
a DM so the top of a scheduled reminder is a message to them and not just a
bare line from the bot.

#### Once

Every schedule used to repeat, so a one-off reminder meant setting something
and then remembering to clear it. `once` is a day specification of its own:

```
!schedule 14:30 once to jade: nhắc em đi học
```

It goes out at the next time that clock time comes round, and then **the row
is deleted** — not marked, deleted. A row left behind with a fired mark on it
is a row somebody has to remember to clear, which is the whole thing `once`
exists to avoid. Set for 14:30 at eleven in the morning it fires that
afternoon; set at quarter past it fires tomorrow, which is the same rule every
other schedule follows and the one that never surprises anybody twice.

A repeating schedule is untouched by any of this: it still fires once a day,
still keeps its mark, still has to be cleared by hand.

Who a schedule is for is a fact, not a guess: the command says "to jade", and
the tag and the ping list are both built from that. The tag is not read back
out of the message's own words to decide whether to ping her — that is
guessing at something already known, and a private message used to go out
with no tag on it at all.

The server-wide pings never survive: only the person the schedule is for may
be pinged by it, and a message that quotes somebody else's `@everyone` does
not wake the room. A schedule fires once a day, and the mark that says it
has gone out is kept in the database, so a restart inside the grace window
does not send it twice.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entrypoint: Discord bot setup, commands, event handlers |
| `config.py` | Environment configuration and provider clients |
| `agent.py` | The agent loop: prompt, context assembly, tool dispatch |
| `context.py` | Context management: rebuilding history, sizing it, summarising it |
| `tools.py` | Tool schemas and implementations (WolframAlpha, search, files, verify) |
| `agents.py` | Specialist agent registry (research, analyze, code, explore) |
| `jobs.py` | Background job runner |
| `sandbox.py` | Sandboxed code execution via Daytona |
| `storage.py` | Supabase persistence (history, facts, chat mode) |
| `memory.py` | Semantic long-term memory (embeddings, extraction, retrieval) |
| `vision.py` | Downloads Discord attachments for the vision model |
| `discord_utils.py` | Message splitting, sending, and math rendering |
| `mathrender.py` | LaTeX → Unicode text, and message-level math processing |
| `latex_render.py` | LaTeX → PNG via KaTeX + MathJax |
| `render/` | Node renderer script and npm dependencies |
| `diagrams.py` | Node/edge spec → Excalidraw sketch, with grid layout |
| `excalidraw_render.py` | Excalidraw JSON → PNG |
| `supabase_memory.sql` | Creates the `memories` table and its search function |
| `verify_memory.py` | Checks that long-term memory is working, end to end |
| `requirements.txt` | Python dependencies |
| `.env.example` | Copy to `.env` and add your keys |
| `render.yaml` | Render service definition (optional) |
| `audioop.py` | Stub so `discord.py` imports on Python 3.13+ |

## Local setup

1. **Create the environment file**
   ```bash
   cp .env.example .env
   ```

2. **Fill in `.env`** — see [Configuration](#configuration) below.

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run**
   ```bash
   python main.py
   ```

## Configuration

| Variable | Required | Description |
|---|---|---|
| `DISCORD_TOKEN` | yes | From the [Discord Developer Portal](https://discord.com/developers/applications) |
| `NVIDIA_API_KEY` | yes* | NVIDIA NIM key — <https://build.nvidia.com> |
| `NVIDIA_MODEL` | no | Defaults to `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| `GROQ_API_KEY` | no | Groq fallback key — <https://console.groq.com> |
| `GROQ_MODEL` | no | Defaults to `qwen/qwen3.8-27b` |
| `TURSO_DATABASE_URL` | yes | Turso database URL (`https://<db>-<org>.turso.io`) |
| `TURSO_AUTH_TOKEN` | yes | Turso database-scoped token (`TURSO_KEY` accepted as an alias) |
| `DAYTONA_API_KEY` | no | Enables the code execution sandbox — <https://daytona.io> |
| `LANGSEARCH_API_KEY` | no | Enables web search — <https://langsearch.com> |
| `WOLFRAM_APP_ID` | no | Enables WolframAlpha — <https://wolframalpha.com/api> |
| `EMBED_MODEL` | no | Embedding model for semantic memory — defaults to `nvidia/nemotron-3.5-embed-1b` |
| `MEMORY_MIN_SCORE` | no | Relevance floor for memory retrieval — defaults to `0.15` |
| `NODE_BINARY` | no | Path to `node` if it is not on `PATH` (needed for math rendering) |
| `KAGGLE_API_TOKEN` | no | Kaggle API token — enables the Kaggle compute and dataset tools. It must be allowed to run kernels, not just to read datasets |
| `CODE_BACKEND` | no | Which backend the `code` tool uses: `daytona`, `kaggle` or `both` (default). `both` means the sandbox when `DAYTONA_API_KEY` is set and Kaggle when it is not |
| `FULL_HISTORY` | no | Give the model the whole room instead of a window of it — default `0` |
| `MODEL_DECIDES` | no | Let the answering model decide whether a message is for it — default `0` |
| `PERSON_ROWS` | no | How much of a person's own scope is read alongside a room — default `120` |

\* At least one of `NVIDIA_API_KEY` or `GROQ_API_KEY` must be set. If both are
present, NVIDIA is used first and Groq takes over if NVIDIA errors.

### Supabase tables

Create these three tables in Supabase (SQL editor):

```sql
create table conversation_history (
  id            bigserial primary key,
  user_id       text not null,
  role          text not null,
  content       text default '',
  created_at    timestamptz default now(),
  tool_calls    jsonb,
  tool_call_id  text,
  name          text
);
create index on conversation_history (user_id, created_at desc);

create table user_facts (
  id            bigserial primary key,
  user_id       text not null,
  fact_key      text not null,
  fact_value    text not null,
  updated_at    timestamptz default now(),
  unique (user_id, fact_key)
);

create table chat_mode (
  id            bigserial primary key,
  channel_id    text not null unique,
  enabled       boolean default true,
  created_at    timestamptz default now()
);
```

And a fourth, for long-term semantic memory — run
[`supabase_memory.sql`](supabase_memory.sql) (it enables the `vector`
extension, creates the `memories` table and the `match_memories` search
function):

```sql
create extension if not exists vector;

create table if not exists memories (
    id         bigserial primary key,
    user_id    text        not null,
    kind       text        not null default 'fact',
    content    text        not null,
    embedding  vector(2048),
    created_at timestamptz default now(),
    unique (user_id, content)
);
```

## Discord Developer Portal settings

1. Go to **Bot** → **Privileged Gateway Intents**
2. Enable **Message Content Intent** (required to read messages)
3. Save changes

## Deploy to Render (Free Web Service)

1. Push this folder to GitHub.
2. [Render Dashboard](https://dashboard.render.com/) → **New → Web Service**
3. Connect GitHub → select your repo
4. Settings:
   - **Runtime:** Python
   - **Build Command:**
     ```bash
     curl -fsSL https://nodejs.org/dist/v20.18.0/node-v20.18.0-linux-x64.tar.xz | tar -xJ -C /opt && export PATH=/opt/node-v20.18.0-linux-x64/bin:$PATH && node /opt/node-v20.18.0-linux-x64/lib/node_modules/npm/bin/npm-cli.js install --prefix ./render --no-audit --no-fund && pip install -r requirements.txt
     ```
   - **Start Command:** `python main.py`
   - **Instance Type:** Free
5. **Environment Variables** (in the Render dashboard, not `.env`):
   `DISCORD_TOKEN`, `NVIDIA_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`,
   and optionally `GROQ_API_KEY`, `DAYTONA_API_KEY`, `LANGSEARCH_API_KEY`,
   `WOLFRAM_APP_ID`, `EMBED_MODEL`.
   Also set `NODE_BINARY=/opt/node-v20.18.0-linux-x64/bin/node`.
6. **Before you deploy**: run `supabase_memory.sql` in the Supabase SQL
   editor, or long-term memory will stay off.

> **Node is not optional.** The math renderer is a Node script (KaTeX +
> MathJax). If the build command above is left as plain
> `pip install -r requirements.txt`, Node is never installed and the bot
> silently falls back to matplotlib's mathtext — which cannot typeset
> `\begin{aligned}`, `\begin{cases}` or any other multi-line environment, so
> equations come out as raw LaTeX. The bot prints whether the proper
> renderer is in use when it starts; check the Render logs for
> `math renderer: KaTeX + MathJax` (good) or `math renderer: matplotlib
> fallback` (Node is missing).

### Local setup for math rendering

Math needs Node.js. From the project folder:

```bash
cd render && npm install && cd ..
```

Then set `NODE_BINARY` if `node` is not already on your `PATH`:

```bash
export NODE_BINARY=$(which node)
```

### Keep it awake

Render free web services sleep after ~15 minutes of inactivity.

1. Get your Render URL (e.g. `https://your-bot.onrender.com`)
2. Create a free monitor at [UptimeRobot](https://uptimerobot.com)
3. Type: **HTTP(s)**, URL: `https://your-bot.onrender.com/`, Interval: **5 minutes**

## License

MIT
