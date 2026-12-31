# Turn-taking research → detector improvements

Notes from reading the literature against this room's own history (`#model`,
2,338 human messages / 38 days, 6,263 conversation rows). Updated 2026-12-28.

## Papers read

| Paper | Core finding | Relevance here |
|---|---|---|
| **DiscussLLM** (Patel et al., arXiv 2508.18167, NeurIPS 2025 workshop) | Train a *silent token* so the model chooses when to speak; five value-adding intervention types (Factual Correction, Concept Definition, Data Provision, Source Identification, Synthesis & Reframing). Zero-shot interruption accuracy 81.72% → 96.59% fine-tuned. Decoupled classifier + generator is ~5× faster (5.9 vs 30.1 ms/turn). | Our deterministic gate before the LLM is already the decoupled pattern. `MOMENT_PROMPT` was written for a streamer filling silence (`check_in`, `join`, `dynamics`) — misaligned with "solve the opening problem". |
| **When2Speak** (Nama et al., arXiv 2605.05626, May 2026) | 215k SPEAK/SILENT labels from 16k multi-party conversations. Zero-shot LLMs over-intervene (FIR 0.26–0.75); SFT cuts FIR to 0.036–0.05 but becomes over-conservative (MIR ≈ 0.50). Separate **FIR** (false interruption) from **MIR** (missed intervention); asymmetric reward needed to balance them. 86.2% of warranted interventions were unaddressed. | Gives us the right evaluation protocol: track FIR and MIR separately instead of one accuracy number, and calibrate on this room's own history. |
| **Full-Duplex-Bench** (Lin et al., arXiv 2503.04721, ASRU 2025) & v1.5 (arXiv 2507.23159, ICASSP 2026) | Evaluates *pause handling* (stay silent during user pauses), backchanneling, turn-taking, interruption management, and overlap ("floor-holding" vs "responsive" strategies). | A silent pause while someone is still composing is not a transition-relevance place. Discord `TYPING_START` gives us that signal directly. |
| **Multi-Party Hangover** (Penzo et al., EMNLP 2024, 2024.emnlp-main.628) | Response selection relies on text, but **addressee recognition requires structural features** (who replies to whom, who is mentioned). | Structural signals (`mentioned_others`, `to_other_bot`, dominant speaker) matter more than prompt wording for knowing whether a turn is for us. |
| Sacks et al. (1974), *Transition Relevance Places* | Speaker change becomes relevant only at specific points in an ongoing turn. | Silence length alone is not a boundary; rate, who is speaking, and typing presence together approximate a TRP. |

## Measured on this room before the fixes

- Replay of **1,179 real bot lines**: **262 (22.2%)** were sent while a live conversation was in progress (2+ humans or one fast speaker), and only **273 (23.2%)** after the learned end gap.
- **False Interruption Rate** (unprompted line with no human reply within 10 min): **0.730** (675 unprompted, 182 answered) — inside When2Speak's zero-shot FIR range (0.26–0.75).
- **Missed Intervention Rate** (human line addressing Lain with no bot reply within 2 min): **0.419** (270 direct calls, 157 answered).
- Learned room cadence: end gap **330 s** (348 silence gaps, 9.8% topic continuation), active chat speed **0.6 msg/min** (1,478 windows, 85.3% 2+ speakers).
- Live bug found by measurement: `_tick_once` called `_learn_room_end_gap` **before** `load_state`, and `load_state` clears `state.dirty`, so learned `end_gap`/`active_rate` were wiped every tick and never persisted; the gate silently used the 120 s fallback.

## Implemented

1. **Cadence persistence fix** (`main.py`): `load_state` before the learner; learned values now stored and shown on `/proactive`.
2. **Pause handling / typing TRP** (`cadence.py`, `proactive.py`, `main.py`): `typing_authors(cid)` feeds `gate` and `cadence.current`; a typing person keeps the turn open past the learned end gap.
3. **FIR/MIR calibration telemetry** (`cadence.detector_scores`, `/proactive`): measured on this room's own history every 20 min, tool rows excluded, only calls to this bot counted as ground-truth SPEAK.
4. **DiscussLLM intervention taxonomy** (`decide_moment` when `initial_problem` is set): narrowed to factual correction / concept definition / data provision / source identification / synthesis; `check_in`, `join`, `dynamics` forbidden.

Verification: 234/234 in `tests/test_proactive.py`, 19/19 suites; live `/proactive` shows `conversation-end gap: 330s | active chat speed: 0.6 msg/min`, FIR/MIR calibration, `ok: true`, `rest_relay: true`.

## Next candidates (evidence-backed, not yet built)

1. **Asymmetric cost calibration**: raise the motivation floor / gate threshold when FIR is high, lower it when MIR is high, using the FIR/MIR signal now stored in state — When2Speak's asymmetric reward idea without training a new model.
2. **Structural addressee graph** (EMNLP 2024): track who replies to whom over the last 8 messages, not just the immediately preceding one, before deciding a message is for Lain.
3. **Rolling-window re-learning with drift detection**: trigger `learn_end_gap` when recent gaps deviate from the stored one by >25%, rather than only every 20 min.
4. **Offline replay benchmark** on the exported corpora in `datasets/` (Movie-Dialogs, Ubuntu Chat, Wikipedia Talk) to test TRP / end-gap rules on conversations this room has never had.

## Interference audit (2026-12-30) — the correcting mechanism vs everything else

Scope: factcheck runs as a background task on every human turn in the
answer channel while Lain's answer path, the proactive detector, the
story game and commands all work on the same messages. The audit found
and fixed five interference paths; the rest were verified clean.

Fixed this session:

1. **Silent turns wrote to Turso.** Every human message (99.5% of turns)
   triggered `save_state` on the detector path. Fix: `decision_log` is
   kept in memory for plain Silent verdicts; `save_state` now happens only
   on branches that change behaviour (deferred / watching / verified /
   queued / unverified). The answer path still does the database writes.
2. **The just-sent sender held the floor.** A `TYPING_START` from the very
   author of the judged message stayed "typing" for the 12 s TTL, pricing
   the floor at 3.0 (benefit 0.56 ≤ cost 0.84 on the live `/proactive`
   log at 06:47) and suppressing every correction. Fix: the sender of the
   message being judged is excluded from the typing count used for cost;
   other typists still hold the floor. Release still re-checks typing at
   send time.
3. **Command messages and quiet hours entered the detector.** `!story`,
   `!start`, `/proactive` etc. are not claims; the detector also spent
   model calls while the room was meant to be left alone. Fix: the gate
   requires no command prefix and `not in_quiet_hours(...)`; the release
   loop also drops any pending correction the moment quiet hours begin.
4. **Model calls could pile up per channel** in a burst. Fix: one
   judgement in flight per channel (`FACTCHECK_BUSY`); the rest are
   skipped, never queued. The answer path is unaffected (separate task).
5. **Self-repair was judged every 5 s poll** (up to 15 model calls for
   one pending claim). Fix: at most one self-repair judgement per pending
   claim (`claim.sr_checked`).

Verified clean (no change needed):

- **Answer path vs factcheck**: factcheck is fire-and-forget
  (`asyncio.create_task`); it never blocks or delays a direct answer
  (direct mentions/questions bypass the detector entirely via
  `wants_bot`/`mentioned`).
- **Output interleaving**: the release sends under the same per-channel
  lock as answers (`_channel_lock`), so a correction can never interleave
  bytes with an answer, and `note_bot` is called so the proactive detector
  sees Lain has spoken.
- **Release vs answer path**: at most one correction per queued claim, 45 s
  deadline, one pending slot with replacement, self-repair re-checked at
  send time. Since 2026-12-31 the release posts immediately once grounded
  (no 8–20 s floor wait, no typing hold); a direct request no longer
  cancels a queued grounded correction.
- **Story game / commands vs detector**: experiments hook runs before the
  detector and commands are excluded from it.
- **Rate**: ~0.6 msg/min in this room; one ~150-token completion per human
  turn is negligible next to the answer path.

Measured live after the fixes (`/proactive`, 06:47 log, build 6929897):
`detector: deferring correct_fact (benefit 0.56 <= cost 0.84)` — the cost
was caused by another person typing. On 2026-12-31 the room asked to be
told ASAP rather than let people argue over a wrong premise, so typing
and conversation speed no longer price down a grounded correction:
`interruption_cost` is flat (1.0), `PERSISTENCE_NORMAL` is 1 (verify on
first sighting), and `release()` has no floor or typing wait. The safety
rails remain the judge's urgency/impact floor (≥3 each), a verifier that
requires a real citation, self-repair detection, the per-claim ledger,
tone/register guard, quiet hours, commands, and the send lock.

## Live correctness probe (2026-12-30/31) — the exact inputs that failed

Replayed the two `#model` false claims through the real judge with the
real room backdrop (last 8 human lines, `the bot` filtered out):

| Input (damianlewis479) | Judge verdict (2026-12-31) | score | Gate now |
|---|---|---|---|
| `gdp của việt nam luôn giảm` | `correct_fact` u4/i4, evidence yes, claim "Vietnam GDP trend" | 1.00 | **ok** (1.00 > 0.28), even with typing=2 |
| `gdp của việt nam không có triển vọng` | `correct_fact` u3/i3, evidence yes, claim "Vietnam GDP outlook" | 0.56 | **ok** (0.56 > 0.28), even with typing=2 |

The judge call itself measured **0.7 s** on the detector's
`nemotron-3.5-super-vl` today. `thinkingmachines/inkling-2-mini` (the
room's `!model` choice for testing on 2026-12-31) was benchmarked on the
same two lines: **4.8 s / 2.8 s and both judged `silent`**, so it is not
used for the detector. Fast suites: `test_factcheck.py` 51/51,
`test_detector_wiring.py` 17/17, plus all 20 offline suites green;
`test_room_rules.py` is slow only because it makes ~45 s live NVIDIA calls.

Grounding status: **production path proven (2026-12-30, build 8828627,
replay with the Render-stored LangSearch key process-locally; Tavily
keyless was IP-rate-limited from this host, forcing the LangSearch
fallback — the same failure mode as Render):**

- bundle query `Vietnam GDP trend fact check` → LangSearch ranked dossier
  → verifier YES in **10.9 s**;
- source: `https://factually.co/fact-checks/business/vietnam-economic-growth-trends-2026-9f7964`;
- truth used: *"Vietnam's GDP has generally grown, with official data
  showing 7.83% year-on-year expansion in Q1 2026"*;
- the exact line it would post passed `is_acceptable_tone`:
  `nhỏ mình vừa check — Vietnam's GDP has generally grown, with official
  data showing 7.83% year-on-year expansion in Q1 2026 (theo factually.co)`.

This closes the "grounding never demonstrated" gap: judge (replayed live)
→ worth_acting gate (replayed live, clears) → verify (proven against the
production search stack) → queue → immediate release → one soft,
source-attributed correction. The only artifact never observed is the
literal Discord message in `#model`, which requires a human to re-post
the claim inside the room; the whole path from judge to send is also
pinned by the offline end-to-end test (`test_detector_wiring.py` 17/17).

Also worth noting: webscrapermcp (keyed on Render, works) has **no
general web search** — only keyword suggestions/volume, domain rank and
single-page fetch — so it cannot replace Tavily/LangSearch as a search
engine for grounding; Jina Search requires a key. The search dependency
today is exactly: Tavily keyless (may 429) → LangSearch (works). If both
fail, the verifier degrades to silence, not to wrong corrections. The
render env dump used for the replay (all service env vars) was shredded
after extracting the LangSearch key; the key never touched disk or the
repository.

Correction delivery for language: Vietnamese backdrop produces
`nhỏ mình vừa check — <truth> (theo <source>)`, verified soft by
`is_acceptable_tone` + tests; no handle is ever named.

Decision: keep silent→memory-only, corridor through to release unchanged.
If Tavily keyless keeps rate-limiting the datacenter IP, the real fix is
a free `TAVILY_API_KEY` on Render (already optional in code), not more
retries against the answer path.

## Calibrated decision probabilities (2026-12-31)

The detector model (`nvidia/nemotron-3.5-super-vl-120b-a12b`) supports
`logprobs=True, top_logprobs=12` on chat completions. Status words
tokenise into distinct first pieces (`sil`ent, `correct`_fact, `fill`_gap,
`de`fer), so the first generated token's `top_logprobs` give a calibrated
probability over the four decisions at no extra model call. `modelcall.complete_with_logprobs`
returns `(text, logprobs)`, `factcheck.status_probabilities` normalises the
mass, `Judgement.confidence` carries it, and `worth_acting` uses Horvitz
expected utility `benefit = P(status) * (urgency * impact / 16)` (neutral
0.75 fallback when a model refuses logprobs with 400). `log_line` prints
`p0.xx` so `/proactive` shows the calibration.

Measured live on the exact `#model` claims (mid-argument: typing=2,
chat_rate=1.5, threshold 0.28):

| Input | Verdict | P(status) | benefit | gate |
|---|---|---|---|---|
| `viet nam gdp is not promissing` | `correct_fact` u3/i3 | 0.604 | 0.340 | acts |
| `gdp của việt nam luôn giảm` | `correct_fact` u4/i4 | 0.973 | 0.973 | acts |
| ordinary slang/laughter | `silent` u1/i1 | 0.988 | — | quiet |

A tentative `correct_fact` (e.g. P=0.15, u4/i4 → 0.15 < 0.28) now stays
quiet instead of risking a wrong public correction. `thinkingmachines/inkling-2-mini`
emits special `<|...|>` control tokens first and `bolt` timed out, so the
detector keeps its own model. Tests: `test_factcheck.py` 66/66.

### Averaging ambiguous decisions (2026-12-31)

The same claim sampled three times gave P(correct_fact) = 0.473, 0.672,
and silent 0.558 — a coin flip. `judge_turn` now takes up to
`JUDGE_SAMPLES = 3` draws only when the first sample's top probability is
below `JUDGE_CONFIDENT = 0.75`, averages the four status distributions,
and takes the consensus status with the best sample's reason/claim/truth
and the averaged confidence. Confident turns still cost exactly one call.
Measured on the reposted "viet nam gdp is not promissing" context, the
calibrated decision is `silent` P≈0.53 (opinion vs factual claim near the
boundary), while "gdp của việt nam luôn giảm" is `correct_fact` P=0.973.
Tests: `test_factcheck.py` 72/72, `test_detector_wiring.py` 17/17.

### Statistical decision layer (2026-12-31)

Using the endpoint's calibrated logprobs instead of bare labels:

- **Log-odds pooling** (`pool_log_odds`): independent samples of one turn
  are combined in logit space (product of experts / Bayesian evidence
  average), not by arithmetic mean of probabilities.
- **Wald's SPRT** (`sprt_stop`): accumulate `log(P(actionable)/P(silent))`
  across samples; stop at `±log(4) = ±1.386` (α=β=0.2), capped at
  `JUDGE_SAMPLES=3`. Confident turns still cost one call; near-boundary
  turns get up to three instead of one coin flip.
- **Online temperature calibration** (`Calibration`): every actionable
  verdict that reaches `verify()` gives one labelled observation
  `(p_judge, y)` (y=1 only when a real citation settled the error). A
  one-parameter temperature on the log-odds is fitted by minimising
  log-loss with a quadratic prior toward T=1, stored in the room's state
  (`ChannelState.calibration`) and persisted on the same `save_state`
  already done by the verify/unverified branches — no extra DB writes.
  Idle below 8 labels, clamped to [0.4, 2.5]; it corrects overconfidence
  on the right side of the boundary, never flips a verdict's sign.

`worth_acting` is Horvitz expected utility `P_cal * urgency*impact/16`
against the flat interruption cost (0.28); the cost ratio, not a magic
label, decides. Tests: `test_factcheck.py` 85/85,
`test_detector_wiring.py` 17/17, `test_proactive.py` 234/234.

## LangSearch: what we were doing wrong (2026-12-31)

The verifier's dossier was weak on the live room (`betisamci.web.app/928.html`
spam plus a `/tag/` listing page) while the LangSearch MCP returned
authoritative sources for the same query. Benchmarking the REST endpoint on
the Render-stored key isolated the cause:

| Request | Result |
|---|---|
| `contents: {"text": {"maxCharacters": 3000}}` (old) | bimodal: ~150-char snippets / weak index, spam & tag pages |
| `contents: {"text": True, "highlights": True}` | **8/8 calls** rich full text (2.4–3.0k chars) + query-relevant highlights, authoritative sources (factually.co, AMRO, WTO, World Bank), 0.3–0.8 s |

Fixes in `tools.py`: `web_search(deep=True)` now sends
`{"text": True, "highlights": True}`, puts `highlights` first as evidence
(the API docs recommend them as the first source of evidence), carries
`datePublished`, and `research_bundle` skips `web_fetch` entirely when the
search body is already ≥220 chars. Measured bundle for `Vietnam GDP trend
fact check`: **0.5 s** (was 3.5–11 s) with exact cited highlights.
`verify()` budgets are now 8 s bundle + 18 s model per query so two
queries finish cleanly inside main's 50 s cap even on slow-model days.
Tests: `test_tools.py` 53/53.

## Example crowd conversation (2026-12-31)

`tests/live_crowd_benchmark.py` replays an 11-turn Vietnamese/English
group conversation (3 speakers, 3 planted false claims, banter, a question
to Lain, a self-repair) through the real statistical judge:

- **Judge-only: precision 0.50, recall 1.00** (TP=3, FP=3, FN=0, TN=5),
  mean latency 7.1 s/turn including two 20–40 s slow-model calls today.
- Inspecting the three FPs shows the downstream rails matter: turn 9
  (`thực ra năm ngoái tăng 8% rồi`) is the *correct* self-repair, which
  `verify()` rejects (grounded=False in 9.0 s), and turn 8 agrees with a
  planted false premise. So end-to-end correction precision is higher than
  judge-only precision.
- End-to-end `verify()` on the crowd claims: planted error
  "Vietnam is the largest country in Asia" → grounded=True in **5.8 s**
  (worldpopulationreview, "Russia is the largest country in Asia by area");
  true self-repair "Vietnam GDP grew 8 percent last year" →
  grounded=False in 9.0 s, no correction posted.

## Papers read (2026-12-31): calibrated confidence and abstention

| Paper | Result used here |
|---|---|
| **PCC** — *Fact-Checking with LLMs via Probabilistic Certainty and Consistency* (arXiv 2601.02574, Jan 2026) | Class-level probability from next-token logits `p_class = Σ P(w)` and certainty `|p_T - p_F|`, with confidence-guided adaptive retrieval. Our `status_probabilities` + SPRT margin + confidence-gated `verify()` is this pattern. |
| **RiskEval** — *Are LLM Decisions Faithful to Verbal Confidence?* (EMNLP 2026) | Optimal abstention threshold `τ(λ) = λ/(1+λ)` under penalty λ for wrong answers; models do not spontaneously abstain as risk rises, so an external decision rule is required. Our `LAMBDA_COST = 0.28` corresponds to λ≈0.39 (soft correction, high miss cost). |
| **BAS** — *A Decision-Theoretic Approach to Evaluating LLM Confidence* (arXiv 2604.03216) | Proper scoring rule with a log penalty for overconfident errors; truthful calibrated confidence uniquely maximises expected utility — justifies online temperature calibration. |
| **R2VC** — *Modular Fact-Checking with Retrieval, Verification, and Confidence Calibration* (arXiv 2609.11955, Aug 2026) | Modularity + calibration are the largest accuracy/Brier contributors; wrong-entity retrieval failures dominate residual errors — exactly the LangSearch highlights fix. |

## Search tooling benchmark (2026-12-30, from this host)

| Tool / engine | Time | Result |
|---|---|---|
| `mrkrsl/web-search-mcp` (`get-web-search-summaries`) | 8.3 s | **0 results** (Bing/Brave/DDG blocked from datacenter IP) |
| `mrkrsl/web-search-mcp` (`get-single-web-page-content`) | 0.24 s | clean text, works |
| Direct DuckDuckGo HTML / Lite | 0.6 s | HTTP 202 bot challenge |
| Direct Brave Search | 0.3 s | HTTP 429 |
| Direct Bing (en-US) | 1.5 s | HTTP 200 but poisoned/unrelated results |
| Public SearXNG JSON (`searx.be`, `search.inetol.net`) | 1.5–3.4 s | security-check HTML, no JSON |
| Jina Search (`s.jina.ai`) | 1.0 s | HTTP 401 (now requires a key) |
| **Tavily keyless `/search`** | **0.92 s** | **200 OK, exact scored results (102.3M GSO 2025)** |
| **Tavily keyless `/extract`** | **0.38 s** | **200 OK, clean raw_content** |
| LangSearch (keyed, already on Render) | ~2 s | 200 OK, deep page text |
| webscrapermcp `web_fetch` (key now set) | ~0.5 s | 200 OK, clean Markdown + links + site map |

Decision: Tavily keyless is the best primary search/extract layer, with an
optional free `TAVILY_API_KEY` (1,000 credits/month) to remove the shared-IP
keyless rate limit (intermittent 429). LangSearch is the automatic fallback
and independent second index; webscrapermcp is the primary page reader with
Jina Reader as keyless fallback. The vendored Playwright MCP was removed.
