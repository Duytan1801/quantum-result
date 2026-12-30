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
