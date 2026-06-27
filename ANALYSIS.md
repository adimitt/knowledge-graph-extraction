# ORV Companion — Q&A Performance Analysis

Measured 2026-06-26, after the live demo round (~50 tester questions) and the
feedback-driven retrieval fixes. Dataset: full novel (551 chapters), ~1,980
entities, ~2,360 events.

Performance is measured at **three layers**, because they answer different
questions and have different trust levels.

---

## Layer 1 — Controlled precision (the trustworthy number)

37 golden questions with known-correct answers, scored by deterministic checks
(no LLM judging). This is the only layer where "precision" is literal: each
check is a labelled pass/fail.

| Check | Pass rate | What it verifies |
|---|---|---|
| `intent` | 14/14 — 100% | question routed to the right handler |
| `entities` | 28/28 — 100% | entity names resolved correctly (incl. misspellings) |
| `graph_nonempty` | 16/16 — 100% | the graph returned facts when it should |
| `any_of` | 31/31 — 100% | answer contains an acceptable key fact |
| `must_include` | 2/2 — 100% | answer contains a required fact |
| `spoiler_safe` | 2/2 — 100% | nothing leaked past the spoiler boundary |
| `refuse` | 34/35 — 97% | refused when (and only when) it should |
| **Overall** | **36/37 — 97%** | |

The single `refuse` miss is a **borderline misspelled query** that flips on
generation variance (temperature 0.3); it passes 3/3 on re-run. The retrieval
and routing layers are fully deterministic and score 100%.

**Frontier set (4 known-hard finale cases): ~2/4.** These are questions where
retrieval is correct but the LLM mis-reasons over the novel's metafictional
ending. Tracked separately so the gate above stays a clean regression signal.

---

## Layer 2 — Operational health on real traffic (proxy metrics)

The ~50 real tester questions have **no ground-truth labels**, so precision
can't be computed. These are *health proxies* — how often each retrieval stage
fired — not correctness.

| Metric | Rate | Reading |
|---|---|---|
| entity resolved | 84% | question tied to a known entity |
| graph-grounded | 70% | structured graph facts returned |
| semantic-event used | 72% | meaning-based event retrieval fired |
| vector summary used | 78% | narrative summary retrieval fired |
| raw passages used | 80% | coarse-to-fine Stage-2 fired |
| looks-like-refusal | 10% | answer hedged / declined |
| avg context lines / answer | 46.5 | breadth of evidence fused per answer |

**Intent mix:** entity_profile 54% · event_history 36% · semantic 6% ·
arc_scoped 2% · relationship 2%. Testers overwhelmingly asked "who/what is X"
and "what did X do" — the graph-backed paths.

---

## Layer 3 — Real-world error signal (user feedback)

The in-app feedback form is a **problem-reporting channel** ("Wrong or
incomplete?"), so it captures errors, not the correct base rate.

- **11 flags** across ~50 tester questions; all 11 marked *incorrect* (no
  "correct" confirmations were submitted).
- **Heavily skewed toward the finale**: ~6 of 11 concern the last ~chapter
  (the 49/51 split, Oldest Dream, author reveal) — testers deliberately
  stress-tested the hardest, most metafictional content.

So the 22% flag rate is an **adversarial worst-case on the hardest content**,
not typical performance. Diagnosis of the flags (see git history) showed the
correct facts were *in the retrieved context* for most — the gap had moved from
**retrieval → LLM synthesis** on intentionally-ambiguous material.

---

## Where errors cluster, and what's next

| Cause | Status |
|---|---|
| Finale summaries truncated mid-sentence | **fixed** (sentence-boundary clip) |
| Internal citation marker leaking into answers | **fixed** (real chapter labels) |
| "What happened in chapter N" not fetched by number | **fixed** (direct fetch) |
| Vocabulary mismatch ("splits" vs "sacrifices memories") | **improved** (recall 8→12) |
| Overloaded names ("company", "the novel", "colleague") | next ingest — typed edges + disambiguation |
| LLM mis-synthesis of the metafictional ending | needs a stronger model or accept as residual |

**Headline:** controlled precision is 97% (100% on every retrieval/routing
check); real-world errors are concentrated on the single hardest chapter of the
book and are now a model-reasoning limit, not a retrieval one.
