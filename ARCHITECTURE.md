# Webnovel Knowledge Engine — End-to-End Architecture

A spoiler-aware Q&A system over a full web novel. It reads the raw book, extracts
a **knowledge graph of events + entities**, and answers reader questions by
**fusing graph facts with semantic search** — using the LLM only at the two
edges (understand the question, write the answer), never to touch the database.

---

## 0. The core principle — a *bounded* LLM

The single most important design decision. The LLM is used for exactly **two
narrow jobs**, and is **structurally prevented** from doing anything else:

```
            ┌─────────────────────────────────────────────┐
  question ─┤ LLM job #1: question  ->  {intent, entities, │
            │             spoiler boundary, event filter}  │
            └───────────────────────┬─────────────────────┘
                                    │  (small JSON, schema-validated)
                    ┌───────────────▼───────────────┐
                    │  DETERMINISTIC CORE            │
                    │  fixed Cypher templates +      │   ← no LLM here
                    │  vector search + budgeting     │
                    └───────────────┬───────────────┘
            ┌───────────────────────▼─────────────────────┐
  answer  ◄─┤ LLM job #2: (retrieved facts) -> prose answer │
            └─────────────────────────────────────────────┘
```

Why it matters (the interview answer): **no text-to-Cypher, ever.** The model
never writes a query, so it cannot hallucinate a relationship, cannot be
prompt-injected into dumping the graph, and cannot leak spoilers by improvising
a query. Every database read is a hand-written, parameterized template. The LLM
sees *facts*, never the schema.

---

## 1. System at a glance

```mermaid
flowchart LR
    EPUB[EPUB book] --> J[chapters_*.json]
    J --> ING[["PHASE A\nIngestion\n(LLM, per chapter)"]]
    ING -->|raw extraction| LOG[(extractions log\nevent-sourced TRUTH)]
    ING --> KB[(Knowledge Bank\nJSON)]
    ING --> CHA[(Chroma:\nchapter summaries +\nentity centroids)]
    LOG --> BUILD[["PHASE B\nReplay + Finalize\n(NO LLM)"]]
    BUILD --> NEO[(Neo4j graph\n— built HERE, once)]
    BUILD --> CHB[(Chroma:\nevent + raw-passage\nembeddings)]
    Q[reader question] --> QA[["PHASE C\nQ&A engine\n(LLM at edges only)"]]
    KB --> QA
    NEO --> QA
    CHA --> QA
    CHB --> QA
    QA --> A[spoiler-safe answer]
```

Three phases: **A** ingests (expensive, LLM, once) and produces the **event log +
Knowledge Bank + chapter-summary embeddings**; **B** builds the **Neo4j graph**
and the event/passage embeddings deterministically by **replaying the event log**
(cheap, repeatable, no LLM); **C** answers questions online.

> **Important — the graph is built in Phase B, not Phase A.** By default
> (`LLM_INLINE_GRAPH=0`) ingestion writes **no Neo4j** — it uses a `NullGraphStore`
> and only produces the event log + KB. The graph is constructed *once*, after
> ingestion, by `build_graph.py` replaying the log. Entity resolution needs only
> the KB + vector store (it never touches the graph), so deferring the graph
> avoids partial-state drift and lets you rebuild the schema for free. Set
> `LLM_INLINE_GRAPH=1` only for an optional *provisional* graph during ingestion
> (debugging / early Q&A).

---

## 2. PHASE A — Ingestion (offline, one LLM call per chapter)

### A.0 EPUB → JSON  (`epub_to_json.py`)
Parses the EPUB spine in reading order, extracts paragraphs per chapter, writes
one JSON file per chapter (`{chapter_no, title, content:[{text}]}`). Pure
parsing, no AI.

### A.1 The chapter loop  (`pipeline.py :: run`)

```mermaid
flowchart TD
    A[sorted chapter files] --> B{already processed?<br/>checkpoint}
    B -- yes --> A
    B -- no --> C[process_chapter]
    C --> D[save checkpoint + novel_state]
    D --> E{chapter % ARC_SIZE == 0?}
    E -- yes --> F[ArcProcessor: roll up arc summary<br/>NovelProcessor: update novel state]
    E -- no --> A
    F --> A
```

Resumable (a checkpoint stores `last_processed_chapter`), self-healing (it
realigns arc/novel state to the checkpoint on start), and fail-safe (any chapter
error → rollback + halt, never a half-written state).

### A.2 One chapter's extraction  (`chapter_processor.py :: process_chapter`)

```mermaid
flowchart TD
    T[chapter raw text] --> R[recovery backup]
    R --> NER["NER pre-pass (GLiNER)<br/>seed candidate entity names\n→ RECALL lever"]
    R --> DIG["entity digest from KB\n→ reuse canonical names (continuity)"]
    NER --> P[build_chapter_prompt]
    DIG --> P
    SCH["event schema (~25 types)\ninjected into prompt"] --> P
    P --> LLM["LLM generate_json\ntemperature=0.0\nPydantic-validated"]
    LLM --> RAW["save RAW extraction\n→ extractions log (event-sourcing)"]
    LLM --> SUM["chapter summary → Chroma\n(summary_collection)"]
    LLM --> EV[process_events]
```

Key levers:
- **NER pre-pass** (`ner_prepass.py`, GLiNER zero-shot) scans the raw text and
  injects candidate names into the prompt — lifts entity *recall* (the LLM tends
  to miss multi-word factions, walk-on characters). The LLM still arbitrates
  type/context and ignores false positives, so it only adds recall.
- **Entity digest** feeds back known canonical names so the model **reuses**
  them across chapters (continuity → fewer duplicates).
- **Schema-constrained decoding**: output must satisfy a Pydantic union
  (`ChapterOutput`), `temperature=0` to suppress invented entities. Trimmed
  schema in the prompt (fewer tokens) but validated against the full union
  (unknown types coerce to `Generic_Event`).
- **Triage** (optional) was a token-saver for small-context models; with a
  large-context model it's off (the static schema prefix is prompt-cached).

### A.3 The event schema  (`event_schemas.py`)

Every event is a typed record. ~25 concrete types (Combat_Event, Death_Event,
Item_Transfer, Breakthrough, Identity_Reveal, Title_Change, Ability_Acquisition,
Structured_Competition, Relationship_Change, Travel_Event, …). Shared base:

```
BaseEvent: event_type, participants[], description (self-contained 1-2 sentences),
           event_category (Macro|Micro), parent_macro_event_id, roles{}
```

The **`roles{}` dict is the crown jewel** — it labels *how* each participant took
part: `{victor, defeated}`, `{giver, receiver, item}`, `{deceased, killer}`,
`{buyer, seller}`, `{revealed, alias}`, … This is what later answers "who did X
*kill*" vs "who did X *trade with*" structurally.

`description` is written to be self-contained because it is **embedded** for
semantic event search later.

### A.4 Noise filtering  (`_filter_insignificant_events`, `NOISE_EVENT_TYPES`)
Deterministic precision filter: emotion/mood lines and escape-hatch types
(`Lore_Exposition`, `Generic_Event`, `Abstract_Anomaly`) are dropped before
graphing — except genuine power-system lore, which is siphoned into a separate
store. This keeps the graph state-changing-events-only.

### A.5 Entity resolution — the 3-stage cascade  (`entity_resolution.py`)

The hardest problem: "Kim Dokja", "Dokja", "the sole reader", "Demon King of
Salvation" are one entity; "Joseph Wyvern" and "Tyria Wyvern" are not. **KB-first,
LLM-free**, deterministic:

```mermaid
flowchart TD
    M[raw mention + context] --> N["normalize_name<br/>strip titles/honorifics"]
    N --> S2A{exact key in KB?}
    S2A -- yes --> HIT[resolve → existing id]
    S2A -- no --> S2B{alias match?<br/>type-compatible}
    S2B -- yes --> HIT
    S2B -- no --> S3A["fuzzy string score<br/>vs all KB keys+aliases"]
    S3A --> S3B["vector ANN on context<br/>combined = 0.7·string + 0.3·vector"]
    S3B --> D{score ≥ MERGE?}
    D -- yes --> HIT
    D -- "≥ WEAK (grey zone)" --> MAYBE["new node + MAYBE_SAME_AS edge<br/>(deferred merge for human/global pass)"]
    D -- no --> NEW[create new entity]
```

Guardrails: **type-compatibility** classes (a CHARACTER "Dragon" can't merge into
an ITEM "Dragon Sword"); a **relative veto** (`Joseph Wyvern` ≠ `Tyria Wyvern`
even at high string similarity); name-is-identity (the LLM's per-mention type tag
is treated as unreliable). Writes go to KB + vector store only — **never the
graph directly** (graph writes happen downstream so the graph is a pure function
of resolved events).

### A.6 Events → graph  (`process_events` → `graph_store.link_*`)

> **When does this run?** This is the *graph-construction logic*, but by default
> it executes during **Phase B replay**, not during ingestion — in Phase A the
> `graph_store` is a `NullGraphStore`, so these `link_*` calls are no-ops and only
> the KB/vector side of `process_events` takes effect. Replaying the event log in
> chapter order is what actually writes these edges (so `SAME_THREAD` /
> macro-event chaining, which need prior chapters in the graph, work during replay).

For each kept event the processor resolves all participants to canonical ids,
creates an `Event` node, and draws **typed edges** by event type:

```
(Entity)-[:PARTICIPATED_IN]->(Event)             generic
(Entity)-[:HAS_ROLE {role:'victor'}]->(Event)    role-labeled (link_combat, link_death,
(Entity)-[:HAS_ROLE {role:'giver'}]->(Event)       link_item_transfer, link_title_change, …)
(Event)-[:OCCURRED_IN]->(Arc)
(Event)-[:SAME_THREAD]->(Event)   continuity chain between same actors over time
(Event)-[:CAUSED_BY]->(Event)     causal links
(Micro)-[:PART_OF]->(Macro)       macro/micro event nesting
```

`SAME_THREAD` (via `find_last_shared_event`) chains events involving the same
actors across chapters — this is what powers "the sequence of events that led
to…" later.

### A.7 What each chapter writes (graph deferred to Phase B)
Per chapter, ingestion writes to **two stores plus the event log** — and, by
default, **not** the graph:
- **Knowledge Bank** (`knowledge_bank.json`) — per-entity card: canonical name,
  aliases, type, traits, appearance, per-chapter context, first/last seen.
- **Chroma** — chapter summary embedded immediately; entity-context centroids
  updated during resolution. (Event + raw-passage embeddings come later, in B.)
- **`extractions` log** — the raw per-chapter LLM output, deep-copied *before*
  filtering. This is the event-sourcing tape (see Phase B).
- **Neo4j** — *not written here by default* (`NullGraphStore`). The graph is
  built once in Phase B by replaying the log; the per-chapter `link_*` logic from
  A.6 runs during that replay. (Enable `LLM_INLINE_GRAPH=1` to also build a
  provisional graph inline.)

At every `ARC_SIZE` boundary, `ArcProcessor` + `NovelProcessor` roll chapter
summaries up into **arc** and **novel** summaries (hierarchical memory).

---

## 3. PHASE B — Rebuild & finalize (deterministic, NO LLM)

The payoff of event-sourcing: the graph + embeddings are a **pure function of the
saved event log**, so they can be rebuilt for free (no re-paying for LLM calls).

```mermaid
flowchart LR
    LOG[(extractions log)] --> RP["build_graph.py :: _replay<br/>re-run process_events per chapter"]
    RP --> NEO[(fresh Neo4j graph)]
    NEO --> FB["finalize_build.py"]
    FB --> IDX[full-text index on event.description]
    FB --> IMP["importance score per event<br/>= participant_count + type_weight"]
    FB --> EE["embed event descriptions\n→ event_collection (+participants meta)"]
    FB --> PE["chunk + embed raw chapter text\n→ passage_collection"]
    NEO --> GC["global_consolidation.py\ncross-arc entity merge\n(cosine ≥ 0.87 auto, 0.80 review)"]
    KB[(KB)] --> CL["cleanup_redundancy.py\ndedup near-identical context (Jaccard ≥0.7)"]
```

- **`_replay`** re-runs `process_events` for every saved chapter (one bad chapter
  is skipped, never aborts the rebuild).
- **`finalize_build`** makes the graph query-ready: full-text index, an
  **importance score** (participant count + per-type weight, used to rank events
  when trimming), and the two semantic indexes (events, raw passages).
- **`global_consolidation`** catches duplicates that only became obvious later
  (cosine over entity centroids, auto-merge high / human-review grey).

---

## 4. The data stores

```mermaid
flowchart TB
    subgraph KB[Knowledge Bank — JSON]
      K1["per entity: canonical_name, aliases,\ntype, traits, appearance,\ncontext[Ch..], first/last seen"]
    end
    subgraph NEO[Neo4j — structured truth]
      N1["(Entity) -PARTICIPATED_IN/HAS_ROLE-> (Event)"]
      N2["(Event) -SAME_THREAD/CAUSED_BY-> (Event)"]
      N3["(Event) -OCCURRED_IN-> (Arc)"]
    end
    subgraph CH[Chroma — 4 collections, semantic]
      C1["summary_collection: chapter/arc/novel summaries"]
      C2["entity_collection: entity context centroids"]
      C3["event_collection: event descriptions (+participants)"]
      C4["passage_collection: raw chapter text chunks"]
    end
```

Division of labor: **Neo4j = precise structured facts** (who did what to whom),
**Chroma = fuzzy meaning** (find by description), **KB = fast per-entity card** +
the authoritative `appears_in` chapter index.

---

## 5. PHASE C — Query / Q&A (online)  (`qa_engine.py`)

```mermaid
flowchart TD
    Q[question + UI spoiler boundary] --> I["(LLM job 1) extract_intent\n→ {intent, entities, chapter_max, event_filter}"]
    I --> RE["resolve_entities (NO LLM)\nalias index → containment → token/surname fuzzy → difflib"]
    RE --> DISP{intent}
    DISP -->|entity_profile| T1[template_entity_profile]
    DISP -->|event_history| T2[template_event_history]
    DISP -->|relationship| T3[template_relationship]
    DISP -->|thread_timeline| T4[template_thread_timeline]
    DISP -->|arc_scoped/semantic| T5[mention-based grounding]
    T1 & T2 & T3 & T4 & T5 --> ROLE["role/combat/chapter-N special fetches\n(pinned)"]
    ROLE --> HYB["HYBRID FUSION"]
    HYB --> V["vector summaries\n(chapter, then arc/novel)"]
    HYB --> SE["semantic events\n(entity-scoped, top-12)"]
    HYB --> C2F["COARSE-TO-FINE: harvest chapters\nfrom structured layer → pull raw passages"]
    V & SE & C2F --> BUD["CONTEXT BUDGET allocator\nper-source token caps + relevance trim;\npinned buckets survive"]
    BUD --> SYN["(LLM job 2) synthesize answer\n+ spoiler instruction"]
    SYN --> OUT[answer + logged to qa_log/qa_readable]
```

### C.1 Intent + slots (LLM job 1)
One small schema-validated JSON: **intent** (1 of 6), **entities** (copied
verbatim), **chapter_max** (spoiler boundary), **event_filter** (e.g.
"deaths"→Death_Event). Never answers the question. Falls back to `semantic` on
any failure.

### C.2 Entity resolution at query time (deterministic, no LLM)
A cascade tuned for *reader typos*: exact alias → loose containment
("dokja"→"kim dokja", length-guarded) → **token/surname-anchored fuzzy**
("yoo jonghyoon"→"yoo joonghyuk" by shared surname + ratio≥0.66) → difflib
fallback for single-token typos. This is why misspelled names still resolve.

### C.3 Templates → fixed Cypher reads  (`graph_store.py`, the 6 intents)
Each template calls **hand-written parameterized queries** — the LLM never sees
Cypher:
- `get_entity_profile`, `get_event_history` (type-filterable),
- `get_combat_record` — **role-filtered**: victor/aggressor vs defeated/deceased
  → answers "who did X kill/defeat" *both directions*,
- `get_coparticipants` — for items/abilities, "who owns/wields/uses X" via shared
  events + role labels,
- `get_thread_timeline` — walks `SAME_THREAD` for the lead-up sequence,
- `get_events_mentioning` — full-text fallback for non-participant nodes
  (abilities/concepts like "Fourth Wall").

### C.4 Hybrid fusion + coarse-to-fine
The graph narrows *which chapters* matter; then **raw passages are pulled from
only those chapters** (coarse-to-fine), recovering fine detail the summaries
compressed away. Plus tiered vector summaries (chapter → arc → novel) and
entity-scoped semantic event search (top-12).

### C.5 Context budget allocator + pinning
At full-novel scale an entity has 1,000+ events — far too many to send. Each
source has a **token budget**; pre-ranked buckets (vector/semantic/raw, and
**pinned** targeted fetches) keep their order, the rest are **lexically relevance-
ranked** so the answer-bearing lines survive the trim. *Pinned* buckets (scenario
events, combat records, an explicitly-named chapter) are **guaranteed to survive**
— this fixed a class of bugs where a deliberate fetch was silently trimmed.

### C.6 Synthesis (LLM job 2) + spoiler safety
The answerer gets only the fused fact lines + a hard instruction: *do not reveal
anything after chapter N*. The boundary is enforced **twice** — at retrieval
(every query filters `chapter ≤ max`) and again in the prompt. Because retrieval
already excludes future chapters, the model *cannot* leak what it never received.

---

## 6. Cross-cutting algorithms (the interview headlines)

| Technique | Where | Why it matters |
|---|---|---|
| **Bounded LLM** (no text-to-Cypher) | whole system | determinism, no injection, no hallucinated relations |
| **Event-sourcing** | extractions log → `build_graph` | rebuild graph/embeddings for free; auditable |
| **Schema-constrained extraction** | `event_schemas` + Pydantic, temp 0 | structured, validated, no invented entities |
| **3-stage entity resolution** | `entity_resolution` | merge aliases, split relatives, no LLM |
| **Role-labeled edges** (`HAS_ROLE`) | graph | "who *killed* X" ≠ "who *traded with* X" structurally |
| **Coarse-to-fine retrieval** | `_gather_context` | graph picks chapters → raw passages add detail; scales |
| **Context-budget + pinning** | `_fit_budget` | bounded prompt at 1000s of events; answer lines survive |
| **Hierarchical memory** | chapter→arc→novel summaries | answer at the right zoom; spoiler-safe tiers |
| **Two-layer spoiler guard** | retrieval filter + prompt | can't leak what was never retrieved |

---

## 7. Evaluation & feedback loop

- **Eval harness** (`eval/`): 37 golden questions, deterministic checks (intent,
  entity, graph-nonempty, key-fact `any_of`, refusal, spoiler-safety) + a
  regression diff against the previous run. A separate **frontier set** tracks
  known-hard cases without polluting the gate.
- **Feedback loop**: the app logs every Q&A; testers flag wrong answers and
  supply corrections (`feedback.jsonl`) → each becomes a labeled eval case.
- **Measured outcome** (see `ANALYSIS.md`): controlled precision ~97% (100% on
  every retrieval/routing check); residual errors are LLM *synthesis* on the
  novel's metafictional ending, not retrieval.

---

## 8. Tech stack

| Layer | Choice |
|---|---|
| Extraction / synthesis LLM | DeepSeek (large context, prompt-cached prefix) |
| Structured store | Neo4j (Aura) |
| Vector store | Chroma (4 collections) |
| Embeddings | Ollama `nomic-embed-text` |
| NER pre-pass | GLiNER (zero-shot) |
| Validation | Pydantic schema-constrained decoding |
| App / demo | Streamlit + Cloudflare tunnel, password-gated |
```
