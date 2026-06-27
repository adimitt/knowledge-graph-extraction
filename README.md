# End-to-End Knowledge Graph Extraction

Automatically turns **long-form text (books / novels)** into a **structured knowledge
graph** — entities, role-labeled events, relationships, and timelines — then answers
natural-language questions over it with a **bounded-LLM hybrid GraphRAG**.

> The LLM is used at exactly two edges: (1) extract intent from a question, and (2)
> write the final answer. **Every database read is a fixed, parameterized Cypher
> template — never LLM-generated** (no text-to-Cypher), which removes hallucinated
> relations and prompt-injection risk.

📐 **Full design:** [ARCHITECTURE.md](ARCHITECTURE.md) (7 diagrams) · 📊 **Results:** [ANALYSIS.md](ANALYSIS.md)

---

## What it does

```
EPUB ─▶ per-chapter LLM extraction ─▶ event log ─▶ replay ─▶ Neo4j graph ─┐
              (Pydantic + GLiNER)        (event-sourced)                   ├─▶ Q&A + auto-wiki
        chapter summaries ─────────────────────────────▶ Chroma (vectors) ─┘
```

- **Phase A — Ingestion (LLM, per chapter):** schema-constrained extraction (Pydantic)
  with a GLiNER NER pre-pass produces typed events with `roles{}` (e.g.
  `{victor, defeated}`, `{giver, receiver}`), plus a Knowledge Bank and chapter-summary
  embeddings. Output is appended to a durable **event log**.
- **Phase B — Build (no LLM):** the event log is **replayed** to build the Neo4j graph
  deterministically, then events + raw passages are embedded. The graph is a pure,
  rebuildable function of the log.
- **Phase C — Query:** intent + entity resolution → fixed Cypher templates → hybrid
  fusion of graph facts and vector search (coarse-to-fine) → answer. Outputs the graph
  two ways: an **auto-generated entity wiki** and a **GraphRAG Q&A** interface, both
  with point-in-time (chapter-scoped) querying.

## Key techniques

| Technique | Why |
|---|---|
| Bounded LLM (no text-to-Cypher) | determinism, no injection, no hallucinated relations |
| Event-sourced ingestion | rebuild the graph/embeddings for free; auditable |
| Schema-constrained extraction (Pydantic, temp 0) | structured, validated, no invented entities |
| 3-stage entity resolution (string + vector ANN) | merge aliases, split same-family relatives, no LLM |
| Role-labeled `HAS_ROLE` edges | "who *killed* X" ≠ "who *traded with* X", structurally |
| Coarse-to-fine retrieval | graph picks chapters → raw passages add detail; scales |
| Context-budget allocator + pinning | bounded prompt at 1000s of events |

## Results (see [ANALYSIS.md](ANALYSIS.md))

Benchmarked on a 551-chapter corpus → Neo4j graph of **1,980+ entities** and **2,360+
role-labeled events**. Eval gate: **37 golden questions, deterministic checks**, ~97%
overall (100% on every retrieval/routing check), with a feedback loop that converts
flagged answers into new eval cases.

## Tech stack

Python · Neo4j · ChromaDB · Ollama (`nomic-embed-text`) · DeepSeek (or any
OpenAI-compatible LLM) · GLiNER · Pydantic · Streamlit

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env          # fill in your LLM + Neo4j + Ollama settings
ollama pull nomic-embed-text  # embeddings

python pipeline.py            # Phase A: extract per chapter -> event log + KB
python build_graph.py <dir>   # Phase B: replay log -> Neo4j graph
streamlit run app.py          # Phase C: ask questions / browse the auto-wiki
```

## Notes

- The source novel and all extracted data are **not** included (copyright); only the
  pipeline code ships. Point it at your own EPUB via `epub_to_json.py`.
- Secrets live only in `.env` (gitignored). See `.env.example` for the required keys.
