"""
Q&A Engine — hybrid graph + vector retrieval over an ingested novel.

The LLM never writes Cypher. It does exactly two bounded jobs:
  (a) turn the question into a small structured {intent, entities, chapter_max, event_filter}, and
  (b) write the final prose answer.
Everything that touches the graph is a FIXED, parameterized Cypher template selected by intent.

Build order:
  (a) intent/slot extraction          [this file]
  (b) entity-profile / event-history / relationship templates
  (c) SAME_THREAD timeline walk
"""
import os
import json
import logging
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from vector_store import VectorStore
from graph_store import GraphStore
from llm_client import LLMClient


# The ~6 intents. The event TYPE is a filter, not a separate intent — so 20+ event types collapse
# into this small, maintainable set.
INTENTS = {
    "entity_profile":  "who or what is X — identity, background, description",
    "event_history":   "what happened to X / what did X do (optionally a kind of event)",
    "relationship":    "how do X and Y relate, or what is between them",
    "thread_timeline": "the SEQUENCE of events that led to the current situation (between X and Y, or around an event)",
    "arc_scoped":      "what happens in a given arc or chapter range",
    "semantic":        "anything else — open-ended or thematic",
}


class QueryIntent(BaseModel):
    intent: str = Field(..., description="EXACTLY one of: entity_profile, event_history, relationship, thread_timeline, arc_scoped, semantic")
    entities: List[str] = Field(default_factory=list, description="Entity names the user mentions, copied as written (e.g. ['Kim Dokja','Yoo Joonghyuk'])")
    chapter_max: Optional[int] = Field(None, description="Spoiler boundary: if the user says 'up to chapter N' / 'so far' / 'by chapter N', the chapter number; else null")
    event_filter: Optional[str] = Field(None, description="A specific event type if implied (e.g. 'fights'->Combat_Event, 'deaths'->Death_Event, 'travels'->Travel_Event); else null")


class QAEngine:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        kb_path = Path(output_dir) / "state" / "knowledge_bank.json"
        self.kb = json.load(open(kb_path, encoding="utf-8")) if kb_path.exists() else {}

        self.vectors = VectorStore(db_path=f"{output_dir}/chroma_db")
        self.graph = GraphStore(os.getenv("NEO4J_URI", ""), os.getenv("NEO4J_USERNAME", ""),
                                os.getenv("NEO4J_PASSWORD", ""))
        self.graph_on = self.graph.driver is not None

        self.llm = LLMClient(
            provider=os.getenv("LLM_PROVIDER", "deepseek"),
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
            api_key=os.getenv("LLM_API_KEY"),
        )

        # alias (lowercased) -> canonical_id, for resolving entity mentions in the question
        self._alias_index = {}
        for cid, info in self.kb.items():
            if not isinstance(info, dict):
                continue
            self._alias_index[cid.lower()] = cid
            for a in (info.get("aliases") or []):
                self._alias_index[str(a).lower()] = cid

    # ----------------------------------------------------------------
    # (a) INTENT + SLOT EXTRACTION  (the LLM's first bounded job)
    # ----------------------------------------------------------------

    def extract_intent(self, query: str) -> QueryIntent:
        intent_list = "\n".join(f"- {k}: {v}" for k, v in INTENTS.items())
        system_prompt = (
            "You convert a reader's question about a novel into a small JSON object. Choose ONE "
            "intent, copy out the entity names the user mentions, and capture any spoiler boundary "
            "('up to chapter N', 'so far'). Do NOT answer the question itself."
        )
        user_prompt = f"ALLOWED INTENTS:\n{intent_list}\n\nQUESTION: {query}\n\nReturn the structured fields."
        try:
            return self.llm.generate_json(system_prompt, user_prompt, temperature=0.0,
                                          response_model=QueryIntent)
        except Exception as e:
            logging.warning(f"Intent extraction failed ({e}); defaulting to semantic search.")
            return QueryIntent(intent="semantic", entities=[], chapter_max=None, event_filter=None)

    # ----------------------------------------------------------------
    # ENTITY RESOLUTION  (mentions -> canonical KB ids; deterministic, no LLM)
    # ----------------------------------------------------------------

    def resolve_entities(self, mentions: List[str]) -> List[str]:
        import difflib
        alias_keys = list(self._alias_index.keys())
        out = []
        for m in (mentions or []):
            ml = str(m).lower().strip()
            cid = self._alias_index.get(ml)
            if not cid and ml:  # loose containment ("dokja" -> "kim dokja"); the alias-in-mention
                # direction is length-guarded so a short name ("An","Go") can't match inside "another".
                cid = next((c for a, c in self._alias_index.items()
                            if ml in a or (len(a) >= 5 and a in ml)), None)
            if not cid and ml:  # fuzzy fallback for typos ("kim dogja" -> "kim dokja")
                close = difflib.get_close_matches(ml, alias_keys, n=1, cutoff=0.84)
                if close:
                    cid = self._alias_index[close[0]]
            if cid and cid not in out:
                out.append(cid)
        return out

    # ----------------------------------------------------------------
    # (b) TEMPLATES  — each builds a CONTEXT BLOCK (fact lines) for the answerer.
    #     Fixed, parameterized graph reads. The LLM never sees Cypher.
    # ----------------------------------------------------------------

    def _kb_card(self, cid: str) -> List[str]:
        info = self.kb.get(cid, {})
        if not isinstance(info, dict):
            return []
        name = info.get("canonical_name") or cid
        lines = [f"{name} ({info.get('type','?')})"]
        if info.get("aliases"):
            lines.append("aliases: " + ", ".join(info["aliases"]))
        for tr in (info.get("traits") or [])[-4:]:
            lines.append(f"trait: {tr}")
        for c in (info.get("context") or [])[-6:]:
            lines.append(f"context: {c}")
        return lines

    @staticmethod
    def _evt_lines(events: List[dict], prefix: str = "event") -> List[str]:
        return [f"{prefix}: Ch{e.get('chapter')} [{e.get('type')}] {e.get('description') or ''}".strip()
                for e in events]

    def template_entity_profile(self, cid: str, chapter_max=None) -> List[str]:
        ctx = self._kb_card(cid)
        prof = self.graph.get_entity_profile(cid) if self.graph_on else {"events": [], "titles": [], "relationships": []}
        if prof.get("titles"):
            ctx.append("titles: " + ", ".join(prof["titles"]))
        for r in prof.get("relationships", []):
            if chapter_max and (r.get("chapter") or 0) > chapter_max:
                continue
            ctx.append(f"relationship: with {r.get('other')} (Ch{r.get('chapter')}) {r.get('description') or ''}")
        evs = [e for e in prof.get("events", []) if not chapter_max or (e.get("chapter") or 0) <= chapter_max]
        ctx += self._evt_lines(evs[-15:])
        return ctx

    def template_event_history(self, cid: str, chapter_max=None, event_filter=None) -> List[str]:
        ctx = self._kb_card(cid)[:2]
        evs = self.graph.get_event_history(cid, chapter_max, event_filter) if self.graph_on else []
        ctx += self._evt_lines(evs)
        return ctx

    def template_relationship(self, cid_a: str, cid_b: str, chapter_max=None) -> List[str]:
        na = self.kb.get(cid_a, {}).get("canonical_name", cid_a)
        nb = self.kb.get(cid_b, {}).get("canonical_name", cid_b)
        ctx = [f"Relationship between {na} and {nb}:"]
        shared = self.graph.get_shared_events(cid_a, cid_b, chapter_max) if self.graph_on else []
        ctx += self._evt_lines(shared, prefix="together")
        return ctx

    def template_thread_timeline(self, cid_a: str, cid_b=None, chapter_max=None) -> List[str]:
        """(c) The SAME_THREAD linked-list walk: the sequence of events that led to the current
        situation, in chronological order."""
        na = self.kb.get(cid_a, {}).get("canonical_name", cid_a)
        head = f"Sequence of events leading to the current situation for {na}"
        head += f" and {self.kb.get(cid_b, {}).get('canonical_name', cid_b)}" if cid_b else ""
        ctx = [head + ":"]
        chain = self.graph.get_thread_timeline(cid_a, cid_b, chapter_max) if self.graph_on else []
        ctx += self._evt_lines(chain, prefix="step")
        # Fall back to shared/individual events if the thread chain is sparse.
        if len(chain) <= 1 and self.graph_on:
            extra = (self.graph.get_shared_events(cid_a, cid_b, chapter_max) if cid_b
                     else self.graph.get_event_history(cid_a, chapter_max))
            ctx += self._evt_lines(extra, prefix="event")
        return ctx

    def _vector_context(self, query: str, chapter_max=None) -> List[str]:
        """Tiered semantic summaries, chapter-level FIRST (that's where specific narrative detail
        like a named co-worker lives), then arc/novel for the bigger picture. Respects the spoiler
        boundary."""
        out = []
        # SPOILER SAFETY: arc/novel summaries are stored with chapter=0 and AGGREGATE whole
        # arcs/the novel — they'd leak content past the boundary (the chapter filter can't catch a
        # chapter-0 doc). So when a spoiler boundary is set, use chapter-level summaries ONLY; use the
        # higher tiers only when there's no boundary.
        tiers = (("chapter", 8),) if chapter_max else (("chapter", 6), ("arc", 2), ("novel", 1))
        try:
            for level, n in tiers:
                res = self.vectors.query_summaries(query, level=level, n_results=n)
                for doc, meta in zip(res.get("documents", [[]])[0], res.get("metadatas", [[]])[0]):
                    if chapter_max and (meta or {}).get("chapter", 0) > chapter_max:
                        continue
                    out.append(f"summary[{level}]: {doc[:400]}")
        except Exception as e:
            logging.warning(f"vector context failed: {e}")
        return out

    def _entity_chapter_summaries(self, cid: str, chapter_max=None, limit=8) -> List[str]:
        """Fetch the chapter summaries of the chapters where this entity actually APPEARS (its
        first_seen chapter + its event chapters), pulled DIRECTLY by chapter id — not by semantic
        guess. This guarantees an entity's own chapters (e.g. the intro chapter naming a co-worker)
        are in context even when the question phrasing doesn't embed near them. Scales to long
        novels because it's anchored to the entity, not a top-k over the whole book."""
        info = self.kb.get(cid, {})
        chapters = set()
        if info.get("first_seen"):
            chapters.add(info["first_seen"])
        if self.graph_on:
            for e in self.graph.get_event_history(cid, chapter_max):
                if e.get("chapter"):
                    chapters.add(e["chapter"])
        chapters = sorted(c for c in chapters if c and (not chapter_max or c <= chapter_max))[:limit]
        out = []
        for ch in chapters:
            try:
                res = self.vectors.summary_collection.get(ids=[f"chapter_{ch}"])
                docs = res.get("documents") or []
                if docs and docs[0]:
                    out.append(f"summary[ch{ch}]: {docs[0][:400]}")
            except Exception:
                pass
        return out

    # ----------------------------------------------------------------
    # DISPATCH + (b-final) ANSWER SYNTHESIS  (the LLM's second bounded job)
    # ----------------------------------------------------------------

    def _gather_context(self, intent: QueryIntent, cids: List[str]) -> List[str]:
        cm, ef = intent.chapter_max, intent.event_filter
        # 1. Structured GRAPH facts from the intent's template.
        if intent.intent == "entity_profile" and cids:
            ctx = self.template_entity_profile(cids[0], cm)
        elif intent.intent == "event_history" and cids:
            ctx = self.template_event_history(cids[0], cm, ef)
        elif intent.intent == "relationship" and len(cids) >= 2:
            ctx = self.template_relationship(cids[0], cids[1], cm)
        elif intent.intent == "thread_timeline" and cids:
            ctx = self.template_thread_timeline(cids[0], cids[1] if len(cids) >= 2 else None, cm)
        else:
            ctx = []
            for c in cids:
                ctx += self._kb_card(c)[:3]
        # 2. ALWAYS fuse narrative VECTOR summaries (hybrid RAG). The graph captures structured events;
        #    the summaries hold prose detail (a co-worker named in a chapter, a scene) that may never
        #    become a graph event. Without this, factual-but-unstructured answers get missed.
        ctx += self._vector_context(self._last_query, cm)
        # 3. For entity-focused questions, ALSO pull the entity's OWN chapter summaries by id — this
        #    guarantees its intro/active chapters are present even if they don't rank in semantic top-k.
        if intent.intent in ("entity_profile", "event_history", "relationship", "thread_timeline"):
            for c in cids[:2]:
                ctx += self._entity_chapter_summaries(c, cm)
        return ctx

    def _log_qa(self, record: dict):
        """Append every Q&A interaction to {output_dir}/logs/qa_log.jsonl for future reference
        (auditing answer quality, building an eval set, spotting weak retrieval)."""
        try:
            import datetime
            log_dir = Path(self.output_dir) / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            row = {"ts": datetime.datetime.now().isoformat(timespec="seconds"), **record}
            with open(log_dir / "qa_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as e:
            logging.warning(f"Failed to log Q&A: {e}")

    def answer(self, query: str, chapter_max: int = None) -> dict:
        self._last_query = query
        intent = self.extract_intent(query)
        # An explicit boundary from the UI is authoritative — don't rely on the LLM re-parsing it
        # from the question text (defense-in-depth for the spoiler guarantee).
        if chapter_max:
            intent.chapter_max = chapter_max
        cids = self.resolve_entities(intent.entities)
        context = self._gather_context(intent, cids)
        spoiler = f" Do not reveal anything after chapter {intent.chapter_max}." if intent.chapter_max else ""
        system_prompt = (
            "You are a knowledgeable companion for a web novel. Answer the reader's question from the "
            "provided context (graph facts + chapter summaries). You MAY make reasonable inferences "
            "that the context directly supports — e.g. if a summary says X had a subway conversation "
            "with coworker Y, then Y was with X on the subway. Do NOT invent facts the context does "
            "not support; if it is genuinely not answerable from the context, say so plainly." + spoiler
        )
        user_prompt = "CONTEXT:\n" + "\n".join(f"- {c}" for c in context) + f"\n\nQUESTION: {query}\n\nAnswer:"
        try:
            text = self.llm.generate_text(system_prompt, user_prompt, temperature=0.3)
        except Exception as e:
            text = f"(answer generation failed: {e})"
        result = {"query": query, "intent": intent.intent, "entities": cids,
                  "chapter_max": intent.chapter_max, "event_filter": intent.event_filter,
                  "context_lines": len(context), "answer": text}
        self._log_qa(result)
        return result

    def close(self):
        self.graph.close()


if __name__ == "__main__":
    import sys
    eng = QAEngine(sys.argv[1] if len(sys.argv) > 1 else "SummariesORV")
    q = sys.argv[2] if len(sys.argv) > 2 else "Who is Kim Dokja?"
    r = eng.answer(q)
    print(f"\nQ: {q}")
    print(f"[intent={r['intent']} entities={r['entities']} chapter_max={r['chapter_max']} ctx={r['context_lines']}]\n")
    print(r["answer"])
    eng.close()
