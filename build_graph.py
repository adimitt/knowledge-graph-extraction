"""
build_graph.py — Tier 2: deterministic graph rebuild (NO LLM).
================================================================
Replays the saved per-chapter extraction log (state/extraction_log/) through the SAME
`ChapterProcessor.process_events` code path used during ingestion, rebuilding the Neo4j graph +
knowledge bank from scratch.

WHY: extraction (the expensive LLM step) is already saved by the pipeline. So once a novel is
ingested, you can fix entity-resolution / event-dispatch logic and rebuild the entire graph in
seconds for $0 — no re-calling the model. Iterate ER as much as you want, for free.

What it rebuilds:  Neo4j graph + knowledge_bank.json (+ all_events_log.json) + entity centroids.
What it leaves alone:  chapter/arc/novel SUMMARIES and arc state (those are not part of the graph
projection and are not derivable from the events log).

Requires: Neo4j reachable + local Ollama embeddings (nomic-embed-text) — same deps as ingestion.
No paid LLM calls.

Usage:
    python build_graph.py <output_dir>        # e.g. python build_graph.py SummariesDeepseek_5
"""
import os
import sys
import logging

_args = [a for a in sys.argv[1:] if not a.startswith("-")]
OUTPUT_DIR = _args[0] if _args else "SummariesDeepseek_5"
CONSOLIDATE = "--consolidate" in sys.argv  # Tier 3: global ER consolidation after the replay
ARC_SIZE = 20

import logging_setup
logging_setup.setup_logging(f"{OUTPUT_DIR}/logs")

from dotenv import load_dotenv
load_dotenv()

from state_manager import StateManager
from prompt_builder import PromptBuilder
from graph_store import GraphStore
from vector_store import VectorStore
from entity_resolution import EntityResolutionEngine
from chapter_processor import ChapterProcessor
import clear_db


def main():
    state_manager = StateManager(OUTPUT_DIR)

    extractions = state_manager.load_all_extractions()
    if not extractions:
        logging.error(
            f"No extraction log in {OUTPUT_DIR}/state/extraction_log/. "
            "Re-run the pipeline on this novel first — it now saves a replayable extraction per chapter."
        )
        print("No extraction log found — nothing to replay. (Ingest the novel first.)")
        return

    logging.info(f"Replaying {len(extractions)} chapters into the graph (no LLM)...")

    # Stores + ER. llm_client=None on purpose — process_events never calls the LLM.
    graph_store = GraphStore(
        uri=os.environ.get("NEO4J_URI", ""),
        user=os.environ.get("NEO4J_USERNAME", ""),
        password=os.environ.get("NEO4J_PASSWORD", ""),
    )
    vector_store = VectorStore(db_path=f"{OUTPUT_DIR}/chroma_db")
    er_engine = EntityResolutionEngine(graph_store, vector_store, state_manager)

    chapter_processor = ChapterProcessor(
        llm_client=None,
        prompt_builder=PromptBuilder(),
        state_manager=state_manager,
        output_dir=OUTPUT_DIR,
        graph_store=graph_store,
        vector_store=vector_store,
        er_engine=er_engine,
        arc_size=ARC_SIZE,
    )

    from graph_store import NullGraphStore
    null_graph = NullGraphStore()
    def _use_graph(g):
        chapter_processor.graph = g
        er_engine.graph = g

    # Snapshot the arc state. process_events appends arc-scoped entities to current_arc.json as a
    # side effect, but the arc/novel state is the LIVE pipeline's output (it includes LLM-generated
    # arc summaries + the boundary resets that build_graph does NOT replay). build_graph only rebuilds
    # graph + KB, so we restore current_arc afterwards rather than corrupt it by re-appending every
    # chapter into the already-reset arc.
    arc_snapshot = state_manager.load_current_arc()

    try:
        if CONSOLIDATE:
            # PASS 1 — build the KB ONLY (NullGraphStore = zero Neo4j writes). We deliberately do
            # NOT build a provisional graph: consolidation runs on the KB, and the graph is built
            # exactly ONCE afterwards against the merged entities. ("Sort everything first, THEN
            # build the graph" — one graph build instead of two.)
            state_manager.reset_derived_graph_state()
            _use_graph(null_graph)
            replayed, failed = _replay(chapter_processor, state_manager, extractions)

            # GLOBAL CONSOLIDATION on the full KB.
            from global_consolidation import GlobalConsolidator
            consolidator = GlobalConsolidator(er_engine, state_manager)
            logging.info("Tier 3: running global ER consolidation on the knowledge bank...")
            merges, maybe = consolidator.find_clusters()
            removed = consolidator.apply_to_kb(merges)
            logging.info(f"Tier 3: {len(merges)} cluster(s) merged ({removed} duplicate entities folded); "
                         f"{len(maybe)} borderline pair(s) for review.")

            # PASS 2 — build the graph ONCE against the consolidated KB (keep_kb=True so merges survive).
            clear_db.wipe()
            state_manager.reset_derived_graph_state(keep_kb=True)
            _use_graph(graph_store)
            _replay(chapter_processor, state_manager, extractions)
            consolidator.write_review_queue(graph_store, maybe)
        else:
            # No consolidation — build KB + graph in a single pass.
            clear_db.wipe()
            state_manager.reset_derived_graph_state()
            _use_graph(graph_store)
            replayed, failed = _replay(chapter_processor, state_manager, extractions)
    finally:
        # Restore the arc state untouched — build_graph must not mutate the live pipeline's arc/novel
        # output (it only owns graph + KB).
        state_manager.save_current_arc(arc_snapshot)
        state_manager.flush_knowledge_bank()
        graph_store.close()

    kb = state_manager.load_knowledge_bank()
    logging.info(f"Graph rebuild complete: {replayed} chapters, {len(kb)} entities in KB. Failed: {failed}")
    msg = f"Done. Rebuilt graph + KB ({len(kb)} entities) from {replayed} chapters — no LLM calls."
    if CONSOLIDATE:
        msg += "  [consolidated]"
    if failed:
        msg += f"  ⚠️ {len(failed)} chapter(s) failed and were skipped: {failed}"
    print(msg)


def _replay(chapter_processor, state_manager, extractions):
    """Replay every saved extraction through process_events (the live graph-build path). One bad
    chapter is logged + skipped, never aborting the whole rebuild."""
    replayed, failed = 0, []
    for rec in extractions:
        ch = rec.get("chapter")
        events_data = rec.get("events_data", {}) or {}
        chapter_summary = rec.get("chapter_summary", {}) or {}
        logging.info(f"[replay] chapter {ch}: {len(events_data.get('events', []) or [])} events")
        try:
            chapter_processor.process_events(ch, events_data, chapter_summary)
            state_manager.flush_knowledge_bank()
            replayed += 1
        except Exception as e:
            failed.append(ch)
            logging.error(f"[replay] chapter {ch} FAILED (skipped): {e}", exc_info=True)
    return replayed, failed


if __name__ == "__main__":
    main()
