import json
import logging

class NovelProcessor:
    def __init__(
        self,
        llm_client,
        prompt_builder,
        state_manager,
        vector_store=None
    ):
        self.llm = llm_client
        self.prompt_builder = prompt_builder
        self.state_manager = state_manager
        self.vectors = vector_store

    def process_novel_update(self, current_arc: dict, chapter_summaries: list):
        logging.info("Updating global novel state with new arc data")
        
        novel_state = self.state_manager.load_novel_state()
        
        system_prompt, user_prompt = self.prompt_builder.build_novel_update_prompt(
            novel_state,
            current_arc,
            chapter_summaries
        )
        
        updated_novel_data = self.llm.generate_json(
            system_prompt,
            user_prompt
        )
        
        arc_count = novel_state.get("arc_count", 0) + 1
        novel_state["arc_count"] = arc_count
        
        # Programmatically append to the novel summary to ensure it stays truly incremental!
        current_novel_summary = novel_state.get("novel_summary", "")
        new_arc_summary = updated_novel_data.get("incremental_arc_summary", "")
        
        if not current_novel_summary:
            novel_state["novel_summary"] = f"Arc {arc_count} Summary:\n{new_arc_summary}"
        elif new_arc_summary:
            novel_state["novel_summary"] = f"{current_novel_summary}\n\nArc {arc_count} Summary:\n{new_arc_summary}"

        def _merge_dedup(existing, new_items):
            s = set(existing)
            for item in new_items:
                if item and item not in s:
                    existing.append(item)
                    s.add(item)
            return existing

        # NOTE: We intentionally do NOT copy entities into novel_state. The Knowledge Bank is the
        # single source of truth for entities (every entry has type, aliases, context, appearance,
        # traits, first_seen/last_seen) — duplicating them per arc into novel_state was pure
        # redundancy. Arc/novel scoping is done by querying the KB on first_seen/last_seen.
        novel_state.pop("novel_entities", None)

        # Merge retrieval keywords
        novel_state["global_retrieval_keywords"] = _merge_dedup(novel_state.get("global_retrieval_keywords", []), updated_novel_data.get("global_retrieval_keywords", []))
        
        # Removed major_tags incremental processing. Tags will be assigned post-processing.
        
        self.state_manager.save_novel_state(novel_state)
        logging.info(f"Successfully updated global novel state (Arc count: {novel_state['arc_count']})")

        # Embed the arc summary (arc level) and the running novel summary (novel level) so the
        # tiered retrieval funnel (novel -> arc -> chapter) actually has data at every level.
        if self.vectors is not None:
            try:
                if new_arc_summary:
                    self.vectors.add_summaries(
                        documents=[new_arc_summary],
                        metadatas=[{"novel": "Current", "arc": arc_count, "chapter": 0, "level": "arc"}],
                        ids=[f"arc_{arc_count}"]
                    )
                novel_summary_text = novel_state.get("novel_summary", "")
                if novel_summary_text:
                    self.vectors.add_summaries(
                        documents=[novel_summary_text],
                        metadatas=[{"novel": "Current", "arc": arc_count, "chapter": 0, "level": "novel"}],
                        ids=["novel_summary"]
                    )
            except Exception as e:
                logging.warning(f"Failed to embed arc/novel summaries for retrieval: {e}")

        return novel_state
