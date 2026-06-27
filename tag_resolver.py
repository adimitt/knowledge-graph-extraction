import json
import logging
# pyrefly: ignore [missing-import]
from rapidfuzz import fuzz, process
from tags_genre import GENRES, TAGS

# Combine and deduplicate
MASTER_TAGS = list(set(GENRES + TAGS))

class TagResolver:
    def __init__(self, llm_client, state_manager):
        self.llm = llm_client
        self.state_manager = state_manager

    def resolve_novel_tags(self):
        logging.info("Starting post-processing semantic tag resolution.")
        
        novel_state = self.state_manager.load_novel_state()
        
        # 1. Ask LLM to generate free-form tags
        system_prompt = """
You are an expert novel archivist. 
Analyze the provided Novel Summary, Main Character, Themes, and Retrieval Keywords.
Generate exactly 20 highly descriptive tags that capture:
- The genres
- The setting
- Protagonist traits
- Major tropes and plot devices

Return ONLY a valid JSON array of strings.
Example: ["Steampunk", "Magic Academy", "Antihero Protagonist", "Revenge", "Cultivation"]
"""
        
        context = {
            "novel_summary": novel_state.get("novel_summary", ""),
            "main_character": novel_state.get("main_character", ""),
            "major_themes": novel_state.get("major_themes", []),
            "global_retrieval_keywords": novel_state.get("global_retrieval_keywords", [])
        }
        
        user_prompt = f"NOVEL CONTEXT:\n{json.dumps(context, indent=2, ensure_ascii=False)}"
        
        logging.info("Requesting free-form tags from LLM...")
        try:
            free_form_tags = self.llm.generate_json(system_prompt, user_prompt)
            if isinstance(free_form_tags, dict):
                if "tags" in free_form_tags:
                    free_form_tags = free_form_tags["tags"]
                elif not free_form_tags: # empty dict
                    free_form_tags = []
                else:
                    # just grab the first list value if there is one
                    lists = [v for v in free_form_tags.values() if isinstance(v, list)]
                    free_form_tags = lists[0] if lists else []
            if not isinstance(free_form_tags, list):
                logging.error(f"LLM did not return a list. Returned: {free_form_tags}")
                free_form_tags = []
        except Exception as e:
            logging.error(f"Failed to generate tags: {e}")
            free_form_tags = []

        logging.info(f"LLM generated {len(free_form_tags)} free-form tags: {free_form_tags}")

        # 2. Map to Master Tags using Fuzzy Matching
        resolved_tags = set()
        
        for free_tag in free_form_tags:
            # We use token_sort_ratio to handle word reordering (e.g., "Academy Magic" -> "Magic Academy")
            best_match = process.extractOne(
                free_tag, 
                MASTER_TAGS, 
                scorer=fuzz.token_sort_ratio
            )
            
            if best_match:
                match_str, score, _ = best_match
                # Threshold of 75 usually works well for tags, but we can be strict with 80
                if score >= 75:
                    resolved_tags.add(match_str)
                    logging.info(f"Mapped '{free_tag}' -> '{match_str}' (Score: {score})")
                else:
                    logging.warning(f"Discarded '{free_tag}' (Best match '{match_str}' score {score} too low)")

        final_tags = sorted(list(resolved_tags))
        
        # 3. Save back to state
        novel_state["major_tags"] = final_tags
        self.state_manager.save_novel_state(novel_state)
        
        logging.info(f"Successfully resolved {len(final_tags)} official tags: {final_tags}")
        return final_tags

