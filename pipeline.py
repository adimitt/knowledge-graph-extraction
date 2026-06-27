import os
import json
import logging
import sys
from pathlib import Path

INPUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "chapters_json"
OUTPUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "SummariesWheat_4"
ARC_SIZE = 20
MAX_CHAPTERS_TO_PROCESS = 30  # per-RUN count of NEW chapters. Resuming from ch20 -> processes 21..50. None for full novel.
# How many previous chapter summaries to feed as rolling context. 1 left the model blind to
# continuity; 5 risked overloading a 32B. 3 is the middle ground — and the LEAN entity digest
# (names + aliases) now carries cross-chapter NAME continuity separately, cheaply.
CONTEXT_WINDOW = 5

# Initialize logging before any imports that might use it
import logging_setup 
logging_setup.setup_logging(f"{OUTPUT_DIR}/logs")

from llm_client import LLMClient
from state_manager import StateManager
from prompt_builder import PromptBuilder
from chapter_processor import ChapterProcessor
from arc_processor import ArcProcessor
from novel_processor import NovelProcessor
from tag_resolver import TagResolver
from graph_store import GraphStore
from vector_store import VectorStore
from entity_resolution import EntityResolutionEngine
from dotenv import load_dotenv

class Pipeline:
    def __init__(self):
        logging.info("Initializing Pipeline...")
        
        # Load environment variables FIRST so all configurations take effect
        load_dotenv()
        
        self.state_manager = StateManager(OUTPUT_DIR)
        self.prompt_builder = PromptBuilder()
        
        # Instantiate LLM Client with environment variables or defaults
        provider = os.environ.get("LLM_PROVIDER", "ollama")
        model = os.environ.get("LLM_MODEL", "qwen2.5:14b")
        base_url = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
        api_key = os.environ.get("LLM_API_KEY", "ollama")

        self.llm_client = LLMClient(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key
        )
        
        # Load env vars for Neo4j
        neo4j_uri = os.environ.get("NEO4J_URI", "")
        neo4j_user = os.environ.get("NEO4J_USERNAME", "")
        neo4j_pass = os.environ.get("NEO4J_PASSWORD", "")
        
        # Instantiate Stores and ER Engine.
        # Inline graph is OFF by default: the pipeline builds the KB + vectors (the KB feeds
        # cross-chapter continuity into extraction), but the Neo4j graph is built ONCE afterwards by
        # `build_graph.py` from the saved extraction log. Building it inline too would just be
        # throwaway Neo4j writes (rebuilt anyway) — wasteful on Aura's free quota. Set
        # LLM_INLINE_GRAPH=1 to also build the provisional graph during ingestion.
        if os.environ.get("LLM_INLINE_GRAPH", "0") == "1":
            self.graph_store = GraphStore(uri=neo4j_uri, user=neo4j_user, password=neo4j_pass)
        else:
            from graph_store import NullGraphStore
            self.graph_store = NullGraphStore()
            logging.info("Inline graph DISABLED (extract + KB only). Run `build_graph.py` to build the graph. (set LLM_INLINE_GRAPH=1 to build inline)")
        self.vector_store = VectorStore(db_path=f"{OUTPUT_DIR}/chroma_db")
        self.er_engine = EntityResolutionEngine(self.graph_store, self.vector_store, self.state_manager)

        # Instantiate Processors
        self.chapter_processor = ChapterProcessor(
            llm_client=self.llm_client, 
            prompt_builder=self.prompt_builder, 
            state_manager=self.state_manager,
            output_dir=OUTPUT_DIR,
            graph_store=self.graph_store,
            vector_store=self.vector_store,
            er_engine=self.er_engine,
            arc_size=ARC_SIZE,
            context_window=CONTEXT_WINDOW
        )
        self.arc_processor = ArcProcessor(
            self.llm_client,
            self.prompt_builder,
            self.state_manager,
            OUTPUT_DIR,
            ARC_SIZE
        )
        self.novel_processor = NovelProcessor(
            self.llm_client,
            self.prompt_builder,
            self.state_manager,
            vector_store=self.vector_store
        )
        self.tag_resolver = TagResolver(
            self.llm_client,
            self.state_manager
        )

    def extract_chapter_text(self, filepath: Path) -> tuple[int, str]:
        """Reads the raw JSON file and extracts the chapter number and raw text."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        chapter_no = data.get("chapter_no", 0)
        
        # Concatenate paragraph texts
        paragraphs = data.get("content", [])
        raw_text = "\n".join([p.get("text", "") for p in paragraphs])
        
        return chapter_no, raw_text

    def synchronize_states(self, last_processed: int):
        """
        Self-healing/synchronization logic.
        Ensures that current_arc.json, novel_state.json, and arc_data backups
        are perfectly synchronized with the given last_processed chapter.
        """
        import shutil
        import re
        
        logging.info(f"Synchronizing state files with last processed chapter {last_processed}...")
        
        expected_arc_number = ((last_processed) // ARC_SIZE) + 1
        expected_start_chapter = ((expected_arc_number - 1) * ARC_SIZE) + 1
        
        # 1. Recover/Sync current_arc.json
        current_arc = self.state_manager.load_current_arc()
        if current_arc.get("start_chapter") != expected_start_chapter:
            logging.warning(f"Arc start mismatch: expected {expected_start_chapter}, got {current_arc.get('start_chapter')}. Restoring current_arc.json...")
            backup_file = self.state_manager.output_dir / "arc_data" / f"arc_{expected_arc_number}.json"
            if backup_file.exists():
                logging.info(f"Restoring current_arc.json from backup: {backup_file}")
                shutil.copy(backup_file, self.state_manager.current_arc_path)
                current_arc = self.state_manager.load_current_arc()
            else:
                logging.warning(f"No backup found at {backup_file}. Initializing clean current_arc.json starting at {expected_start_chapter}")
                current_arc = {
                    "arc_name": "",
                    "arc_summary": "",
                    "start_chapter": expected_start_chapter,
                    "last_updated_chapter": 0,
                    "major_events": [],
                    "important_characters": [],
                    "important_locations": [],
                    "important_items": [],
                    "important_organizations": [],
                    "arc_themes": []
                }
                self.state_manager.save_current_arc(current_arc)
        
        # Truncate current_arc.json summary and events to match last_processed
        modified_arc = False
        if current_arc.get("last_updated_chapter", 0) > last_processed:
            logging.warning(f"current_arc.json is ahead of checkpoint ({current_arc.get('last_updated_chapter')} > {last_processed}). Truncating current_arc...")
            current_arc["last_updated_chapter"] = last_processed
            
            # Truncate arc_summary paragraphs
            summary = current_arc.get("arc_summary", "")
            if summary:
                paragraphs = summary.split("\n\n")
                kept_paragraphs = []
                for p in paragraphs:
                    match = re.match(r"^Chapter (\d+):", p)
                    if match:
                        ch_num = int(match.group(1))
                        if ch_num <= last_processed:
                            kept_paragraphs.append(p)
                    else:
                        # Keep it if it doesn't match standard paragraph format (e.g. intro/header)
                        kept_paragraphs.append(p)
                current_arc["arc_summary"] = "\n\n".join(kept_paragraphs)
            modified_arc = True
            
        if current_arc.get("start_chapter", 1) > last_processed + 1:
            # Checkpoint was rolled back to a previous arc entirely!
            logging.warning(f"Checkpoint {last_processed} is behind the start of current arc {current_arc.get('start_chapter')}. Forcing reset to expected arc.")
            backup_file = self.state_manager.output_dir / "arc_data" / f"arc_{expected_arc_number}.json"
            if backup_file.exists():
                logging.info(f"Restoring current_arc.json from older backup: {backup_file}")
                shutil.copy(backup_file, self.state_manager.current_arc_path)
                current_arc = self.state_manager.load_current_arc()
                # Truncate this older backup if needed
                if current_arc.get("last_updated_chapter", 0) > last_processed:
                    current_arc["last_updated_chapter"] = last_processed
                    summary = current_arc.get("arc_summary", "")
                    if summary:
                        paragraphs = summary.split("\n\n")
                        kept_paragraphs = []
                        for p in paragraphs:
                            match = re.match(r"^Chapter (\d+):", p)
                            if match and int(match.group(1)) <= last_processed:
                                kept_paragraphs.append(p)
                            elif not match:
                                kept_paragraphs.append(p)
                        current_arc["arc_summary"] = "\n\n".join(kept_paragraphs)
            else:
                logging.warning(f"No older backup found at {backup_file}. Wiping current_arc.json clean.")
                current_arc = {
                    "arc_name": "",
                    "arc_summary": "",
                    "start_chapter": expected_start_chapter,
                    "last_updated_chapter": 0,
                    "major_events": [],
                    "important_characters": [],
                    "important_locations": [],
                    "important_items": [],
                    "important_organizations": [],
                    "arc_themes": []
                }
            modified_arc = True

        if modified_arc:
            self.state_manager.save_current_arc(current_arc)
            # Save corresponding backup file too
            backup_file = self.state_manager.output_dir / "arc_data" / f"arc_{expected_arc_number}.json"
            with open(backup_file, "w", encoding="utf-8") as f:
                json.dump(current_arc, f, indent=2, ensure_ascii=False)
            logging.info(f"Successfully truncated and saved current_arc.json and arc_{expected_arc_number}.json.")
            
        # 2. Recover/Sync novel_state.json
        novel_state = self.state_manager.load_novel_state()
        
        # Initialize last_processed_arc if not present
        if "last_processed_arc" not in novel_state:
            novel_state["last_processed_arc"] = last_processed // ARC_SIZE
            self.state_manager.save_novel_state(novel_state)
            
        expected_arc_count = expected_arc_number - 1
        
        modified_novel = False
        if novel_state.get("last_processed_chapter", 0) > last_processed:
            logging.warning(f"novel_state.json is ahead of checkpoint ({novel_state.get('last_processed_chapter')} > {last_processed}). Rolling back novel_state...")
            novel_state["last_processed_chapter"] = last_processed
            modified_novel = True
            
        if novel_state.get("arc_count", 0) > expected_arc_count:
            logging.warning(f"novel_state.json has more arcs than checkpoint ({novel_state.get('arc_count')} > {expected_arc_count}). Rolling back arc_count and summary...")
            novel_state["arc_count"] = expected_arc_count
            
            # Rollback novel_summary
            summary = novel_state.get("novel_summary", "")
            if summary:
                parts = summary.split("\n\nArc ")
                kept_parts = []
                for i, part in enumerate(parts):
                    if i == 0:
                        if part.startswith("Arc "):
                            try:
                                num = int(part.split(" ")[1])
                                if num <= expected_arc_count:
                                    kept_parts.append(part)
                            except:
                                kept_parts.append(part)
                        else:
                            kept_parts.append(part)
                    else:
                        try:
                            num = int(part.split(" ")[0])
                            if num <= expected_arc_count:
                                kept_parts.append("Arc " + part)
                        except:
                            kept_parts.append("Arc " + part)
                novel_state["novel_summary"] = "\n\n".join(kept_parts)
            modified_novel = True
            
            # Reset last_processed_arc to match expected count
            if novel_state.get("last_processed_arc", 0) > expected_arc_number - 1:
                novel_state["last_processed_arc"] = expected_arc_number - 1
            modified_novel = True
            
        if modified_novel:
            self.state_manager.save_novel_state(novel_state)
            logging.info("Successfully rolled back and saved novel_state.json.")
            
        # 3. Recover/Sync completed but unmerged arcs in novel_state.json
        # If the user completed an arc (e.g. up to chapter 200), but novel_state.json
        # does not reflect the finalized arc summary because it was interrupted:
        completed_arc_number = last_processed // ARC_SIZE
        if completed_arc_number > novel_state.get("last_processed_arc", 0):
            logging.warning(
                f"Completed arc {completed_arc_number} detected but it is not merged into novel_state.json "
                f"(last merged arc: {novel_state.get('last_processed_arc', 0)}). Triggering automatic recovery update..."
            )
            backup_file = self.state_manager.output_dir / "arc_data" / f"arc_{completed_arc_number}.json"
            if backup_file.exists():
                with open(backup_file, "r", encoding="utf-8") as f:
                    completed_arc_data = json.load(f)
                
                # Load the chapter summaries for this completed arc
                chapter_summaries = self.arc_processor.load_arc_chapter_summaries(completed_arc_number)
                
                # Execute the global novel state update
                try:
                    updated_novel_state = self.novel_processor.process_novel_update(
                        completed_arc_data,
                        chapter_summaries
                    )
                    # Set last_processed_arc to completed_arc_number
                    updated_novel_state["last_processed_arc"] = completed_arc_number
                    self.state_manager.save_novel_state(updated_novel_state)
                    logging.info(f"Successfully recovered and merged Arc {completed_arc_number} into novel_state.json.")
                    novel_state = updated_novel_state
                except Exception as e:
                    logging.error(f"Failed to recover and update global novel state for Arc {completed_arc_number}: {e}")
            else:
                logging.error(f"Cannot recover Arc {completed_arc_number}: backup file {backup_file} not found!")
            
        # 4. Clean up any future arc backups that shouldn't exist anymore
        arc_data_dir = self.state_manager.output_dir / "arc_data"
        if arc_data_dir.exists():
            for f in arc_data_dir.glob("arc_*.json"):
                match = re.match(r"arc_(\d+)\.json", f.name)
                if match:
                    arc_num = int(match.group(1))
                    if arc_num > expected_arc_number:
                        try:
                            f.unlink()
                            logging.info(f"Deleted future/stale arc backup file: {f.name}")
                        except Exception as e:
                            logging.warning(f"Could not delete stale arc file {f.name}: {e}")

    def run(self):
        logging.info("Starting Novel-Summarizer Pipeline...")
        
        input_path = Path(INPUT_DIR)
        if not input_path.exists() or not input_path.is_dir():
            logging.error(f"Input directory '{INPUT_DIR}' not found!")
            return

        # Get all json files and sort them alphabetically
        # Files are named like "0001_chapter_1_crimson.json", so sorting alphabetically works.
        all_files = sorted(list(input_path.glob("*.json")))
        
        checkpoint = self.state_manager.load_checkpoint()
        last_processed = checkpoint.get("last_processed_chapter", 0)
        
        logging.info(f"Resuming from chapter {last_processed}. Pipeline limits: Arc Size = {ARC_SIZE}, Max Process = {MAX_CHAPTERS_TO_PROCESS}.")
        
        # --- Self-Healing State Synchronization ---
        # Automatically clean and align current_arc.json, novel_state.json, and backups
        # with the resuming checkpoint.
        self.synchronize_states(last_processed)
        # ------------------------------------------

        chapters_processed_this_run = 0

        for file_path in all_files:
            # Check limits
            if MAX_CHAPTERS_TO_PROCESS is not None and chapters_processed_this_run >= MAX_CHAPTERS_TO_PROCESS:
                logging.info(f"Reached MAX_CHAPTERS_TO_PROCESS limit of {MAX_CHAPTERS_TO_PROCESS}. Stopping.")
                break

            chapter_no, raw_text = self.extract_chapter_text(file_path)
            
            # Skip if already processed
            if chapter_no <= last_processed:
                continue

            logging.info(f"==================================================")
            logging.info(f"Processing Chapter {chapter_no} from {file_path.name}")
            
            try:
                # 1. Process Chapter
                self.chapter_processor.process_chapter(chapter_no, raw_text)
                
                # Update pipeline checkpoint
                checkpoint = self.state_manager.load_checkpoint()
                checkpoint["last_processed_chapter"] = chapter_no
                
                # Update current arc tracking
                checkpoint["current_arc_number"] = ((chapter_no - 1) // ARC_SIZE) + 1
                checkpoint["current_arc_start"] = (checkpoint["current_arc_number"] - 1) * ARC_SIZE + 1
                
                self.state_manager.save_checkpoint(checkpoint)
                
                # Also update novel state for global context
                novel_state = self.state_manager.load_novel_state()
                novel_state["last_processed_chapter"] = chapter_no
                self.state_manager.save_novel_state(novel_state)
                
                # 2. Check for Arc Completion
                if chapter_no % ARC_SIZE == 0:
                    logging.info(f"*** Arc boundary reached (Chapter {chapter_no}). Triggering Arc & Novel Processors. ***")

                    # Force-close any macro events still open at the arc boundary so their
                    # ENDED_IN chapter is set and nothing dangles into the next arc.
                    open_macros = self.state_manager.load_active_macro_events()
                    for m in open_macros:
                        oid = m.get("original_id")
                        if oid:
                            self.graph_store.update_event_end(oid, chapter_no)
                            logging.info(f"Arc-end close of macro '{m.get('name')}' (event {oid}).")
                    self.state_manager.save_active_macro_events([])

                    # Process Arc (Retrieves arc data and resets it)
                    arc_number = chapter_no // ARC_SIZE
                    current_arc, chapter_summaries = self.arc_processor.process_arc(arc_number)
                    
                    # Process Global Novel State incrementally
                    updated_novel_state = self.novel_processor.process_novel_update(current_arc, chapter_summaries)
                    updated_novel_state["last_processed_arc"] = arc_number
                    self.state_manager.save_novel_state(updated_novel_state)
                
                chapters_processed_this_run += 1
                
            except Exception as e:
                logging.error(f"Pipeline failed at Chapter {chapter_no}: {e}", exc_info=True)
                logging.warning("Halting pipeline to prevent state corruption.")
                break
        
        # 3. Post-Processing (Tag Resolution)
        # if self.config.get('enable_tag_resolution', True):
        #     logging.info("Pipeline loop finished. Running semantic Tag Resolver...")
        #     try:
        #         self.tag_resolver.run()
        #     except Exception as e:
        #         logging.error(f"Error during semantic tag resolution: {e}")
        #         logging.exception(e)
        
        logging.info("Pipeline execution completed.")

if __name__ == "__main__":
    pipeline = Pipeline()
    try:
        pipeline.run()
    finally:
        pipeline.graph_store.close()
        
        # Automatic Vast.ai Shutdown (DISABLED DURING TESTING)
        import os
        import requests
        vast_api_key = os.getenv("VAST_API_KEY")
        vast_instance_id = os.getenv("VAST_INSTANCE_ID")
        
        # Disabled so we don't have to keep setting up SSH while testing
        if False and vast_api_key and vast_instance_id:
            logging.info(f"Attempting to stop Vast.ai instance {vast_instance_id} to save costs...")
            url = f"https://console.vast.ai/api/v0/instances/{vast_instance_id}/"
            headers = {"Authorization": f"Bearer {vast_api_key}"}
            payload = {"state": "stopped"}
            try:
                # 5 second timeout so it doesn't hang forever
                res = requests.put(url, headers=headers, json=payload, timeout=5.0)
                if res.status_code == 200:
                    logging.info("Successfully sent STOP command to Vast.ai! The machine will shut down momentarily.")
                else:
                    logging.warning(f"Failed to stop instance. Status: {res.status_code}, Response: {res.text}")
            except Exception as e:
                logging.error(f"Failed to communicate with Vast.ai API: {e}")
