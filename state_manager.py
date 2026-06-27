import json
import logging
from pathlib import Path
from typing import Dict, List, Any
import uuid


class StateManager:

    def __init__(self, output_dir: str):

        self.output_dir = Path(output_dir)

        self.state_dir = self.output_dir / "state"
        self.checkpoint_dir = self.output_dir / "checkpoints"

        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.current_arc_path = self.state_dir / "current_arc.json"
        self.novel_state_path = self.state_dir / "novel_state.json"
        
        # New Event Graph States
        self.active_macro_events_path = self.state_dir / "active_macro_events.json"
        self.all_events_log_path = self.state_dir / "all_events_log.json"
        self.knowledge_bank_path = self.state_dir / "knowledge_bank.json"
        self.token_usage_path = self.state_dir / "token_usage.json"

        # Tier 2 (two-phase): the FULL per-chapter LLM extraction (events + entities_in_chapter +
        # summary context) is dumped here so the graph can be rebuilt deterministically by
        # build_graph.py WITHOUT re-calling the LLM. One file per chapter so a 500+ chapter novel
        # never rewrites a giant log on every chapter.
        self.extraction_dir = self.state_dir / "extraction_log"
        self.extraction_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoint_path = (
            self.checkpoint_dir / "pipeline_state.json"
        )
        # We store backup states here for rollback
        self.backup_dir = self.output_dir / "backups"
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        # In-memory Knowledge Bank cache. The KB is read+written on essentially every entity
        # resolution; rewriting the whole JSON each time is the dominant cost over a long novel.
        # We load once, mutate in memory, and flush to disk at chapter boundaries / before backup.
        self._kb_cache = None
        self._kb_dirty = False

        self._initialize_files()

    # =====================================================
    # INITIALIZATION
    # =====================================================

    def _initialize_files(self):

        if not self.current_arc_path.exists():
            self.save_current_arc(
                {
                    "arc_name": "",
                    "arc_summary": "",
                    "start_chapter": 1,
                    "last_updated_chapter": 0,
                    "major_events": [],
                    "important_characters": [],
                    "important_locations": [],
                    "important_items": [],
                    "important_organizations": [],
                    "arc_themes": []
                }
            )

        if not self.novel_state_path.exists():
            self.save_novel_state(
                {
                    "novel_summary": "",
                    "main_character": "",
                    "major_themes": [],
                    "major_locations": [],
                    "major_characters": [],
                    "major_tags": [],
                    "core_power_system": "",
                    "global_retrieval_keywords": [],
                    "key_factions": [],
                    "arc_count": 0,
                    "last_processed_chapter": 0
                }
            )

        if not self.active_macro_events_path.exists():
            self._save_json(self.active_macro_events_path, [])
            
        if not self.all_events_log_path.exists():
            self._save_json(self.all_events_log_path, [])

        if not self.knowledge_bank_path.exists():
            self._save_json(self.knowledge_bank_path, {})

        if not self.token_usage_path.exists():
            self._save_json(self.token_usage_path, [])

        if not self.checkpoint_path.exists():
            self.save_checkpoint(
                {
                    "last_processed_chapter": 0,
                    "current_arc_number": 1,
                    "current_arc_start": 1
                }
            )

    # =====================================================
    # GENERIC IO
    # =====================================================

    def _load_json(self, path: Path):

        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_json(self, path: Path, data):

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False
            )

    # =====================================================
    # CURRENT ARC
    # =====================================================

    def load_current_arc(self):

        return self._load_json(self.current_arc_path)

    def save_current_arc(self, arc_data):

        self._save_json(
            self.current_arc_path,
            arc_data
        )

    # =====================================================
    # NOVEL STATE
    # =====================================================

    def load_novel_state(self):

        return self._load_json(self.novel_state_path)

    def save_novel_state(self, novel_state):

        self._save_json(
            self.novel_state_path,
            novel_state
        )



    # =====================================================
    # CHECKPOINT
    # =====================================================

    def load_checkpoint(self):

        return self._load_json(
            self.checkpoint_path
        )

    def save_checkpoint(
        self,
        checkpoint_data
    ):

        self._save_json(
            self.checkpoint_path,
            checkpoint_data
        )

    # =====================================================
    # EVENT LOGGING & MACRO EVENTS
    # =====================================================

    def load_active_macro_events(self) -> List[Dict]:
        return self._load_json(self.active_macro_events_path)

    def save_active_macro_events(self, events: List[Dict]):
        self._save_json(self.active_macro_events_path, events)

    def append_to_all_events_log(self, chapter_number: int, events: List[Dict]):
        """Append extracted events to the global log for storage."""
        log = self._load_json(self.all_events_log_path)
        log.append({
            "chapter": chapter_number,
            "events": events
        })
        self._save_json(self.all_events_log_path, log)

    # =====================================================
    # TIER 2: EXTRACTION LOG (replay source of truth)
    # =====================================================

    def save_extraction(self, chapter_number: int, events_data: Dict, chapter_summary: Dict):
        """Persist the RAW LLM extraction for a chapter (before any graph-side filtering) so the
        graph + KB can be rebuilt deterministically by replaying through process_events."""
        record = {
            "chapter": chapter_number,
            "events_data": events_data,
            "chapter_summary": chapter_summary,
        }
        self._save_json(self.extraction_dir / f"chapter_{chapter_number:04d}.json", record)

    def load_all_extractions(self) -> List[Dict]:
        """All saved extraction records, ordered by chapter — the input to build_graph.py."""
        records = []
        for path in self.extraction_dir.glob("chapter_*.json"):
            try:
                records.append(self._load_json(path))
            except Exception as e:
                logging.warning(f"Skipping unreadable extraction file {path.name}: {e}")
        records.sort(key=lambda r: r.get("chapter", 0))
        return records

    def reset_derived_graph_state(self, keep_kb: bool = False):
        """Wipe the state DERIVED from extraction (knowledge bank + active macros + events log) so a
        replay starts clean. Does NOT touch chapter/arc/novel summaries.

        keep_kb=True preserves the knowledge bank — used by the Tier-3 SECOND pass, where the KB has
        already been globally consolidated and we re-replay only to rebuild the GRAPH against those
        merged entities (so 'Tyria Portman' resolves to 'tyria wyvern' via the folded alias)."""
        if not keep_kb:
            self._kb_cache = {}
            self._kb_dirty = False
            self._save_json(self.knowledge_bank_path, {})
        # active macros + events log are always rebuilt by the replay, so clear them either way
        # (events log is read by the eval — leaving it would double up).
        self._save_json(self.active_macro_events_path, [])
        self._save_json(self.all_events_log_path, [])
        logging.info(f"Reset macros + events log{'' if keep_kb else ' + knowledge bank'} for graph replay.")

    # =====================================================
    # KNOWLEDGE BANK
    # =====================================================

    # Keywords that indicate genuine world POWER-SYSTEM lore (magic/cultivation/tech/leveling),
    # as opposed to social/plot facts the LLM otherwise dumps into core_power_system.
    POWER_SYSTEM_KEYWORDS = (
        "mana", "qi", "chi", "cultivation", "cultivator", "realm", "rank", "tier", "level",
        "leveling", "stat", "attribute", "skill", "spell", "magic", "magick", "mage", "wizard",
        "sorcer", "aura", "energy", "technique", "martial", "bloodline", "awaken", "alchemy",
        "dao", "meridian", "core", "essence", "rune", "enchant", "class", "profession", "job",
        "dungeon", "gate", "system", "evolution", "ki", "spirit energy", "soul force", "grade",
        "breakthrough", "sword energy", "sword aura", "internal energy",
    )

    def _is_power_system_text(self, text: str) -> bool:
        low = (text or "").lower()
        return any(k in low for k in self.POWER_SYSTEM_KEYWORDS)

    def maybe_append_power_system(self, text: str, chapter_number: int) -> bool:
        """Append to core_power_system ONLY if the text actually describes a power/magic/tech
        system. Plot/social 'lore' (marriages, family finances) is rejected. Returns True if kept."""
        if not text or not text.strip():
            return False
        if not self._is_power_system_text(text):
            logging.info(f"Skipped non power-system lore (ch{chapter_number}): {text.strip()[:80]}")
            return False
        novel = self.load_novel_state()
        current = novel.get("core_power_system", "") or ""
        entry = f"Chapter {chapter_number}: {text.strip()}"
        novel["core_power_system"] = entry if not current else current + f"\n\n{entry}"
        self.save_novel_state(novel)
        return True

    def load_knowledge_bank(self) -> Dict[str, Dict]:
        # Serve from the in-memory cache when available so repeated resolutions within a chapter
        # don't re-read the whole file. Returned by reference: callers mutate then save().
        if self._kb_cache is None:
            self._kb_cache = self._load_json(self.knowledge_bank_path)
        return self._kb_cache

    def save_knowledge_bank(self, knowledge_bank: Dict[str, Dict]):
        # Deferred write: update the cache and mark dirty. The actual disk write happens in
        # flush_knowledge_bank() at the end of a chapter (and before a recovery backup).
        self._kb_cache = knowledge_bank
        self._kb_dirty = True

    def flush_knowledge_bank(self):
        """Persists the cached Knowledge Bank to disk if it has unsaved changes."""
        if self._kb_dirty and self._kb_cache is not None:
            self._save_json(self.knowledge_bank_path, self._kb_cache)
            self._kb_dirty = False

    def invalidate_knowledge_bank_cache(self):
        """Drops the in-memory KB cache so the next load re-reads from disk (used after rollback)."""
        self._kb_cache = None
        self._kb_dirty = False

    def track_entity_in_arc(self, entity_id: str, entity_type: str, context: str,
                            canonical_name: str = None, appearance: str = None, traits: str = None):
        """Tracks an entity within the current arc with the SAME fields as the Knowledge Bank
        (canonical_name, type, context, appearance, traits) — accumulated ONLY for this arc.
        This lets arc-scoped vector retrieval pinpoint arcs/chapters by entity descriptions.
        """
        arc = self.load_current_arc()
        arc.setdefault("arc_entities", {})

        if entity_id not in arc["arc_entities"]:
            arc["arc_entities"][entity_id] = {
                "canonical_name": canonical_name or entity_id,
                "type": entity_type,
                "context": [],
                "appearance": [],
                "traits": [],
            }

        entry = arc["arc_entities"][entity_id]
        # Backfill fields for entries created by an older format.
        entry.setdefault("appearance", [])
        entry.setdefault("traits", [])
        if canonical_name:
            entry["canonical_name"] = canonical_name
        if context and context not in entry["context"]:
            entry["context"].append(context)
        if appearance and appearance not in entry["appearance"]:
            entry["appearance"].append(appearance)
        if traits and traits not in entry["traits"]:
            entry["traits"].append(traits)

        self.save_current_arc(arc)

    # Note: novel-level entity roll-up is intentionally NOT done per chapter. It happens once per
    # arc in NovelProcessor (arc_entities -> novel_entities), so the novel state stays a true
    # arc-incremental index rather than churning on every chapter.

    # =====================================================
    # TOKEN TRACKING
    # =====================================================

    def append_token_usage(self, chapter_number: int, calls):
        """Append per-LLM-call token usage for a chapter.

        `calls` is a list of {call, input_tokens, output_tokens} (e.g. one row for the triage call
        and one for the main extraction call). We also store per-chapter totals for convenience.
        Backwards compatible: a plain {input_tokens, output_tokens} dict is still accepted.
        """
        logs = self._load_json(self.token_usage_path)
        if isinstance(calls, dict):
            calls = [{"call": "main", **calls}]
        calls = calls or []
        total_in = sum(c.get("input_tokens", 0) for c in calls)
        total_out = sum(c.get("output_tokens", 0) for c in calls)
        logs.append({
            "chapter": chapter_number,
            "calls": calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
        })
        self._save_json(self.token_usage_path, logs)

    # =====================================================
    # RECOVERY / ROLLBACK MECHANISM
    # =====================================================

    def create_recovery_backup(self, chapter_number: int):
        """Creates a snapshot of the current state files before processing a chapter."""
        import shutil
        # Ensure any deferred KB changes are on disk before we snapshot the state.
        self.flush_knowledge_bank()
        backup_folder = self.backup_dir / f"chapter_{chapter_number}_pre_backup"
        backup_folder.mkdir(exist_ok=True)

        # Copy all state files
        for state_file in [self.current_arc_path, self.novel_state_path, self.active_macro_events_path, self.all_events_log_path, self.knowledge_bank_path, self.token_usage_path, self.checkpoint_path]:
            if state_file.exists():
                shutil.copy(state_file, backup_folder / state_file.name)
        logging.info(f"Created recovery backup for Chapter {chapter_number} at {backup_folder}")

    def rollback_to_backup(self, chapter_number: int):
        """Restores state files from a backup if processing fails."""
        import shutil
        backup_folder = self.backup_dir / f"chapter_{chapter_number}_pre_backup"
        if not backup_folder.exists():
            logging.error(f"Cannot rollback to Chapter {chapter_number}: Backup not found!")
            return False
            
        for state_file in [self.current_arc_path, self.novel_state_path, self.active_macro_events_path, self.all_events_log_path, self.knowledge_bank_path, self.token_usage_path, self.checkpoint_path]:
            backup_file = backup_folder / state_file.name
            if backup_file.exists():
                shutil.copy(backup_file, state_file)
        # The in-memory KB no longer matches disk — drop it so the next load re-reads the restore.
        self.invalidate_knowledge_bank_cache()
        logging.warning(f"Rolled back state to pre-Chapter {chapter_number} backup.")
        return True

    # =====================================================
    # ARC MERGE
    # =====================================================

    def merge_arc_update(
        self,
        arc_update: Dict[str, Any],
        chapter_number: int
    ):

        arc = self.load_current_arc()

        # ---------------------------
        # Arc Name
        # ---------------------------

        if arc_update.get("arc_name"):

            arc["arc_name"] = (
                arc_update["arc_name"]
            )

        # ---------------------------
        # Summary
        # ---------------------------

        new_developments = arc_update.get(
            "new_arc_developments"
        )

        if new_developments:

            if not arc.get("arc_summary"):
                arc["arc_summary"] = f"Chapter {chapter_number}: {new_developments}"
            else:
                arc["arc_summary"] += f"\n\nChapter {chapter_number}: {new_developments}"

        # ---------------------------
        # Power System Updates
        # ---------------------------
        
        power_update = arc_update.get("magic_or_tech_system_updates")
        if power_update and isinstance(power_update, str) and len(power_update.strip()) > 5:
            self.maybe_append_power_system(power_update, chapter_number)

        # ---------------------------
        # Merge Helper
        # ---------------------------

        def merge_unique(
            target_list,
            new_items
        ):
            for item in new_items:

                if item not in target_list:
                    target_list.append(item)

        merge_unique(
            arc["major_events"],
            arc_update.get(
                "new_major_events",
                []
            )
        )

        # Note: Entities (characters, locations, etc.) are tracked by the Python runtime
        # from the Events array, so we don't merge them from the LLM summary anymore.

        arc["last_updated_chapter"] = chapter_number
        self.save_current_arc(arc)

        logging.info(
            f"Merged chapter "
            f"{chapter_number} arc update."
        )