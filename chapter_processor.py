from pathlib import Path
import copy
import json
import logging
import os
import re
from typing import Dict, List, Any

class ChapterProcessor:
    def __init__(
        self,
        llm_client,
        prompt_builder,
        state_manager,
        output_dir,
        graph_store=None,
        vector_store=None,
        er_engine=None,
        arc_size=20,
        context_window=5
    ):
        self.llm = llm_client
        self.prompt_builder = prompt_builder
        self.state_manager = state_manager
        self.graph = graph_store
        self.vectors = vector_store
        self.er_engine = er_engine
        
        self.output_dir = Path(output_dir)
        self.arc_size = arc_size
        self.context_window = context_window

        # Triage pre-pass is OFF by default: only worth it on a small-context local model. On a
        # large-context API model we send the full curated schema in one call (cheaper once you
        # count the saved round-trip + prompt caching). Override via env LLM_USE_TRIAGE=1.
        self.use_triage = os.environ.get("LLM_USE_TRIAGE", "0") == "1"

        # GLiNER NER pre-pass seeds candidate named entities into the prompt to lift entity recall.
        # OFF unless LLM_NER_PREPASS=1 (keeps the heavy gliner/torch deps optional). Lazy-loaded.
        self.use_ner_prepass = os.environ.get("LLM_NER_PREPASS", "0") == "1"
        self._ner = None

        self.chapter_summary_dir = self.output_dir / "chapter_summaries"
        self.arc_summary_dir = self.output_dir / "arc_summaries"
        self.chapter_summary_dir.mkdir(parents=True, exist_ok=True)
        self.arc_summary_dir.mkdir(parents=True, exist_ok=True)

    # ==================================================
    # MAIN ENTRY
    # ==================================================

    def process_chapter(self, chapter_number: int, chapter_text: str):
        logging.info(f"Processing chapter {chapter_number}")

        # 1. Recovery Checkpoint
        self.state_manager.create_recovery_backup(chapter_number)

        try:
            # Per-call token ledger for THIS chapter (triage + main + any repair retries).
            self._chapter_token_calls = []

            current_arc = self.state_manager.load_current_arc()
            recent_summaries = self.get_recent_summaries()
            active_macro_events = self.state_manager.load_active_macro_events()

            # 1. Event schema selection.
            #    Triage was a token-saving hack for the 32B's small context window: a separate LLM
            #    call that guessed which event types appear, so we could trim the schema. On a
            #    large-context model (DeepSeek) the full curated schema (~25 concrete types, noise
            #    excluded) fits cheaply AND its static prefix is prompt-cached, so we skip the extra
            #    round-trip entirely. This also removes the "triage missed a type" recall failure.
            #    Flip USE_TRIAGE back on only for a small local model with a tight context budget.
            from event_schemas import build_dynamic_chapter_output, ChapterOutput, ALL_EVENT_TYPE_NAMES
            if getattr(self, "use_triage", False):
                present_event_types = self._triage_chapter(chapter_text)
                logging.info(f"Triage identified event types: {present_event_types}")
            else:
                present_event_types = ALL_EVENT_TYPE_NAMES

            # 2. Build the event schema injected into the PROMPT.
            DynamicChapterOutput = build_dynamic_chapter_output(present_event_types)

            # 3. Build Prompts WITH the trimmed Dynamic Schema (now actually injected — the
            #    system prompt used to be a plain string, so the schema was never sent).
            # Recurring-entities digest from the KB so the model REUSES canonical names and
            # recognizes aliases across chapters (continuity).
            known_entities = self.er_engine.build_entity_digest() if self.er_engine else []

            # NER pre-pass: seed candidate named entities detected in THIS chapter's raw text, so
            # the LLM is less likely to miss them (entity-recall lever).
            detected_entities = []
            if self.use_ner_prepass:
                if self._ner is None:
                    from ner_prepass import NERPrepass
                    self._ner = NERPrepass()
                detected_entities = self._ner.extract_candidates(chapter_text)
                logging.info(f"NER pre-pass seeded {len(detected_entities)} candidate entities.")

            system_prompt, user_prompt = self.prompt_builder.build_chapter_prompt(
                chapter_text=chapter_text,
                recent_summaries=recent_summaries,
                current_arc=current_arc,
                active_macro_events=active_macro_events,
                dynamic_schema_dict=DynamicChapterOutput.model_json_schema(),
                known_entities=known_entities,
                detected_entities=detected_entities,
            )

            # Validate against the FULL ChapterOutput union: it is strictly more permissive than the
            # trimmed prompt schema (so a correct-but-untriaged event still validates) and carries
            # the unknown-event-type -> Generic_Event coercion. Trimmed prompt = fewer tokens;
            # full model = robust validation.
            pydantic_response = self.llm.generate_json(
                system_prompt,
                user_prompt,
                temperature=0.0,  # Critical to prevent hallucinated entities like "Alice"
                response_model=ChapterOutput
            )
            response = pydantic_response.model_dump(exclude_unset=True)

            # Record the MAIN call's tokens as its own ledger entry.
            self._record_token_call("main", self.llm.last_usage)

            # Persist the per-call token ledger for this chapter (triage + main as separate rows,
            # plus a computed total).
            self.state_manager.append_token_usage(chapter_number, self._chapter_token_calls)

            # Tier 2: persist the RAW extraction (deep-copied BEFORE process_events filters/mutates
            # events_data) so build_graph.py can rebuild the graph + KB deterministically with no LLM.
            self.state_manager.save_extraction(
                chapter_number,
                copy.deepcopy(response.get("events_data", {})),
                copy.deepcopy(response.get("chapter_summary", {})),
            )

            # 4. Save Summaries & Arc Updates
            chapter_summary = response["chapter_summary"]
            chapter_summary["chapter_no"] = chapter_number
            arc_update = response["arc_update"]
            self._last_chapter_entities = None

            self.state_manager.merge_arc_update(arc_update, chapter_number)

            # Vector DB Indexing for the summary
            if self.vectors:
                arc_number = ((chapter_number - 1) // self.arc_size) + 1
                self.vectors.add_summaries(
                    documents=[chapter_summary.get("summary", "")],
                    metadatas=[{"novel": "Current", "arc": arc_number, "chapter": chapter_number, "level": "chapter"}],
                    ids=[f"chapter_{chapter_number}"]
                )

            # 5. Process Events & Graph DB (this resolves + captures the chapter's entities)
            if "events_data" in response and self.er_engine and self.graph:
                self.process_events(chapter_number, response["events_data"], chapter_summary)

            # Persist the chapter summary WITH its captured entities (resolved if available,
            # else the raw entity profiles from the LLM).
            if self._last_chapter_entities is not None:
                chapter_summary["entities"] = self._last_chapter_entities
            else:
                chapter_summary["entities"] = [
                    {"name": ep.get("name"), "type": ep.get("type", "CHARACTER"),
                     "context": ep.get("context", ""), "appearance": ep.get("appearance")}
                    for ep in response.get("events_data", {}).get("entities_in_chapter", [])
                    if ep.get("name")
                ]
            self.save_chapter_summary(chapter_number, chapter_summary)

            # Continously save to the raw arc_data folder chapter-by-chapter
            arc_number = ((chapter_number - 1) // self.arc_size) + 1
            current_arc = self.state_manager.load_current_arc()
            arc_data_dir = self.output_dir / "arc_data"
            arc_data_dir.mkdir(parents=True, exist_ok=True)
            with open(arc_data_dir / f"arc_{arc_number}.json", "w", encoding="utf-8") as f:
                json.dump(current_arc, f, indent=2, ensure_ascii=False)

            # Persist the in-memory Knowledge Bank exactly once, at the end of a successful chapter.
            self.state_manager.flush_knowledge_bank()

        except Exception as e:
            logging.error(f"Failed processing chapter {chapter_number}. Rolling back... Error: {e}")
            self.state_manager.rollback_to_backup(chapter_number)
            if self.graph:
                self.graph.rollback_chapter(chapter_number)
            raise e

    # ==================================================
    # EVENT PROCESSING
    # ==================================================

    def _triage_chapter(self, chapter_text: str) -> list:
        """Performs a fast, cheap LLM call to identify which event types are present in the chapter."""
        from event_schemas import ChapterTriageResult, ALL_EVENT_TYPE_NAMES
        
        system_prompt = (
            "You are a routing agent for a webnovel knowledge graph pipeline. "
            "Your job is to read the chapter text and identify ALL event types that occur. "
            "Be generous but accurate. If a character dies, include 'Death_Event'. "
            "If they fight, include 'Combat_Event'.\n\n"
            "You MUST output exactly in the following JSON format:\n"
            "{\n"
            '  "present_event_types": ["Event_Type_1", "Event_Type_2"]\n'
            "}\n\n"
            f"ALLOWED EVENT TYPES:\n{', '.join(ALL_EVENT_TYPE_NAMES)}"
        )
        
        try:
            triage_result = self.llm.generate_json(
                system_prompt=system_prompt,
                user_prompt=f"Identify the event types in this chapter text:\n\n{chapter_text[:8000]}", # Trim to save tokens
                temperature=0.0,
                response_model=ChapterTriageResult
            )
            # Record the triage call's tokens as its own ledger entry.
            self._record_token_call("triage", self.llm.last_usage)

            return triage_result.present_event_types
        except Exception as e:
            logging.warning(f"Triage failed, falling back to all schemas: {e}")
            return ALL_EVENT_TYPE_NAMES

    def _record_token_call(self, call_type: str, usage: dict):
        """Appends one LLM call's token usage to the current chapter's per-call ledger."""
        if not hasattr(self, "_chapter_token_calls") or self._chapter_token_calls is None:
            self._chapter_token_calls = []
        u = usage or {}
        self._chapter_token_calls.append({
            "call": call_type,
            "input_tokens": u.get("input_tokens", 0),
            "output_tokens": u.get("output_tokens", 0),
            "cache_hit_tokens": u.get("cache_hit_tokens", 0),
            "cache_miss_tokens": u.get("cache_miss_tokens", 0),
        })

    def _safe_str(self, val) -> str:
        """
        Safely coerces an LLM-generated entity value to a plain string.
        The LLM sometimes returns dicts like {"name": "Alice"} instead of "Alice".
        Returns empty string if the value cannot be meaningfully coerced.
        """
        if isinstance(val, str):
            return val.strip()
        if isinstance(val, dict):
            for key in ("name", "entity", "character", "id", "title"):
                if val.get(key) and isinstance(val[key], str):
                    return val[key].strip()
        return ""

    def _first_str(self, roles: Dict, keys: List[str]) -> str:
        """Returns the first non-empty coerced string among the given role keys (handles the LLM's
        inconsistent key naming)."""
        if not isinstance(roles, dict):
            return ""
        for k in keys:
            if k in roles:
                s = self._safe_str(roles.get(k))
                if s:
                    return s
        return ""

    def _register_identity(self, true_name: str, alias: str, chapter_number: int, context: str):
        """Folds an alias into a canonical character, handling reversed role keys.

        We don't blindly trust which side the LLM labeled 'true' — if exactly one of the two names
        already maps to an existing KB entity, THAT is the canonical and the other is the alias.
        Only when neither (or both) pre-exist do we fall back to the declared true_name.
        """
        norm_true = self.er_engine.normalize_name(true_name, entity_type="CHARACTER")
        norm_alias = self.er_engine.normalize_name(alias, entity_type="CHARACTER")
        kb = self.state_manager.load_knowledge_bank()
        true_exists = norm_true in kb
        alias_exists = norm_alias in kb

        if alias_exists and not true_exists:
            # The "alias" side is actually the established canonical entity (reversed keys).
            canonical_name, other_name = alias, true_name
        else:
            canonical_name, other_name = true_name, alias

        canonical_id = self.er_engine.resolve_entity(
            canonical_name, context, entity_type="CHARACTER", chapter=chapter_number
        )
        self.er_engine.register_alias(canonical_id, other_name, chapter_number)
        return canonical_id

    # Delta property names that capture transient emotion/mood — not story-state events.
    EMOTIONAL_PROPERTIES = {
        "emotional_state", "mental_state", "mood", "feeling", "feelings", "emotion",
        "emotions", "psychological_state", "physiological_state", "morale", "disposition",
        "mentality", "mental_condition", "emotional_condition", "state_of_mind",
    }

    # A Relationship_Change is only KEPT if its new_relationship denotes a STRUCTURAL relationship
    # (alliance, kinship, marriage, enmity, etc.). The LLM otherwise logs every mood swing
    # ("Awkward", "Strained", "No resentment", "Emotionally distant") as a relationship change,
    # flooding the graph. Substring match against this allowlist; everything else is dropped.
    MEANINGFUL_RELATION_TERMS = (
        "ally", "allies", "alliance", "enemy", "enemies", "enmity", "hostile", "rival",
        "married", "marriage", "wed", "engaged", "betroth", "divorce", "spouse", "husband", "wife",
        "father", "mother", "son", "daughter", "parent", "child", "brother", "sister", "sibling",
        "cousin", "uncle", "aunt", "nephew", "niece", "family", "kin", "blood",
        "betray", "traitor", "mentor", "disciple", "student", "apprentice", "master", "servant",
        "lord", "vassal", "liege", "subordinate", "partner", "lover", "romantic", "courting",
        "friend", "comrade", "estranged", "reconcil", "sworn", "oath", "debt",
    )

    def _is_meaningful_relationship(self, new_rel: str) -> bool:
        # Word-boundary match (NOT substring — "ally" must not match "emotionALLY"). Exact token
        # match, plus a prefix match for stems >=5 chars so inflections are caught
        # ("betray"->betrayed, "reconcil"->reconciled, "partner"->partners, "friend"->friends).
        low = (new_rel or "").lower()
        if not low.strip():
            return False
        tokens = re.findall(r"[a-z]+", low)
        for tok in tokens:
            if tok in self.MEANINGFUL_RELATION_TERMS:
                return True
            if any(len(t) >= 5 and tok.startswith(t) for t in self.MEANINGFUL_RELATION_TERMS):
                return True
        return False

    def _filter_insignificant_events(self, events: list) -> list:
        """Strips emotion/mood noise: removes emotional deltas, and drops Vitality_Change /
        Attribute_Change events whose ONLY payload was an emotional state. This is the code-side
        backstop to the prompt's significance filter — the LLM still logs feelings sometimes."""
        cleaned = []
        for ev in events:
            if not isinstance(ev, dict):
                continue

            # Drop mood-only Relationship_Change events ("Awkward", "Strained", "Emotionally
            # distant") — keep only structural relationship shifts (kinship/alliance/enmity/etc.).
            if ev.get("event_type") == "Relationship_Change":
                if not self._is_meaningful_relationship(ev.get("new_relationship")):
                    logging.info(f"Dropping mood-only Relationship_Change: {ev.get('new_relationship')!r}")
                    continue

            # Drop Identity_Reveal events misused on non-people (e.g. "Letter" IS "...correspondence").
            # Proceed only if at least one side looks like a person.
            if ev.get("event_type") == "Identity_Reveal":
                roles = ev.get("roles", {}) or {}
                tn = self._first_str(roles, ["revealed_entity", "revealed", "true_identity",
                                             "true_name", "real_name", "identity", "character"])
                al = self._first_str(roles, ["alias_exposed", "alias", "war_name", "nickname",
                                             "title", "exposed", "false_identity"])
                if tn and al and not (self._looks_like_character(tn) or self._looks_like_character(al)):
                    logging.info(f"Dropping non-character Identity_Reveal: '{tn}' / '{al}'.")
                    continue

            deltas = ev.get("deltas")
            if isinstance(deltas, list) and deltas:
                kept_deltas = []
                for d in deltas:
                    if isinstance(d, dict):
                        prop = str(d.get("property") or d.get("property_name") or "").lower()
                        if prop in self.EMOTIONAL_PROPERTIES:
                            continue
                    kept_deltas.append(d)
                removed = len(deltas) - len(kept_deltas)
                ev["deltas"] = kept_deltas
                # Vitality/Attribute events that existed ONLY to record an emotion -> drop entirely.
                if (removed > 0 and not kept_deltas
                        and ev.get("event_type") in ("Vitality_Change", "Attribute_Change", "Attribute_Reveal")):
                    logging.info(f"Dropping emotion-only {ev.get('event_type')} event.")
                    continue
            cleaned.append(ev)
        return cleaned

    def _register_entity(self, name, context, chapter_number, llm_type=None):
        """SINGLE guarded path for creating/resolving ANY entity — used by entities_in_chapter,
        participants, event roles, deltas, locations and items. Applies type correction, the
        non-entity/junk filter, and generic-role handling, then resolves and writes the graph node.

        Returns (canon_id, e_type) or (None, None) if the mention was filtered out.
        """
        s = self._safe_str(name)
        if not s:
            return None, None

        e_type = self._corrected_type(s, context or "", llm_type or "CHARACTER")

        if self._is_non_entity(s, e_type):
            logging.debug(f"Filtered non-entity '{s}' (type={e_type}).")
            return None, None

        # Generic, unnamed role nouns must not float as standalone characters. Attach to an owner
        # if derivable; otherwise skip creation entirely.
        norm_preview = self.er_engine.normalize_name(s, entity_type=e_type)
        owner_id = None
        if self.er_engine.is_generic_role(norm_preview):
            owner_id = self._resolve_generic_owner(s, context or "", chapter_number)
            if not owner_id:
                logging.debug(f"Skipped generic role '{s}' (no owner).")
                return None, None

        canon_id = self.er_engine.resolve_entity(
            s, context or "", entity_type=e_type, chapter=chapter_number
        )

        # Graph node with the best full display name.
        kb = self.state_manager.load_knowledge_bank()
        kb_entry = kb.get(canon_id, {})
        self.graph.merge_entity(
            normalized_name=canon_id,
            display_name=self.er_engine.get_canonical_name(canon_id),
            aliases=kb_entry.get("aliases", [s]) if isinstance(kb_entry, dict) else [s],
            entity_type=e_type,
            chapter=chapter_number,
            context=context or None,
        )

        if owner_id and owner_id != canon_id:
            self.graph.link_membership(canon_id, owner_id, role=canon_id)

        return canon_id, e_type

    def _resolve_generic_owner(self, raw_name: str, context: str, chapter_number: int):
        """For a generic role noun (e.g. 'butler'), try to find the family/household/org it
        belongs to from a possessive in the mention or its context ("the Portman butler",
        "Portman's butler"). Only links to an owner that ALREADY exists in the KB so we never
        invent membership. Returns the owner's canonical id or None.
        """
        blob = f"{raw_name} {context or ''}"
        # Capitalized owner token followed (optionally) by 's / family / household, before a role.
        candidates = re.findall(r"([A-Z][a-zA-Z]+)(?:'s|s'| family| household| clan| house)", blob)
        candidates += re.findall(r"([A-Z][a-zA-Z]+)\s+(?:butler|maid|servant|guard|steward|cook|household)", blob)
        kb = self.state_manager.load_knowledge_bank()
        for owner in candidates:
            for etype in ("FAMILY", "ORGANIZATION", "CLAN", "FACTION"):
                norm = self.er_engine.normalize_name(owner, entity_type=etype)
                if norm in kb:
                    return norm
        return None

    def _corrected_type(self, name: str, context: str, llm_type: str) -> str:
        """Correct obvious LLM entity-type mistakes using strong name/context cues, even when the
        LLM supplied a (wrong) type. Conservative: only overrides clear conflicts."""
        from event_schemas import infer_entity_type, ALLOWED_ENTITY_TYPES
        lt = (llm_type or "").upper()
        if lt not in ALLOWED_ENTITY_TYPES:
            return infer_entity_type(name, context)
        # Infer from the NAME ONLY — context words ("...of the Portman family...") would wrongly
        # flip a real character to ORGANIZATION.
        inferred = infer_entity_type(name, "")
        if inferred != "CHARACTER" and inferred != lt:
            # An object/place/ceremony cue is reliable: trust it over a CHARACTER mislabel,
            # and trust a place cue over an ITEM mislabel ("estate"/"mansion" are locations).
            if lt == "CHARACTER":
                return inferred
            if inferred == "LOCATION" and lt == "ITEM":
                return inferred
        return lt

    def _looks_like_character(self, name: str) -> bool:
        """Heuristic: does this mention refer to a person (vs an item/place/document)?"""
        from event_schemas import infer_entity_type
        inferred = infer_entity_type(name, "")
        # infer_entity_type returns a non-CHARACTER type only when a strong object/place cue hit.
        return inferred == "CHARACTER"

    # Placeholder / non-referential strings the LLM sometimes emits as "entities".
    JUNK_ENTITY_NAMES = {
        "none", "n/a", "na", "unknown", "nobody", "no one", "someone", "something",
        "anyone", "anything", "nothing", "tbd", "???", "unnamed", "various",
    }

    # Bare honorifics/ranks that are NOT entities on their own (no given name attached).
    BARE_TITLES = {
        "baron", "baroness", "viscount", "viscountess", "count", "countess", "duke", "duchess",
        "marquis", "marquess", "earl", "lord", "lady", "sir", "dame", "king", "queen", "prince",
        "princess", "emperor", "empress", "knight", "elder", "patriarch", "matriarch", "master",
        "mister", "mr", "mrs", "ms", "captain", "general", "commander", "chief", "saint",
    }

    # Bare generic place/organization nouns that are NOT entities on their own — only a PROPER name
    # qualifies ("Empire" -> junk, but "Holy Empire"/"Chebol Kingdom" are kept). When the text never
    # names the polity, we drop it rather than create a meaningless generic "Empire" node.
    BARE_GENERIC_PLACES = {
        "empire", "kingdom", "continent", "country", "nation", "realm", "world", "land",
        "region", "territory", "province", "domain", "capital", "city", "town", "village",
        "guild", "sect", "clan", "family", "house", "order", "council", "army", "alliance",
        "faction", "organization", "academy", "estate", "mansion", "palace", "castle", "temple",
    }

    def _is_non_entity(self, name: str, e_type: str) -> bool:
        """Filter out things the LLM lists as entities but that aren't: bare ranks/titles,
        placeholders ('None', 'Unknown'), and abstract concepts ('... analysis/summary/overview')."""
        low = name.lower().strip()
        if not low:
            return True
        if low in self.JUNK_ENTITY_NAMES:
            return True
        if low.startswith("unknown"):  # "Unknown (fled country)" etc.
            return True
        # A bare title with no name is not an entity ("Baron", "the Viscount").
        bare = low[len("the "):] if low.startswith("the ") else low
        if bare in self.BARE_TITLES:
            return True
        # A bare generic polity/place noun with no proper name is not an entity ("Empire", "the
        # Kingdom"). Only filter the EXACT bare word — "Wyvern Family"/"Holy Empire" keep their name.
        if bare in self.BARE_GENERIC_PLACES:
            return True
        # Ranks/titles are handled via Title_Change, not as nodes.
        if low.endswith(" title") or low in ("title", "rank", "position", "status"):
            return True
        # Abstract concept phrases, not entities.
        if low.endswith((" analysis", " summary", " overview", " timeline", " plan", " strategy")):
            return True
        return False

    def process_events(self, chapter_number: int, events_data: Dict, chapter_summary_dict: Dict):
        active_macros = self.state_manager.load_active_macro_events()
        chapter_context = chapter_summary_dict.get("summary", "")

        # Strip emotion/mood noise before anything is graphed or logged.
        events_data["events"] = self._filter_insignificant_events(events_data.get("events", []))

        # DETERMINISTIC NOISE FILTER: exposition/escape-hatch "events" (Lore_Exposition,
        # Abstract_Anomaly, Generic_Event) are not state-changing plot events and tank event
        # precision. We capture the one thing of value (genuine power/magic-system lore from
        # Lore_Exposition) into the power-system store, then drop ALL noise types so they are
        # never graphed or written to the events log.
        from event_schemas import NOISE_EVENT_TYPES
        kept_events = []
        for ev in events_data.get("events", []):
            et = ev.get("event_type") if isinstance(ev, dict) else None
            if et == "Lore_Exposition":
                topic = (ev.get("topic") or "")
                content = (ev.get("content") or "")
                if topic or content:
                    self.state_manager.maybe_append_power_system(f"{topic}: {content}".strip(": "), chapter_number)
            if et in NOISE_EVENT_TYPES:
                logging.info(f"Noise filter: dropping '{et}' event (not graphed/logged).")
                continue
            kept_events.append(ev)
        events_data["events"] = kept_events

        # Build Entity Context & Type Map from LLM's entities_in_chapter
        entity_context_map = {}
        entity_type_map = {}
        for ep in events_data.get("entities_in_chapter", []):
            name = self._safe_str(ep.get("name"))
            if name:
                entity_context_map[name.lower()] = ep.get("context", chapter_context)
                entity_type_map[name.lower()] = ep.get("type", "CHARACTER")
                
        def get_entity_context(name_str):
            if not name_str: return chapter_context
            return entity_context_map.get(name_str.lower(), chapter_context)

        # Track entities for arc state auto-population
        auto_arc_characters = set()
        auto_arc_locations = set()
        auto_arc_items = set()
        auto_arc_organizations = set()

        # ==================================================
        # PRE-PROCESSING PASS: Register Identity/Title aliases
        # BEFORE the main event loop to prevent duplicates
        # ==================================================
        for event in events_data.get("events", []):
            if not isinstance(event, dict):
                continue

            if event.get("event_type") == "Identity_Reveal":
                roles = event.get("roles", {}) or {}
                # Role keys drift across chapters (revealed_entity/true_identity/real_name vs
                # alias_exposed/alias/war_name) and are sometimes reversed. Extract robustly.
                true_name = self._first_str(roles, ["revealed_entity", "revealed", "true_identity",
                                                    "true_name", "real_name", "identity", "character"])
                alias = self._first_str(roles, ["alias_exposed", "alias", "war_name", "nickname",
                                                "title", "exposed", "false_identity"])
                # Identity_Reveal is ONLY for people. The LLM sometimes misuses it for items/docs
                # (e.g. "Letter" IS "Sealed correspondence..."). Proceed if EITHER side looks like a
                # person (war names like "Sword Demon Kasha" contain weapon words, and keys are
                # sometimes reversed); skip only when NEITHER side looks human.
                if true_name and alias and (self._looks_like_character(true_name) or self._looks_like_character(alias)):
                    canonical_id = self._register_identity(true_name, alias, chapter_number, chapter_context)
                    if canonical_id:
                        logging.info(f"Pre-pass: Identity_Reveal folded alias under '{canonical_id}'")
                elif true_name and alias:
                    logging.info(f"Skipping non-character Identity_Reveal: '{true_name}' / '{alias}'.")

            elif event.get("event_type") == "Title_Change":
                old_name = self._safe_str(event.get("old_name")) or self._first_str(event.get("roles", {}) or {}, ["character", "target", "old_name"])
                new_name = self._safe_str(event.get("new_name")) or self._first_str(event.get("roles", {}) or {}, ["new_name", "new_title", "title"])
                if old_name and new_name:
                    canonical_id = self.er_engine.resolve_entity(
                        old_name, chapter_context, entity_type="CHARACTER", chapter=chapter_number
                    )
                    first_tok = new_name.strip().lower().split()[0] if new_name.strip() else ""
                    if first_tok in self.er_engine.HONORIFIC_LEAD_TITLES:
                        # A held RANK/TITLE ("Viscount of Portman") is a TITLE entity the holder
                        # GAINED — not an alternate name. Register it as a real TITLE entity in the
                        # KB (the GAINED_TITLE edge to the holder is written by link_title_change in
                        # the main loop). Folding it as an alias is both semantically wrong AND
                        # correctly blocked by the relative/honorific veto.
                        self._register_entity(new_name, f"A title held by {old_name}.",
                                              chapter_number, llm_type="TITLE")
                        logging.info(f"Pre-pass: Title_Change registered TITLE entity '{new_name}' for holder '{canonical_id}'")
                    else:
                        # War-name / alternate name ("Sword Demon Kasha") -> fold as an alias.
                        self.er_engine.register_alias(canonical_id, new_name, chapter_number)
                        self.graph.add_name_history(canonical_id, old_name, new_name, chapter_number)
                        logging.info(f"Pre-pass: Registered title change '{new_name}' -> '{canonical_id}'")

        # ==================================================
        # UNIFIED ENTITY EXTRACTION from entities_in_chapter
        # Replaces the 4 separate important_X loops
        # ==================================================
        chapter_entities = []  # captured into the chapter summary
        for ep in events_data.get("entities_in_chapter", []):
            name = self._safe_str(ep.get("name"))
            llm_type = ep.get("type", "CHARACTER")
            context = ep.get("context", "")
            appearance = self._safe_str(ep.get("appearance"))
            traits = self._safe_str(ep.get("traits"))
            if not name:
                continue

            # Single guarded creation path (type-correct + non-entity/junk filter + generic skip).
            canon_id, e_type = self._register_entity(name, context or chapter_context, chapter_number, llm_type)
            if not canon_id:
                continue

            # appearance / traits are DEDICATED attributes — NEVER folded into context (that just
            # duplicated text). Junk fillers ("Not described", "no physical description") are dropped.
            if appearance and not self.er_engine.is_empty_description(appearance):
                self.er_engine.update_appearance(canon_id, appearance, chapter_number)
                self.graph.set_appearance(canon_id, appearance)
            else:
                appearance = ""
            if traits and not self.er_engine.is_empty_description(traits):
                self.er_engine.update_traits(canon_id, traits, chapter_number)
                self.graph.set_traits(canon_id, traits)
            else:
                traits = ""

            # Context / appearance / traits feed the KB (above) AND the per-arc entity index used
            # for arc-scoped vector retrieval. Each is chapter-tagged for provenance. (Previously the
            # arc index received context ONLY, so its appearance/traits arrays stayed empty.)
            tagged_context = f"Ch{chapter_number}: {context}" if context else ""
            tagged_appearance = f"Ch{chapter_number}: {appearance}" if appearance else ""
            tagged_traits = f"Ch{chapter_number}: {traits}" if traits else ""
            if context:
                self.er_engine.enrich_context(canon_id, tagged_context, chapter_number)
            if tagged_context or tagged_appearance or tagged_traits:
                self.state_manager.track_entity_in_arc(
                    canon_id, e_type, tagged_context,
                    canonical_name=self.er_engine.get_canonical_name(canon_id),
                    appearance=tagged_appearance, traits=tagged_traits,
                )

            chapter_entities.append({
                "name": self.er_engine.get_canonical_name(canon_id), "id": canon_id, "type": e_type,
                "context": context, "appearance": appearance or None, "traits": traits or None,
            })

            # Track for arc state auto-population
            if e_type == "CHARACTER": auto_arc_characters.add(canon_id)
            elif e_type == "LOCATION": auto_arc_locations.add(canon_id)
            elif e_type == "ITEM": auto_arc_items.add(canon_id)
            elif e_type in ["ORGANIZATION", "FACTION", "FAMILY", "CLAN"]: auto_arc_organizations.add(canon_id)

        # Stash for the chapter-summary writer (saved in process_chapter).
        self._last_chapter_entities = chapter_entities

        # Pre-resolve arc id for node linking
        arc_number = ((chapter_number - 1) // self.arc_size) + 1
        arc_id = f"arc_{arc_number}"
        self.graph.create_arc_node(arc_id, arc_number)

        # Set of macro event types for category normalization (single source of truth)
        from event_schemas import MACRO_EVENT_TYPES as MACRO_TYPES

        # ==================================================
        # MAIN EVENT LOOP
        # ==================================================
        for idx, event in enumerate(events_data.get("events", [])):
            if not isinstance(event, dict):
                logging.warning(f"Skipping malformed event at index {idx}: expected dict, got {type(event).__name__}")
                continue
            event_id = f"evt_ch{chapter_number}_{idx}"
            resolved_participants = []
            
            # ---- NORMALIZE event_type ----
            raw_type = event.get("event_type", "")
            if "_" not in raw_type and len(raw_type) > 1:
                raw_type = re.sub(r'([a-z])([A-Z])', r'\1_\2', raw_type)
            event["event_type"] = raw_type
            
            # ---- NORMALIZE event_category ----
            category = event.get("event_category", "")
            if category not in ("Macro", "Micro"):
                category = "Macro" if raw_type in MACRO_TYPES else "Micro"
                event["event_category"] = category

            # ---- MACRO EVENT STATE & ID RESOLUTION ----
            is_macro_close = False
            if category == "Macro":
                event_name = event.get("name", "")
                existing_macro = next((m for m in active_macros if m.get("name") == event_name), None)
                
                if event.get("status") == "Started":
                    if not existing_macro:
                        event["started_chapter"] = chapter_number
                        event["original_id"] = event_id
                        active_macros.append(event)
                elif event.get("status") == "Ended":
                    if existing_macro:
                        event_id = existing_macro.get("original_id", event_id)
                        active_macros = [m for m in active_macros if m.get("name") != event_name]
                        is_macro_close = True

            # Stamp the resolved id + chapter onto the event itself so the stored event log is a
            # linkable structure (macro/micro can be joined by id, not just by name).
            event["event_id"] = event_id
            event["chapter"] = chapter_number

            # Entity Resolution for all participants — through the SINGLE guarded path so junk,
            # generic roles, and mistyped participants ("Empire" as CHARACTER) are handled here too.
            for raw_name in event.get("participants", []):
                s = self._safe_str(raw_name)
                if not s:
                    continue
                hint_type = entity_type_map.get(s.lower(), "CHARACTER")
                canon_id, e_type = self._register_entity(s, get_entity_context(s), chapter_number, hint_type)
                if not canon_id:
                    continue
                resolved_participants.append(canon_id)
                if e_type == "CHARACTER": auto_arc_characters.add(canon_id)
                elif e_type == "LOCATION": auto_arc_locations.add(canon_id)
                elif e_type == "ITEM": auto_arc_items.add(canon_id)
                elif e_type in ["ORGANIZATION", "FACTION", "FAMILY", "CLAN"]: auto_arc_organizations.add(canon_id)

            # Extract explicitly typed entities from event roles
            if "location" in event and event["location"]:
                resolved_id, _ = self._register_entity(event["location"], get_entity_context(self._safe_str(event["location"])), chapter_number, "LOCATION")
                if resolved_id:
                    self.graph.link_entity_to_event(resolved_id, event_id, "LOCATION")
                    auto_arc_locations.add(resolved_id)
            if "target_item" in event and event["target_item"]:
                resolved_id, _ = self._register_entity(event["target_item"], get_entity_context(self._safe_str(event["target_item"])), chapter_number, "ITEM")
                if resolved_id:
                    self.graph.link_entity_to_event(resolved_id, event_id, "TARGET_ITEM")
                    auto_arc_items.add(resolved_id)

            # Create Graph Node
            if is_macro_close:
                self.graph.update_event_end(event_id, chapter_number)
            else:
                self.graph.create_event(
                    event_id=event_id,
                    event_type=event.get("event_type"),
                    category=category,
                    chapter=chapter_number,
                    properties={"name": event.get("name", ""), "status": event.get("status", ""),
                                "description": self._safe_str(event.get("description", "")),
                                # Arc identity stamped directly on the node so end-stage retrieval can
                                # filter/group events by arc and join to the arc's summary (which lives
                                # once in the vector store, keyed by arc) WITHOUT a graph traversal.
                                "arc": arc_number, "arc_id": arc_id}
                )
            
            # Link Event to Arc
            self.graph.link_event_to_arc(event_id, arc_id)

            # Dedupe participants (a canonical id can be resolved more than once per event).
            resolved_participants = list(dict.fromkeys(resolved_participants))

            # Link Participants & Causality
            self.graph.link_participants(event_id, resolved_participants)

            last_shared_event = self.graph.find_last_shared_event(resolved_participants, chapter_number)
            if last_shared_event:
                self.graph.create_same_thread_edge(event_id, last_shared_event)

            # Causality: attach an explicit cause (e.g. Combat explicit_cause / Death cause) so the
            # graph is backtrackable. A free-text reason becomes a (:Cause) node.
            cause_text = self._safe_str(event.get("explicit_cause")) or self._safe_str(event.get("cause"))
            if cause_text:
                self.graph.link_event_cause(event_id, cause_text=cause_text)

            # Micro -> Macro linking: attach this micro event to the macro it happened within.
            if category == "Micro" and event.get("parent_macro_event_id"):
                parent_name = event.get("parent_macro_event_id")
                parent_macro = next((m for m in active_macros if m.get("name") == parent_name), None)
                if parent_macro and parent_macro.get("original_id"):
                    # Record the parent's actual event_id on the micro event so the stored log
                    # links by id, and write the graph edge.
                    event["parent_event_id"] = parent_macro["original_id"]
                    self.graph.link_micro_to_macro(event_id, parent_macro["original_id"])

            # Explicit Schema Dispatching for Graph Edges
            roles = event.get("roles", {})
            if not isinstance(roles, dict):
                roles = {}
                
            e_type = event.get("event_type")
            
            def _resolve(ent, e_type_str="CHARACTER"):
                s = self._safe_str(ent)
                if not s:
                    return None
                # Route through the guarded path so role entities ("Empire", "None", "shopkeepers")
                # get type-corrected / filtered / generic-handled like everything else.
                canon, _ = self._register_entity(s, get_entity_context(s), chapter_number, e_type_str)
                return canon

            def _resolve_list(entities, e_type_str="CHARACTER"):
                results = []
                if isinstance(entities, list):
                    for e in entities:
                        r = _resolve(e, e_type_str)
                        if r: results.append(r)
                elif isinstance(entities, (str, dict)):
                    r = _resolve(entities, e_type_str)
                    if r: results.append(r)
                return results

            # ==========================================
            # EVENT DISPATCH (Graph edge creation)
            # ==========================================

            if e_type == "Item_Transfer":
                giver = _resolve(roles.get("giver") or roles.get("giver_or_loser"))
                receiver = _resolve(roles.get("receiver") or roles.get("receiver_or_winner"))
                item = _resolve(event.get("item"), "ITEM")
                if item: auto_arc_items.add(item)
                if item and (giver or receiver):
                    self.graph.link_item_transfer(event_id, giver, receiver, item)
                
            elif e_type == "Affiliation_Change":
                member = _resolve(roles.get("member") or roles.get("character"))
                faction = _resolve(roles.get("faction"), "ORGANIZATION")
                if faction: auto_arc_organizations.add(faction)
                action = event.get("action", "Joined")
                if member and faction:
                    self.graph.link_affiliation_change(event_id, member, faction, action)
                
            elif e_type == "Vitality_Change":
                target = _resolve(roles.get("target"))
                caused_by = _resolve(roles.get("caused_by_entity"))
                if target:
                    self.graph.link_status_condition(event_id, target, caused_by)

            elif e_type in ("Attribute_Change", "Attribute_Reveal"):
                target = _resolve(roles.get("target"))
                if target:
                    self.graph.link_participants(event_id, [target])

            elif e_type == "Combat_Event":
                victor = _resolve(roles.get("victor"))
                defeated = _resolve(roles.get("defeated"))
                aggressors = _resolve_list(roles.get("aggressors"))
                defenders = _resolve_list(roles.get("defenders"))
                all_combatants = aggressors + defenders
                if all_combatants:
                    self.graph.link_participants(event_id, all_combatants)
                    for c in all_combatants: auto_arc_characters.add(c)
                if victor or defeated:
                    self.graph.link_combat(event_id, victor, defeated)
                
            elif e_type == "Relationship_Change":
                source = _resolve(roles.get("source") or roles.get("party_a"))
                target = _resolve(roles.get("target") or roles.get("party_b"))
                if source and target:
                    # Persist WHAT the relationship is so "Father-Son", "Allies", etc. are queryable.
                    self.graph.link_relationship_change(
                        event_id, source, target,
                        relationship=event.get("new_relationship"),
                        action=event.get("action")
                    )
                
            elif e_type == "Identity_Reveal":
                # Graph edge only — aliases already registered in Pre-Processing Pass
                rev = _resolve(roles.get("revealed_entity"))
                alias = _resolve(roles.get("alias_exposed"))
                if rev and alias:
                    self.graph.link_identity_reveal(event_id, rev, alias)
                
            elif e_type == "Title_Change":
                # Schema carries old_name/new_name at the top level; tolerate role-key variants.
                target = _resolve(event.get("old_name") or roles.get("character") or roles.get("target"))
                new_title = self._safe_str(event.get("new_name")) or self._first_str(roles, ["new_title", "title", "new_name"])
                if target and new_title:
                    self.graph.link_title_change(event_id, target, new_title)
                
            elif e_type == "Resource_Discovery":
                disc = _resolve(roles.get("discoverer"))
                res = _resolve(event.get("resource"), "ITEM")
                loc = _resolve(event.get("location"), "LOCATION")
                if res: auto_arc_items.add(res)
                if loc: auto_arc_locations.add(loc)
                if disc and res:
                    self.graph.link_resource_discovery(event_id, disc, res, loc)
                
            elif e_type == "Location_State_Change":
                loc = _resolve(event.get("location"), "LOCATION")
                caused_by = _resolve(roles.get("caused_by"))
                if loc: auto_arc_locations.add(loc)
                if loc:
                    self.graph.link_location_state_change(event_id, loc, caused_by)
                
            elif e_type == "Location_Hierarchy_Reveal":
                parent = _resolve(event.get("parent_location"), "LOCATION")
                child = _resolve(event.get("child_location"), "LOCATION")
                if parent: auto_arc_locations.add(parent)
                if child: auto_arc_locations.add(child)
                if parent and child:
                    self.graph.link_location_hierarchy(event_id, parent, child)
                
            elif e_type == "Scheme_Activation":
                mastermind = _resolve(roles.get("mastermind"))
                target = _resolve(roles.get("target"))
                if mastermind:
                    self.graph.link_scheme_activation(event_id, mastermind, target)
                
            elif e_type == "Prophecy_or_Vow":
                swearer = _resolve(roles.get("swearer"))
                target = _resolve(roles.get("target"))
                if swearer:
                    self.graph.link_prophecy(event_id, swearer, target)

            elif e_type == "Breakthrough":
                cultivator = _resolve(roles.get("cultivator"))
                if cultivator:
                    self.graph.link_participants(event_id, [cultivator])
                    auto_arc_characters.add(cultivator)

            elif e_type == "Ability_Evolution":
                cultivator = _resolve(roles.get("cultivator"))
                if cultivator:
                    self.graph.link_participants(event_id, [cultivator])
                    auto_arc_characters.add(cultivator)

            elif e_type == "Ability_Acquisition":
                learner = _resolve(roles.get("learner"))
                teacher = _resolve(roles.get("teacher_or_source"))
                if learner:
                    self.graph.link_participants(event_id, [learner])
                    auto_arc_characters.add(learner)
                if teacher:
                    self.graph.link_participants(event_id, [teacher])

            elif e_type == "Marriage_Event":
                party_a = _resolve(roles.get("party_a"))
                party_b = _resolve(roles.get("party_b"))
                action = event.get("action", "Married")
                if party_a and party_b:
                    self.graph.link_marriage(event_id, party_a, party_b, action)

            elif e_type == "Death_Event":
                deceased = _resolve(roles.get("deceased"))
                killer = _resolve(roles.get("killer"))
                if deceased:
                    self.graph.link_death(event_id, deceased, killer)
                    auto_arc_characters.add(deceased)

            elif e_type == "Travel_Event":
                origin = _resolve(event.get("origin") or roles.get("origin"), "LOCATION")
                destination = _resolve(event.get("destination") or roles.get("destination"), "LOCATION")
                travelers = _resolve_list(roles.get("travelers"))
                if destination: auto_arc_locations.add(destination)
                if origin: auto_arc_locations.add(origin)
                if travelers:
                    self.graph.link_participants(event_id, travelers)
                    for t in travelers: auto_arc_characters.add(t)
                if destination:
                    self.graph.link_entity_to_event(destination, event_id, "DESTINATION")
                if origin:
                    self.graph.link_entity_to_event(origin, event_id, "ORIGIN")

            elif e_type in ("Abstract_Anomaly", "Lore_Exposition"):
                # No specific graph edges beyond participants
                pass

            else:
                # Fallback for unknown types
                for role_name, entities in roles.items():
                    if isinstance(entities, list):
                        for e in entities:
                            r_e = _resolve(e)
                            if r_e:
                                self.graph.link_participants(event_id, [r_e])
                    elif isinstance(entities, (str, dict)):
                        r_e = _resolve(entities)
                        if r_e:
                            self.graph.link_participants(event_id, [r_e])

            # ==========================================
            # REIFICATION: connect every role-player to the EVENT node with its role name, so the
            # event is the hub (entity<->entity edges above are secondary convenience edges).
            # ==========================================
            reified_roles = {}
            for rname, rval in roles.items():
                ids = _resolve_list(rval) if isinstance(rval, list) else ([_resolve(rval)] if rval else [])
                ids = [i for i in ids if i]
                if ids:
                    reified_roles[rname] = ids
            # Typed top-level fields also become event-role players.
            for fld, ftype in (("item", "ITEM"), ("target_item", "ITEM"), ("location", "LOCATION"),
                               ("origin", "LOCATION"), ("destination", "LOCATION"), ("resource", "ITEM"),
                               ("ability", "ABILITY"), ("parent_location", "LOCATION"), ("child_location", "LOCATION")):
                if event.get(fld):
                    rid = _resolve(event.get(fld), ftype)
                    if rid:
                        reified_roles.setdefault(fld, []).append(rid)
            if reified_roles:
                self.graph.link_roles(event_id, reified_roles)

            # Handle Deltas (State Overwrites / History)
            for delta in event.get("deltas", []):
                if not isinstance(delta, dict):
                    continue
                delta_entity = delta.get("entity") or delta.get("entity_name") or delta.get("name")
                delta_property = delta.get("property") or delta.get("property_name")
                delta_value = delta.get("new_value") or delta.get("value")
                if not delta_entity or not delta_property or delta_value is None:
                    logging.warning(f"Skipping malformed delta (missing entity/property/new_value): {delta}")
                    continue
                resolved_entity, _ = self._register_entity(delta_entity, chapter_context, chapter_number, "CHARACTER")
                if not resolved_entity:
                    continue
                is_history = (delta_property == "vitality_history")
                self.graph.apply_delta(
                    normalized_name=resolved_entity,
                    property_name=delta_property,
                    new_value=delta_value,
                    is_history=is_history,
                    chapter=chapter_number
                )



            # (Micro -> Macro PART_OF edge is created earlier, right after participant linking.)

            # (Lore_Exposition power-system capture + noise filtering now happens up-front in the
            # deterministic noise filter at the top of process_events.)

            # (Death vitality='deceased' is set inside graph.link_death — no duplicate write here.)

        # ---- MACRO EVENT AUTO-EXPIRY ----
        # Macro events can legitimately span a whole arc, so we keep them active up to ARC_SIZE
        # chapters. Anything older that was never explicitly Ended is force-closed in the graph
        # (so its ENDED_IN chapter is set for range queries) before being dropped from the
        # active list. Arc-boundary force-close is handled by the pipeline at arc completion.
        MAX_MACRO_AGE = self.arc_size
        still_active = []
        for m in active_macros:
            if chapter_number - m.get("started_chapter", chapter_number) <= MAX_MACRO_AGE:
                still_active.append(m)
            else:
                oid = m.get("original_id")
                if oid:
                    self.graph.update_event_end(oid, chapter_number)
                    logging.info(f"Force-closed stale macro event '{m.get('name')}' at chapter {chapter_number}.")
        active_macros = still_active

        # Append auto-resolved entities to the current Arc State
        current_arc = self.state_manager.load_current_arc()
        for char in auto_arc_characters:
            if char not in current_arc.get("important_characters", []):
                current_arc.setdefault("important_characters", []).append(char)
        for loc in auto_arc_locations:
            if loc not in current_arc.get("important_locations", []):
                current_arc.setdefault("important_locations", []).append(loc)
        for item in auto_arc_items:
            if item not in current_arc.get("important_items", []):
                current_arc.setdefault("important_items", []).append(item)
        for org in auto_arc_organizations:
            if org not in current_arc.get("important_organizations", []):
                current_arc.setdefault("important_organizations", []).append(org)
                
        self.state_manager.save_current_arc(current_arc)

        # Save event logs and active macro state
        self.state_manager.append_to_all_events_log(chapter_number, events_data.get("events", []))
        self.state_manager.save_active_macro_events(active_macros)



    # ==================================================
    # RECENT SUMMARIES
    # ==================================================

    def get_recent_summaries(self):
        checkpoint = self.state_manager.load_checkpoint()
        latest = checkpoint["last_processed_chapter"]
        summaries = []
        start = max(1, latest - self.context_window + 1)
        for chapter_no in range(start, latest + 1):
            path = self.chapter_summary_dir / f"chapter_{chapter_no}.json"
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    summary_data = json.load(f)
                    summary_data["chapter_no"] = chapter_no
                    summaries.append(summary_data)
        return summaries

    # ==================================================
    # SAVE CHAPTER SUMMARY
    # ==================================================

    def save_chapter_summary(self, chapter_number, summary):
        path = self.chapter_summary_dir / f"chapter_{chapter_number}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    # ==================================================
    # VALIDATION
    # ==================================================

    def validate_chapter_response(self, response):
        if "chapter_summary" not in response:
            raise ValueError("Missing chapter_summary")
        summary_text = response["chapter_summary"].get("summary", "")
        if len(summary_text.strip()) < 50:
            raise ValueError("Generated summary is empty or too short. The LLM failed to write content.")
        if "arc_update" not in response:
            raise ValueError("Missing arc_update")
        if "events_data" not in response:
            raise ValueError("Missing events_data array. The LLM failed to extract graph events.")