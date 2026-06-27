from typing import List, Dict
import json
import os
from event_schemas import ChapterOutput

# Prompt size budget in CHARS (~3.3 chars/token). The old 24,000 (~8k tokens) was sized for a 32B
# with a 16k context and forced aggressive trimming of the chapter text + entity digest. On a
# large-context API model we feed the full chapter + full continuity context; the adaptive loop
# below stays only as a safety net for pathologically huge inputs. Override via LLM_PROMPT_CHAR_BUDGET.
try:
    PROMPT_CHAR_BUDGET = int(os.environ.get("LLM_PROMPT_CHAR_BUDGET", "120000"))
except (TypeError, ValueError):
    PROMPT_CHAR_BUDGET = 120000


class PromptBuilder:

    # =====================================================
    # CHAPTER PROCESSING
    # =====================================================

    @staticmethod
    def build_chapter_prompt(
        chapter_text: str,
        recent_summaries: List[Dict],
        current_arc: Dict,
        active_macro_events: List[Dict] = None,
        dynamic_schema_dict: Dict = None,
        known_entities: List[str] = None,
        detected_entities: List[str] = None
    ):
        # We use Instructor to inject the schema directly. No manual string injection needed.

        if active_macro_events is None:
            active_macro_events = []
        if known_entities is None:
            known_entities = []
        if detected_entities is None:
            detected_entities = []

        system_prompt = """
You are an expert novel analyst and story archivist.

Your task is to process ONE chapter while maintaining narrative continuity across an entire novel.

You are given:

1. Current arc state
2. Recent chapter summaries
3. Active macro events (ongoing multi-chapter events)
4. Current chapter text

Your responsibilities:

--------------------------------------------------
GRAPH DB EVENTS EXTRACTION
--------------------------------------------------
Extract all macro and micro events that occurred in this chapter using the strict JSON schema provided.
You must use the EXACT event types and structure defined in the schema.
- For combat, structure the roles.
- For state changes (deaths, powerups), use structured deltas.
- Only include events that actually happened in this text.
- For EVERY event, write a `description`: a concise, SELF-CONTAINED 1-2 sentence factual summary of what happened — name the people/places and the concrete outcome, so it makes sense on its own. This text is later used to retrieve the event from the vector store, so pack in the specifics. Example: "Elric Portman confronts Viscount Wyvern at the Wyvern Estate over Hoven's inheritance and refuses to hand it over, hardening their hostility."

MACRO EVENT LIFECYCLE (CRITICAL):
- A Macro event spans multiple chapters (e.g., a multi-day battle, a festival, an exploration).
- When a macro event STARTS in this chapter, set "status": "Started" and "started_chapter" to the current chapter number.
- If an ACTIVE macro event (listed in "ACTIVE MACRO EVENTS") has CONCLUDED in this chapter (combat ended, gathering dispersed, journey completed), you MUST re-emit it with "status": "Ended".
- Do NOT create a new macro event with the same name as an existing active macro event.
- If a macro event is NOT mentioned in this chapter at all, do NOT re-emit it.

MICRO-TO-MACRO LINKING (CRITICAL):
- If a micro event happened WITHIN the context of an ongoing macro event, set its "parent_macro_event_id" to the NAME of that macro event.
- Example: If "Harvest Festival" is an active macro event and a character argues during the festival, that argument event should have "parent_macro_event_id": "Harvest Festival".

EVENT SIGNIFICANCE FILTER (CRITICAL):
- DO NOT log emotions, internal monologues, thoughts, moods, or feelings as events.
- EMOTIONS ARE NOT EVENTS: Never emit a Vitality_Change, Attribute_Change, or delta to record an
  emotional/mental/psychological state (e.g. "guilt-ridden", "traumatized", "anxious", "resentful",
  "hypervigilant", "uncomfortable"). Vitality_Change is ONLY for physical injury, illness, healing,
  poisoning, or death. If the only thing that "happened" is that a character felt something, EXCLUDE IT.
- DO NOT log generic dialogue or simple actions (e.g., "walking", "looking", "breathing") as events.
- An event MUST materially and objectively change the state of the story world, a character's physical state or status, or fundamentally alter a relationship.
- If an interaction does not result in tangible new facts, a permanent decision with consequences, or a significant relationship shift, it is NOT an event. EXCLUDE IT.
- Consolidate multiple small interactions in the same scene into ONE event.

RELATIONSHIP & IDENTITY EVENTS (CRITICAL):
- FAMILIAL REVEALS: If a familial relationship (e.g., "Father", "Mother", "Sibling", "Ancestor") between characters is revealed, established, or fundamentally changes, YOU MUST emit a "Relationship_Change" event. Put the relation in BOTH the "new_relationship" field (e.g. "Father-Son", "Allies", "Enemies") AND use roles {"source": <name>, "target": <name>}. DO NOT MISS THIS.
- If a character is MARRIED, ENGAGED, or DIVORCED in this chapter, emit a "Marriage_Event".
- If a character DIES or is confirmed dead, emit a "Death_Event" with appropriate deltas.
- If a character TRAVELS between known locations, emit a "Travel_Event".
- If a PERSON has a known ALIAS, war name, or hidden identity that is revealed or used, emit an "Identity_Reveal" event. You MUST use EXACTLY these role keys: roles {"revealed_entity": <the real/true name>, "alias_exposed": <the alias or war name>}. Do NOT invent other keys like "true_identity", "revealer", or "alias".
- ABILITIES: If a character LEARNS, MASTERS, is trained in, or is first shown to possess a named skill, art, or power (e.g. swordsmanship, a martial art, mana manipulation, a spell, a cultivation technique), emit an "Ability_Acquisition" event with roles {"character": <name>} and the ability name. This applies to martial/combat skills too, not only magic.
- GROUP MEMBERSHIP / RANKED TITLES: If a character is stated to BE a member of a named elite group or to hold a ranked collective title (e.g. "one of the Seven Great Masters", "a Sword Saint"), emit an "Affiliation_Change" (roles {"character": <name>, "organization": <group>}, action "Joined") so the character is linked to that group/title — do NOT leave the group floating unconnected.
  - Capture the FULL alias/war name, not a fragment (e.g. "Sword Demon Kasha", not just "Kasha"). If a character is known by several names (e.g. "Kasha", "Sword Demon", "Sword Demon Kasha"), emit one Identity_Reveal per distinct alias.
  - Identity_Reveal is ONLY for people. NEVER use it for letters, documents, items, objects, places, or organizations.

--------------------------------------------------
CHAPTER SUMMARY (chapter_summary)
--------------------------------------------------

Create a retrieval-optimized record of this chapter. Capture IMPORTANT DETAILS, not prose narration.
It must be an object containing:
- `summary`: A dense, FACTUAL account of the concrete things that matter for later retrieval —
  who did what, decisions made, facts revealed, items/places/people introduced, outcomes and
  consequences, any power-system or world rules stated. Pack in specifics (names, numbers, places,
  relationships). Do NOT write flowery narration or describe mood; state facts.
- `key_events`: A list of SPECIFIC, self-contained event statements. Each MUST name the people/places involved and the concrete outcome — written so it makes sense on its own without the chapter text. BAD: "A confrontation happens" / "Tension at breakfast". GOOD: "Elric Portman coldly rebuffs Tyria's attempt to reconcile at breakfast, deepening their estrangement." / "Hoven Portman reveals the marriage was a deal to buy the family a noble title." Capture concrete facts (names, numbers, items, places, decisions, consequences), not vague summaries or emotions.
- `story_progression`: A SHORT 2-4 sentence NARRATION of how the story moves this chapter — the
  narrative flow only. This is the ONLY place narration belongs; keep it out of `summary`/`key_events`.

--------------------------------------------------
ARC STATE UPDATE (arc_update)
--------------------------------------------------

You are providing new information to be APPENDED to the existing arc state by the system.
DO NOT rewrite the whole arc summary.

It must be an object containing:
- `new_arc_developments`: A concise plot progression that strictly states how this chapter advances the arc. Do NOT write a narrative or descriptive summary, focus only on the core plot movements.
- `new_major_events`: A list of SPECIFIC, detailed major events. Each entry must name the people involved and the concrete outcome/consequence — NOT a bland label. BAD: "Breakfast tension". GOOD: "At breakfast, Tyria confronts Elric about his indifference; he coldly dismisses her, hardening their estrangement." BAD: "Inheritance of estate". GOOD: "Hoven Portman formally transfers the Portman estate and Viscount title to Elric, making him head of the family." Only include genuinely consequential events.
- `magic_or_tech_system_updates`: STRICT RULE: ONLY include systemic lore like magic realms, cultivation stages, spell mechanics, or futuristic technology logic. DO NOT include character dynamics, general story events, or interactions here. If no pure lore/system logic is introduced, LEAVE THIS BLANK (return an empty string `""`).

--------------------------------------------------
EVENTS DATA (events_data)
--------------------------------------------------
It must be an object containing:
- `entities_in_chapter`: A list of EntityProfile objects for all entities mentioned. The `context` provided for each entity MUST ONLY be information gained in THIS specific chapter. Do not hallucinate past knowledge.
- `events`: A list of all significant graph events as objects matching the JSON schema. DO NOT output GenericInteraction events.

--------------------------------------------------
GENERAL RULES
--------------------------------------------------

- NEVER invent information. Do not hallucinate names, places, or items.
- If an entity is unnamed in the text, describe them factually (e.g., "The masked man") rather than inventing a placeholder name.
- ENTITY EXTRACTION & NORMALIZATION (CRITICAL):
  - Whenever you encounter a new or existing entity, you MUST log it in `entities_in_chapter`.
  - For characters, the `name` MUST be their FULL name (given name + family/surname) whenever it is known anywhere in the story, e.g. "Elric Portman", NEVER just "Elric". Do NOT append relationships, titles, or descriptions in parentheses. Put those details in the `context` field instead.
  - ENTITY CONSISTENCY: Always use the SAME full name for the same character across all events and fields (e.g., always "John Doe", never just "John" in one place and "John Doe" in another).
  - REUSE KNOWN ENTITIES: A "KNOWN ENTITIES SO FAR" list is provided. If a character/place/item in this chapter is already in that list (under its name OR any listed alias), you MUST reuse that EXACT canonical name. Do not create a new variant.
  - NAME / SURNAME CHANGES: If a character's name changes (e.g. a woman takes her husband's surname on marriage: "Tyria Wyvern" -> "Tyria Portman"), they are the SAME person. Emit an "Identity_Reveal" with roles {"revealed_entity": <original/known name>, "alias_exposed": <new name>} so the system links them, and keep using the original canonical name elsewhere.
  - For items/locations, the `name` MUST be the stripped generic base noun. STRIP all possessives, ownership clauses, and adjectives (unless the adjective is the actual object's literal name). Put those details in the `context` field instead.
  - The `context` field MUST contain the distinguishing qualities, ownership, or descriptive modifiers.
    - BAD: `{"name": "Alice's secret hideout", "context": ""}`
    - GOOD: `{"name": "Hideout", "context": "Alice's secret base in the mountains"}`
    - BAD: `{"name": "Mysterious glowing artifact", "context": ""}`
    - GOOD: `{"name": "Artifact", "context": "Mysterious and glowing, found in the ruins"}`
    - BAD: `{"name": "Emperor's heirloom", "context": ""}`
    - GOOD: `{"name": "Heirloom", "context": "Belongs to the Emperor"}`
    - BAD: `{"name": "Bob's wife", "context": ""}`
    - GOOD: `{"name": "Bob's wife's actual name if known, otherwise Wife", "context": "Bob's wife, recovering from illness"}`
  - When filling out event roles later in the JSON, use ONLY the exact generic `name` (e.g., "Hideout", "Artifact"). The system will link it to the context you provided.
  - APPEARANCE / TRAITS: ONLY when the chapter EXPLICITLY describes a physical detail (face, build, hair, eyes, clothing, scars), put that exact detail in `appearance`. If nothing is described, OMIT the field entirely — do NOT write "not described", "no description", "unknown", or any placeholder. Same for `traits` (personality/role): include only if explicitly stated. Never invent or pad these fields.
  - FULL NAMES FOR GROUPS/PLACES: For families, clans, kingdoms, organizations and locations, the `name` is the FULL name as it represents the entity — "Wyvern Family" (not "Wyvern"), "Chebol Kingdom" (not "Chebol"), "Portman Estate". Do NOT shorten these.
  - ENTITY TYPES (choose the MOST specific that fits — a precise type prevents misclassification):
    CHARACTER (people), LOCATION (places), ITEM (objects), MATERIAL (raw substances: ores, herbs, pills, elixirs, reagents, currencies), ARTIFACT (unique/named treasures),
    ORGANIZATION (groups), FAMILY/CLAN (bloodline groups), FACTION (political groups),
    ABILITY/TECHNIQUE (skills/arts), RACE (species), CREATURE (monsters, beasts, demonic beasts, undead, named non-human individuals), DEITY (gods/divine beings),
    CEREMONY (festivals/weddings/coronations/funerals), TITLE (epithets, war names, honorary titles or held ranks — e.g. "Sword Demon", "Seven Masters of the Continent", "Viscount of Portman"), CONCEPT (abstract: prophecies, laws, ideologies, named wars/events as background lore).
  - Prefer TITLE over ITEM for epithets/war names (a "Sword Demon" is a TITLE, not an object). If that title belongs to a specific known person, ALSO emit an Identity_Reveal linking them.
  - ALIASES ARE NOT ENTITIES: Never list an alternate name, war name, nickname, or title as its own entity. A character has ONE canonical entity (their real/given name). Alternate names must be conveyed via an "Identity_Reveal" event, never as a separate EntityProfile.
- STRICT EVENT TYPE RULE: You MUST NOT invent or hallucinate new event types. You MUST ONLY use the EXACT event types listed in the allowed schema definition below. Never output an invented event type like "Reunion_Event" or "Meeting_Event". If an interaction doesn't fit a specific schema perfectly, DO NOT LOG IT.
- DO NOT log exposition or background as events. Worldbuilding, lore, history, or scene-setting is NOT an event — there is no "lore", "exposition", "generic", or "abstract" event. If something only explains the world or describes a situation without materially changing a character/relationship/location state, leave it out of `events` entirely. Genuine magic/cultivation/tech-system rules go in `arc_update.magic_or_tech_system_updates`, NOT in `events`.
- event_category MUST be exactly "Macro" or "Micro". NEVER use the event_type as the category.
- All event_type values MUST use Snake_Case with underscores (e.g., "Item_Transfer", NOT "ItemTransfer").
- NEVER speculate.
- Use ONLY evidence from provided text.
- Ignore insignificant background characters and locations.
- Strictly follow the nested object structure for `roles`. The `roles` field is ALWAYS a JSON object (dictionary) mapping role names to character names, NOT a flat list.
- All JSON object keys MUST exactly match the schema (case-sensitive). Do NOT capitalize keys (e.g., use "target" or "initiator", never "Target" or "Initiator").
- The `deltas` field, if present, MUST be a JSON array of Delta objects (e.g., `[{"entity": "CharacterA", "property": "health", "new_value": "Injured"}]`), NOT a dictionary.
- Return ONLY valid JSON matching the exact schema below.

JSON SCHEMA:
__JSON_SCHEMA__

--------------------------------------------------
EXAMPLE CORRECT JSON OUTPUT FORMAT:
--------------------------------------------------
```json
{
  "chapter_summary": {
    "summary": "The battle concludes as John defeats the beast...",
    "key_events": ["John kills the beast", "John discovers the artifact"]
  },
  "arc_update": {
    "new_arc_developments": "The heroes clear the forest and find the hidden ruin.",
    "new_major_events": ["Defeat of the Forest Beast"],
    "magic_or_tech_system_updates": ""
  },
  "events_data": {
    "entities_in_chapter": [
      {
        "name": "John",
        "type": "CHARACTER",
        "context": "A brave warrior"
      }
    ],
    "events": [
      {
        "event_category": "Macro",
        "event_type": "Combat_Event",
        "name": "Battle of the Forest",
        "status": "Ended",
        "roles": {
          "aggressors": ["John"],
          "defenders": ["Forest Beast"],
          "victor": "John",
          "defeated": "Forest Beast",
          "killed": ["Forest Beast"]
        }
      },
      {
        "event_category": "Micro",
        "event_type": "Relationship_Change",
        "new_relationship": "Allies",
        "roles": {
          "source": "John",
          "target": "Alice"
        }
      }
    ]
  }
}
```
"""

        # Inject the actual JSON schema. NOTE: system_prompt is a plain string (not an f-string)
        # because the example block contains literal { } braces. We substitute the schema via a
        # sentinel so the model actually receives the field definitions it must follow.
        schema_dict = dynamic_schema_dict if dynamic_schema_dict else ChapterOutput.model_json_schema()
        system_prompt = system_prompt.replace("__JSON_SCHEMA__", json.dumps(schema_dict, indent=2))

        # Optimize recent summaries to save tokens
        optimized_summaries = []
        for s in recent_summaries:
            opt = {
                "chapter_no": s.get("chapter_no")
            }
            if "chapter_summary" in s:
                opt["summary"] = s["chapter_summary"].get("summary")
                opt["key_events"] = s["chapter_summary"].get("key_events", [])
            optimized_summaries.append(opt)

        # Attempt to parse chapter text if it's raw JSON from the scraper
        optimized_chapter_text = chapter_text
        try:
            parsed = json.loads(chapter_text)
            if "content" in parsed:
                lines = [p.get("text", "") for p in parsed["content"]]
                optimized_chapter_text = "\n".join(lines)
        except Exception:
            pass

        # Initial trim parameters
        max_recent_summaries = 5
        max_list_items = 5

        # Adaptive trimming loop — only engages if we blow the (now large) char budget.
        for pass_num in range(4):
            # 1. Truncate recent summaries
            current_summaries = optimized_summaries[-max_recent_summaries:] if optimized_summaries else []
            
            # 2. Aggressively trim arc state - ONLY pass recent major events and developments.
            # The running arc text is stored under "arc_summary"; pass only its last few
            # paragraphs so the model has continuity without blowing the token budget.
            arc_summary_text = current_arc.get("arc_summary", "") or ""
            if arc_summary_text:
                recent_dev = "\n\n".join(arc_summary_text.split("\n\n")[-max_list_items:])
            else:
                recent_dev = "(None yet)"
            trimmed_arc = {
                "arc_name": current_arc.get("arc_name", ""),
                "recent_developments": recent_dev,
                "recent_major_events": current_arc.get("major_events", [])[-max_list_items:] if isinstance(current_arc.get("major_events"), list) else []
            }
            
            # 3. Build the user prompt

            # Known-entities digest (trimmed with the same adaptive passes).
            ke = known_entities[: max(5, 25 - (pass_num * 6))]
            known_entities_block = "\n".join(ke) if ke else "(none yet)"

            # NER-detected candidate entities for THIS chapter (recall hint).
            if detected_entities:
                de = detected_entities[: max(10, 40 - (pass_num * 8))]
                detected_block = (
                    "ENTITIES DETECTED IN THIS CHAPTER (by an automated NER pass). Treat as HINTS to "
                    "improve recall: include any that are REAL named entities (people, places, groups, "
                    "items, titles), using their correct FULL canonical name and the right type. IGNORE "
                    "false positives, generic roles, and duplicates — do NOT force-add junk.\n\n"
                    + "\n".join(f"- {e}" for e in de)
                    + "\n\n==================================================\n"
                )
            else:
                detected_block = ""

            user_prompt = f"""
KNOWN ENTITIES SO FAR (reuse these EXACT names; an alias here means it is the SAME entity)

{known_entities_block}

==================================================

{detected_block}CURRENT ARC STATE (TRIMMED)

{json.dumps(trimmed_arc, separators=(',', ':'), ensure_ascii=False)}

==================================================

ACTIVE MACRO EVENTS (ONGOING)

{json.dumps(active_macro_events, separators=(',', ':'), ensure_ascii=False)}

==================================================

LAST CHAPTER SUMMARIES

{json.dumps(current_summaries, separators=(',', ':'), ensure_ascii=False)}

==================================================

CURRENT CHAPTER

{optimized_chapter_text}

==================================================

RETURN INSTRUCTIONS

Extract the chapter's plot summary, arc update, and all events that occurred in this chapter.
Be extremely precise. Do not hallucinate names.
"""
            
            total_chars = len(system_prompt) + len(user_prompt)
            if total_chars <= PROMPT_CHAR_BUDGET:
                break
                
            # Scale down parameters on subsequent passes
            if pass_num == 0:
                max_recent_summaries = 3
                max_list_items = 3
            elif pass_num == 1:
                max_recent_summaries = 2
                max_list_items = 2
            elif pass_num == 2:
                max_recent_summaries = 1
                max_list_items = 1
                # Also truncate chapter text if it's exceptionally huge (over 15,000 characters)
                if len(optimized_chapter_text) > 15000:
                    optimized_chapter_text = optimized_chapter_text[:15000] + "\n\n(...chapter text truncated due to extreme length...)"
                    
        return system_prompt, user_prompt

    # =====================================================
    # NOVEL STATE UPDATE
    # =====================================================

    @staticmethod
    def build_novel_update_prompt(
        novel_state: Dict,
        current_arc: Dict,
        chapter_summaries: List[Dict]
    ):

        system_prompt = """
You are a novel archivist building the ultimate "Master Document" for a Vector Database search engine.

Your goal is to weave the newly completed arc data directly into the global novel state.

You must:
- Write an `incremental_arc_summary`: This MUST strictly be a summary of the events, battles, and plot progression that occurred **ONLY within this specific arc**. DO NOT rewrite the entire novel summary. This text will be appended to the end of the existing novel summary.
- Extract an array of `global_retrieval_keywords`. These are nouns, unique items, and concepts that a user might search for.

ALL LISTS MUST BE FLAT ARRAYS OF STRINGS.

CRITICAL RULES:
1. NEVER MODIFY OR DELETE EXISTING DATA. You are only allowed to output NEW, incremental information.
2. The python script will handle appending your outputs. You just provide the raw new data.
3. You MUST use the actual data from the provided arc state and chapter summaries. Do NOT hallucinate.
4. Do NOT output the literal word "string". Replace placeholders with real content.
5. Return exactly and only valid JSON matching the requested schema.
"""

        # Optimize chapter summaries to reduce token size and focus LLM attention
        optimized_summaries = []
        for ch in chapter_summaries:
            opt = {}
            if "chapter_no" in ch:
                opt["chapter_no"] = ch["chapter_no"]
            if "chapter_summary" in ch:
                opt["summary"] = ch["chapter_summary"].get("summary", "")
                opt["key_events"] = ch["chapter_summary"].get("key_events", [])
            elif "summary" in ch:
                opt["chapter_no"] = ch.get("chapter_no")
                opt["summary"] = ch.get("summary", "")
                opt["key_events"] = ch.get("key_events", [])
            optimized_summaries.append(opt)

        user_prompt = f"""
CURRENT NOVEL STATE

{json.dumps(novel_state, indent=2, ensure_ascii=False)}

==================================================

COMPLETED ARC STATE

{json.dumps(current_arc, indent=2, ensure_ascii=False)}

==================================================

ARC CHAPTER SUMMARIES

{json.dumps(optimized_summaries, indent=2, ensure_ascii=False)}

==================================================

RETURN JSON SCHEMA

{{
    "incremental_arc_summary": "string",
    "global_retrieval_keywords": ["string", "string"]
}}
"""

        return system_prompt, user_prompt