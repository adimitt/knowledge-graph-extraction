import logging
import re
from rapidfuzz.distance import JaroWinkler
from typing import List, Dict, Optional
from vector_store import VectorStore
from graph_store import GraphStore

# Entity types that refer to the same kind of "group" and should be allowed to merge with each
# other even when the LLM labels them inconsistently (e.g. "Portman" FAMILY vs "Portman Family"
# ORGANIZATION vs "The Wyverns" FACTION). Without this, the type guard fragments one group into
# several nodes.
_GROUP_TYPES = {"FAMILY", "CLAN", "ORGANIZATION", "FACTION"}
_ITEM_TYPES = {"ITEM", "ARTIFACT", "MATERIAL"}
_ABILITY_TYPES = {"ABILITY", "TECHNIQUE"}
# Sentient/agentive beings. The LLM flip-flops between these for the same named being (e.g. a
# "Dokkaebi" is both a species and a named agent; a god may be tagged DEITY or CHARACTER). Without a
# shared class the type guard refuses to merge them, so one being fragments into several flipping
# nodes. This only ever merges entities that ALSO share a name, so it's safe.
_BEING_TYPES = {"CHARACTER", "CREATURE", "DEITY"}
_EQUIVALENCE_CLASSES = [_GROUP_TYPES, _ITEM_TYPES, _ABILITY_TYPES, _BEING_TYPES]

# Trailing nouns stripped when comparing group names so "portman family" ≈ "portman".
_GROUP_SUFFIXES = ("family", "clan", "house", "sect", "tribe", "order")

# Generic occupational/role nouns that should not become first-class, standalone characters.
# They are kept (no data loss) but flagged so retrieval can downrank them and so the pipeline can
# attach them to an owner (e.g. "the Portman butler" -> MEMBER_OF Portman family).
GENERIC_ROLE_NOUNS = {
    "butler", "maid", "servant", "guard", "guards", "soldier", "soldiers", "knight",
    "bartender", "shopkeeper", "shopkeepers", "merchant", "merchants", "innkeeper",
    "bystander", "bystanders", "citizen", "citizens", "resident", "residents", "villager",
    "villagers", "crowd", "council", "councilman", "officer", "officers", "attendant",
    "attendants", "servant", "cook", "driver", "torchbearer", "torchbearers", "messenger",
    "guardsman", "footman", "steward", "nanny", "nurse", "doctor", "priest", "monk",
}


def _types_compatible(type_a: Optional[str], type_b: Optional[str]) -> bool:
    """Two entity types are compatible (resolvable to each other) if they are equal, either is
    unknown, or they belong to the same equivalence class (group / item / ability)."""
    if not type_a or not type_b:
        return True
    a, b = type_a.upper(), type_b.upper()
    if a == b:
        return True
    for cls in _EQUIVALENCE_CLASSES:
        if a in cls and b in cls:
            return True
    return False


def _strip_group_suffix(name: str) -> str:
    toks = name.split()
    if len(toks) > 1 and toks[-1] in _GROUP_SUFFIXES:
        return " ".join(toks[:-1])
    return name

class EntityResolutionEngine:
    """
    Knowledge-Bank-First Entity Resolution Engine.
    
    Architecture:
    - The Knowledge Bank (KB) is the SINGLE SOURCE OF TRUTH for entity identity.
    - Graph nodes (Neo4j) are downstream consumers — they store relationships/events, NOT identity.
    - VectorDB (ChromaDB) stores entity context centroids for ANN fallback search only.
    
    Resolution Pipeline (3 stages):
    1. Normalize: Strip titles, articles, lowercase.
    2. KB O(1) Lookup: Check normalized key match AND scan alias lists. Fast path.
    3. KB Fuzzy + VectorDB Fallback: Multi-factor string similarity against all KB keys,
       then ANN context search. Only reached if Stage 2 misses.
    
    This engine does NOT write to the Graph. It only writes to KB + VectorDB.
    Graph writes are handled downstream by chapter_processor.py.
    """

    # Single-token honorifics/titles used by the family-relative veto. A name that LEADS with one
    # of these is a TITLED REFERENCE ("Viscount Wyvern", "Lord Wyvern"), not a given name — so it
    # must not be alias-folded onto a same-surname person, and "Viscount" vs "Viscountess" (husband
    # vs wife) must be kept distinct.
    HONORIFIC_LEAD_TITLES = frozenset({
        "mr", "mrs", "ms", "miss", "sir", "madam", "madame", "master", "mistress", "dr", "mister",
        "elder", "patriarch", "matriarch", "lord", "lady", "senior", "junior",
        "viscount", "viscountess", "count", "countess", "baron", "baroness",
        "duke", "duchess", "marquis", "marquess", "earl", "king", "queen",
        "prince", "princess", "emperor", "empress", "dame", "captain", "general",
        "commander", "chief", "saint", "father", "mother", "brother", "sister",
    })

    # Common romanized Korean (and CJK) surnames. Used to detect SURNAME-FIRST name order
    # ("Kim Dokja" = surname Kim + given Dokja) so the relative veto compares the right token. This
    # is what stops ORV's many same-surname characters ("Kim Dokja" vs "Kim Namwoon") being read as
    # one person with a name change.
    KOREAN_SURNAMES = frozenset({
        "kim", "lee", "yi", "rhee", "park", "bak", "choi", "choe", "jung", "jeong", "chung",
        "kang", "gang", "cho", "jo", "yoon", "yun", "jang", "chang", "lim", "im", "rim", "han",
        "oh", "seo", "suh", "shin", "sin", "kwon", "gwon", "hwang", "ahn", "an", "song", "yoo",
        "yu", "ryu", "you", "hong", "jeon", "jun", "chun", "ko", "go", "koh", "moon", "mun",
        "yang", "bae", "baek", "paek", "heo", "hur", "huh", "nam", "noh", "no", "roh", "ha",
        "gu", "koo", "ku", "min", "sung", "seong", "chae", "cheon", "gong", "kong", "byun",
        "byeon", "ye", "gwak", "kwak", "ju", "joo", "do", "sim", "shim", "jin", "woo", "wu",
        "eom", "um", "won", "ban", "bang", "sun", "seon",
    })

    # When the SAME name is tagged with different types across chapters, the more specific/structural
    # type wins — the LLM's loose default is CHARACTER, and it routinely personifies places ("Myeongdong
    # Station") and groups ("Myeongdong Group") as CHARACTER. A LOCATION/ORGANIZATION must never be
    # downgraded to CHARACTER.
    _TYPE_PRIORITY = {
        "LOCATION": 5, "ORGANIZATION": 5, "FACTION": 5, "FAMILY": 5, "CLAN": 5,
        "ITEM": 4, "ARTIFACT": 4, "MATERIAL": 4, "ABILITY": 4, "TECHNIQUE": 4,
        "TITLE": 4, "CONCEPT": 4, "CEREMONY": 4,
        "RACE": 3, "CREATURE": 3, "DEITY": 3,
        "CHARACTER": 1,
    }

    def _preferred_type(self, a, b) -> str:
        a = (a or "").upper()
        b = (b or "").upper()
        if not a:
            return b or "CHARACTER"
        if not b:
            return a
        return a if self._TYPE_PRIORITY.get(a, 2) >= self._TYPE_PRIORITY.get(b, 2) else b

    def _given_token(self, tokens: list) -> str:
        """The GIVEN-name token, accounting for name order (DYNAMIC, per name).
        Western names are given-first ("Tyria Wyvern" -> 'tyria'); Korean/CJK names are surname-first
        ("Kim Dokja" -> 'dokja'). A leading honorific is skipped first ("Lord Kim Dokja" -> 'dokja').
        """
        if not tokens:
            return ""
        toks = tokens[1:] if (len(tokens) > 2 and tokens[0] in self.HONORIFIC_LEAD_TITLES) else tokens
        if not toks:
            return tokens[-1]
        if len(toks) >= 2 and toks[0] in self.KOREAN_SURNAMES:
            return toks[-1]      # surname-first -> given name is the last token
        return toks[0]           # given-first -> given name is the first token

    def __init__(self, graph_store: GraphStore, vector_store: VectorStore, state_manager):
        self.graph = graph_store
        self.vectors = vector_store
        self.state = state_manager

        # Strong merge threshold
        self.MERGE_THRESHOLD = 0.94
        # Weak match threshold — creates a MAYBE_SAME_AS edge for review
        self.WEAK_MATCH_THRESHOLD = 0.78

    # ------------------------------------------------------------------
    # NORMALIZATION
    # ------------------------------------------------------------------

    def normalize_name(self, name, entity_type: str = None) -> str:
        """Strips articles (all types), and honorific titles (CHARACTERS only), lowercases for the
        blocking pass.

        Honorific stripping is restricted to characters because for LOCATION/ORGANIZATION the
        descriptive word is part of the identity — stripping "Holy"/"Ancient"/"Great" collapses
        distinct places (e.g. "Holy Empire" -> "empire"). Group names additionally drop a trailing
        family/clan/house/sect so "Portman Family" blocks to the same key as "Portman".

        Handles LLM quirks where entity names may arrive as dicts (e.g. {"name": "Alice"}).
        """
        # Coerce non-string input — LLM sometimes returns {"name": "X"} instead of "X"
        if not isinstance(name, str):
            if isinstance(name, dict):
                name = (name.get("name") or name.get("entity") or
                        name.get("character") or name.get("id") or "")
            else:
                name = str(name)
        if not name or not name.strip():
            return ""

        lower = name.lower().strip()

        # Strip leading articles for ALL types ("The Empire" vs "Empire").
        for article in ["the ", "a ", "an "]:
            if lower.startswith(article) and len(lower) > len(article):
                lower = lower[len(article):]

        etype = entity_type.upper() if isinstance(entity_type, str) else None

        # Honorific titles only matter for people. Skip for places/orgs/items.
        if etype in (None, "CHARACTER"):
            # Mundane honorifics (Mr./Viscount/...) so "Mr. Portman"/"Viscount Portman" reduce to
            # "portman" and then merge into "Hoven Portman" via the containment boost.
            lower = re.sub(r"^(mr|mrs|ms|miss|sir|madam|madame|master|dr|mister)\.?\s+", "", lower)
            titles = [
                "elder", "patriarch", "matriarch", "sect leader", "young master", "young lady",
                "lord", "lady", "brother", "sister", "senior", "junior",
                "great", "supreme", "divine", "holy", "ancient",
                "viscount", "viscountess", "count", "countess", "baron", "baroness",
                "duke", "duchess", "marquis", "marquess", "earl", "king", "queen",
                "prince", "princess", "emperor", "empress", "dame", "captain", "general",
                "commander", "chief", "saint",
            ]
            for t in titles:
                if lower.startswith(t + " "):
                    stripped = lower.replace(t + " ", "", 1)
                    # Don't strip a title down to a BARE single-token surname ("Viscount Wyvern" ->
                    # "wyvern"): that bare key becomes a surname ATTRACTOR that wrongly swallows every
                    # same-surname relative (Joseph + Annette + Tyria all collapsing). Keep the
                    # two-token "viscount wyvern" so the relative veto can distinguish family members;
                    # global consolidation (Tier 3) links the titled reference to the right person.
                    if len(stripped.split()) >= 2:
                        lower = stripped
                    break

        # NOTE: we intentionally KEEP the full name for groups (families, clans, kingdoms) — the
        # full name IS the entity ("Wyvern Family", "Chebol Kingdom"). Suffix collapsing is only
        # used as a soft signal inside compute_string_similarity, never to rename the entity.

        return lower.strip()

    # ------------------------------------------------------------------
    # MULTI-FACTOR STRING SIMILARITY
    # ------------------------------------------------------------------

    def compute_string_similarity(self, name_a: str, name_b: str, entity_type: str = None) -> float:
        """
        Combines Jaro-Winkler with:
        1. A unique-token penalty to prevent prefix-sibling false merges
        2. A substring containment boost for first-name/full-name resolution

        Examples after fix:
          "dragon son" vs "dragon king"   → JW=0.93, unique_sim("son","king")=0.55
                                            → penalized = 0.93 * 0.55 = 0.51  ✓ no merge
          "elric" vs "elric portman"      → tokens_a ⊂ tokens_b → 0.97  ✓ merge
        """
        etype = entity_type.upper() if isinstance(entity_type, str) else None

        # For group entities, drop trailing family/clan/house so "portman" ≈ "portman family".
        if etype in _GROUP_TYPES:
            name_a = _strip_group_suffix(name_a)
            name_b = _strip_group_suffix(name_b)

        jw_score = JaroWinkler.similarity(name_a, name_b)

        tokens_a = set(name_a.lower().split())
        tokens_b = set(name_b.lower().split())

        # ---- CONTAINMENT BOOST ----
        # Applies to people ("elric" ⊂ "elric portman") and to groups ("wyvern" ⊂ "wyvern estate"
        # is intentionally NOT here — that's LOCATION; only same-class group/character names).
        if etype in {"CHARACTER", None} or etype in _GROUP_TYPES:
            if tokens_a and tokens_b and tokens_a != tokens_b:
                if tokens_a.issubset(tokens_b) or tokens_b.issubset(tokens_a):
                    shorter = tokens_a if len(tokens_a) < len(tokens_b) else tokens_b
                    if all(len(t) >= 3 for t in shorter):
                        logging.debug(
                            f"Containment boost: '{name_a}' ⊂ '{name_b}' → 0.97"
                        )
                        return 0.97

        # ---- UNIQUE-TOKEN PENALTY (Given Name / Chinese Name Check) ----
        if len(tokens_a) >= 2 and len(tokens_b) >= 2:
            shared = tokens_a & tokens_b
            unique_a = tokens_a - shared
            unique_b = tokens_b - shared

            if unique_a and unique_b:
                unique_sim = max(
                    JaroWinkler.similarity(ua, ub)
                    for ua in unique_a
                    for ub in unique_b
                )
                
                # Strict check: If the unique tokens are entirely distinct and short, 
                # they are highly likely different given names (e.g. 'Mi' vs 'Mu', 'Lord' vs 'Tyrion')
                if unique_sim < 0.85:
                    # Apply a massive penalty to ensure it drops below the 0.94 merge threshold
                    penalized = jw_score * unique_sim * 0.7 
                    logging.debug(
                        f"Unique-token penalty: '{name_a}' vs '{name_b}' | "
                        f"unique_sim={unique_sim:.2f} | {jw_score:.2f} -> {penalized:.2f}"
                    )
                    jw_score = penalized

        return jw_score

    def given_name_conflict(self, name_a: str, name_b: str, entity_type: str = None) -> bool:
        """Hard veto for character merges: two multi-token names that share a surname/family token
        but whose UNIQUE (given-name) tokens are clearly different are different people
        (e.g. 'joseph wyvern' vs 'tyria wyvern', 'annette wyvern' vs 'tyria wyvern').

        Used to block the VectorDB context path from merging same-family relatives, regardless of
        how similar their context embeddings are.
        """
        etype = entity_type.upper() if isinstance(entity_type, str) else None
        if etype not in (None, "CHARACTER"):
            return False
        tokens_a = name_a.lower().split()
        tokens_b = name_b.lower().split()
        if len(tokens_a) < 2 or len(tokens_b) < 2:
            return False
        # Honorific-led references ("Viscount Wyvern", "Lord Wyvern") are TITLED references, not
        # given names. If either name leads with an honorific, shares a surname, and the lead tokens
        # differ, they are DIFFERENT people: father vs daughter ("Viscount Wyvern" vs "Tyria
        # Wyvern"), or husband vs wife ("Viscount" vs "Viscountess" Wyvern). Hard conflict.
        if ((tokens_a[0] in self.HONORIFIC_LEAD_TITLES or tokens_b[0] in self.HONORIFIC_LEAD_TITLES)
                and (set(tokens_a) & set(tokens_b)) and tokens_a[0] != tokens_b[0]):
            return True
        # Identify the GIVEN name of each, accounting for name ORDER (Western given-first vs Korean
        # surname-first). If the GIVEN names match, this is likely the SAME person (a Western
        # marriage surname change "Tyria Wyvern"->"Tyria Portman", or the same Korean individual) —
        # do NOT veto; let context/events decide.
        gn_a = self._given_token(tokens_a)
        gn_b = self._given_token(tokens_b)
        if JaroWinkler.similarity(gn_a, gn_b) >= 0.85:
            return False
        # Different given names that SHARE a surname/family token are DIFFERENT people: relatives in
        # the West ("Joseph"/"Tyria" Wyvern), or merely a common surname in Korea ("Kim Dokja" vs
        # "Kim Namwoon"). Hard veto so they never merge.
        if set(tokens_a) & set(tokens_b):
            return True
        return False

    def _relative_conflict(self, raw_mention, normalized_target, candidate_id, entity_type) -> bool:
        """given_name_conflict, but robust to honorific stripping. normalize_name collapses
        'Viscount Wyvern' -> 'wyvern' (single token), which HIDES the father-vs-daughter conflict
        from given_name_conflict. So we also test the RAW mention (which keeps 'Viscount') against
        the candidate canonical id."""
        if self.given_name_conflict(normalized_target, candidate_id, entity_type):
            return True
        raw = str(raw_mention).lower().strip()
        if raw and raw != normalized_target and self.given_name_conflict(raw, candidate_id, entity_type):
            return True
        return False

    # ------------------------------------------------------------------
    # PUBLIC: MAIN RESOLUTION PIPELINE
    # ------------------------------------------------------------------

    def resolve_entity(
        self,
        raw_mention: str,
        context_sentence: str,
        entity_type: str = None,
        chapter: int = None
    ) -> str:
        """
        3-stage Entity Resolution Pipeline (KB-first):
          1. Normalize + strip titles
          2. O(1) Knowledge Bank exact/alias lookup
          3. KB fuzzy scan + VectorDB ANN fallback
          
        Returns: canonical_id (the KB key for this entity)
        
        IMPORTANT: This method does NOT write to the Graph DB.
        It only writes to KB + VectorDB. Graph writes are done downstream.
        """
        normalized_target = self.normalize_name(raw_mention, entity_type=entity_type)
        if not normalized_target:
            logging.warning(f"resolve_entity received empty/unparseable mention: {raw_mention!r}. Skipping.")
            return "unknown_entity"

        kb = self.state.load_knowledge_bank()

        # ------- Stage 2: KB O(1) Lookup -------

        # 2a. Exact key match. The NAME is the identity — the LLM's per-mention type tag is
        # unreliable (it personifies places/groups as CHARACTER, flip-flops CREATURE/CHARACTER, etc.).
        # So on an exact-name hit ALWAYS resolve to the existing entity instead of fragmenting it into
        # a flip-flopping duplicate, and keep the more STRUCTURAL type (LOCATION/ORG must not be
        # downgraded to CHARACTER).
        if normalized_target in kb:
            entry = kb[normalized_target]
            if isinstance(entry, dict):
                entry["type"] = self._preferred_type(entry.get("type"), entity_type)
                kb[normalized_target] = entry
            self._ensure_kb_entry_format(kb, normalized_target, raw_mention, entity_type, chapter)
            return normalized_target

        # 2b. Alias scan (case-insensitive + type-aware via equivalence classes)
        for entity_id, entry in kb.items():
            entry_type = entry.get("type") if isinstance(entry, dict) else None
            # Skip incompatible types (e.g., CHARACTER "Dragon" matching ITEM "Dragon Sword")
            if not _types_compatible(entry_type, entity_type):
                continue
            aliases = entry.get("aliases", []) if isinstance(entry, dict) else entry
            lower_aliases = [a.lower() for a in aliases]
            # Check normalized match against entity key and its aliases
            normalized_id = self.normalize_name(entity_id, entity_type=entry_type)
            if (normalized_target == normalized_id or
                raw_mention.lower() in lower_aliases or
                normalized_target in lower_aliases):
                # Found in aliases — update alias list if needed
                self._ensure_kb_entry_format(kb, entity_id, raw_mention, entity_type, chapter)
                return entity_id

        # ------- Stage 3: KB Fuzzy + VectorDB Fallback -------

        # 3a. Fuzzy match against ALL KB keys
        best_kb_match = None
        best_kb_score = 0.0
        for entity_id, entry in kb.items():
            entry_type = entry.get("type") if isinstance(entry, dict) else None
            # Skip incompatible types
            if not _types_compatible(entry_type, entity_type):
                continue
            score = self.compute_string_similarity(normalized_target, entity_id, entity_type=entity_type)
            if score > best_kb_score:
                best_kb_score = score
                best_kb_match = entity_id
            # Also check fuzzy against aliases
            aliases = entry.get("aliases", []) if isinstance(entry, dict) else entry
            for alias in aliases:
                alias_norm = self.normalize_name(alias, entity_type=entry_type)
                if alias_norm:
                    alias_score = self.compute_string_similarity(normalized_target, alias_norm, entity_type=entity_type)
                    if alias_score > best_kb_score:
                        best_kb_score = alias_score
                        best_kb_match = entity_id

        # Veto same-family relatives (e.g. 'joseph wyvern' must not merge into 'tyria wyvern').
        if (best_kb_match and best_kb_score >= self.MERGE_THRESHOLD
                and not self._relative_conflict(raw_mention, normalized_target, best_kb_match, entity_type)):
            logging.info(f"KB fuzzy resolved '{raw_mention}' -> '{best_kb_match}' (Score: {best_kb_score:.2f})")
            self._ensure_kb_entry_format(kb, best_kb_match, raw_mention, entity_type, chapter)
            self.vectors.add_or_update_entity_context(best_kb_match, context_sentence, entity_type=entity_type)
            return best_kb_match

        # 3b. VectorDB ANN search for context-based matching
        candidates_result = self.vectors.find_similar_entities(
            context_sentence, n_results=5, entity_type=entity_type
        )
        candidate_ids = (
            candidates_result["ids"][0]
            if candidates_result and candidates_result["ids"]
            else []
        )
        candidate_distances = (
            candidates_result["distances"][0]
            if candidates_result and candidates_result["distances"]
            else []
        )

        best_match_id = None
        best_score = 0.0

        for idx, candidate_id in enumerate(candidate_ids):
            # Only consider candidates that exist in KB and are type-compatible
            cand_entry = kb.get(candidate_id)
            if cand_entry is None:
                continue
            cand_type = cand_entry.get("type") if isinstance(cand_entry, dict) else None
            if not _types_compatible(cand_type, entity_type):
                continue
            # Never merge same-family relatives via context similarity.
            if self._relative_conflict(raw_mention, normalized_target, candidate_id, entity_type):
                continue
            string_score = self.compute_string_similarity(normalized_target, candidate_id, entity_type=entity_type)
            vector_score = max(0.0, 1.0 - candidate_distances[idx])
            combined_score = (string_score * 0.7) + (vector_score * 0.3)

            if combined_score > best_score:
                best_score = combined_score
                best_match_id = candidate_id

        # ------- Decision -------

        if best_match_id and best_score >= self.MERGE_THRESHOLD:
            logging.info(f"Resolved '{raw_mention}' -> '{best_match_id}' (Score: {best_score:.2f})")
            self._ensure_kb_entry_format(kb, best_match_id, raw_mention, entity_type, chapter)
            self.vectors.add_or_update_entity_context(best_match_id, context_sentence, entity_type=entity_type)
            return best_match_id

        elif best_match_id and best_score >= self.WEAK_MATCH_THRESHOLD:
            logging.warning(
                f"Weak match: '{raw_mention}' ~ '{best_match_id}' (Score: {best_score:.2f}). Creating separate + MAYBE_SAME_AS."
            )
            # Create new entity in KB
            self._create_new_kb_entry(kb, normalized_target, raw_mention, entity_type, chapter)
            self.vectors.add_or_update_entity_context(normalized_target, context_sentence, entity_type=entity_type)
            self.graph.defer_merge_entities(normalized_target, best_match_id)
            return normalized_target

        else:
            # New entity
            logging.info(f"New entity: '{raw_mention}' (type={entity_type})")
            self._create_new_kb_entry(kb, normalized_target, raw_mention, entity_type, chapter)
            self.vectors.add_or_update_entity_context(normalized_target, context_sentence, entity_type=entity_type)
            return normalized_target

    # ------------------------------------------------------------------
    # PUBLIC: ALIAS REGISTRATION (Pre-Processing Pass)
    # ------------------------------------------------------------------

    def register_alias(self, canonical_id: str, alias: str, chapter: int):
        """Force-registers an alias under an existing canonical entity in KB.
        
        Called during the Pre-Processing Pass to handle Identity_Reveal and Title_Change
        events BEFORE the main event loop processes participants.
        This prevents the creation of duplicate standalone entities.
        """
        kb = self.state.load_knowledge_bank()
        norm_alias = self.normalize_name(alias)

        # VETO bad alias folds (the father-as-daughter's-alias bug): an Identity_Reveal/Title_Change
        # sometimes tries to glue a RELATIVE or TITLED reference onto a person. We check the RAW
        # alias here, NOT norm_alias — normalize_name strips the honorific ("Viscount Wyvern" ->
        # "wyvern"), erasing the very token that marks it as a different person from "Tyria Wyvern".
        # given_name_conflict on the raw tokens catches different-given-name-same-surname (father/
        # sibling) and honorific references. When in doubt we DON'T merge — a wrong merge corrupts
        # the KB, whereas leaving it separate is recoverable (and cleaned by global consolidation).
        if (canonical_id != norm_alias
                and self.given_name_conflict(canonical_id, str(alias).lower().strip(), "CHARACTER")):
            logging.info(
                f"register_alias VETO: '{alias}' looks like a relative/titled reference, "
                f"not an alias of '{canonical_id}'. Skipping fold."
            )
            return None

        # VETO collapsing two ESTABLISHED, DISTINCT entities. If the alias already exists as its OWN
        # KB entity with real presence (seen across multiple chapters) and shares NO name token with
        # the canonical, an Identity_Reveal claiming they're the same is almost always an LLM error
        # linking two different characters (e.g. ch47 wrongly said Kim Dokja's alias is "Yoo
        # Joonghyuk"). Folding would DESTROY a main character — refuse, and flag MAYBE_SAME_AS for
        # review. (A real name-change like "Tyria Wyvern"->"Tyria Portman" shares the given token, so
        # it is NOT blocked; a thin war-name has few standalone chapters, so it still folds.)
        dup = kb.get(norm_alias)
        if (canonical_id != norm_alias and isinstance(dup, dict)
                and len(dup.get("context", [])) >= 2
                and not (set(canonical_id.split()) & set(norm_alias.split()))):
            logging.warning(
                f"register_alias REFUSED: '{alias}' is an established separate entity "
                f"({len(dup.get('context', []))} chapters); NOT folding into '{canonical_id}'. "
                f"Flagging MAYBE_SAME_AS instead."
            )
            try:
                self.graph.defer_merge_entities(canonical_id, norm_alias)
            except Exception:
                pass
            return None

        # Ensure canonical entry exists
        if canonical_id not in kb:
            kb[canonical_id] = {
                "type": "CHARACTER",
                "aliases": [],
                "context": [],
                "first_seen": chapter,
                "last_seen": chapter
            }
        
        entry = kb[canonical_id]
        # Migrate old format if needed
        if isinstance(entry, list):
            entry = {"type": "CHARACTER", "aliases": entry, "context": [], "first_seen": chapter, "last_seen": chapter}
        
        # Add alias if not already present
        if alias not in entry.get("aliases", []):
            entry.setdefault("aliases", []).append(alias)

        # Merge a pre-existing standalone entry for this alias into the canonical entry, carrying
        # over its aliases/context/appearance, then delete it (prevents duplicate nodes).
        if norm_alias in kb and norm_alias != canonical_id:
            dup = kb[norm_alias]
            if isinstance(dup, dict):
                for a in dup.get("aliases", []):
                    if a not in entry["aliases"]:
                        entry["aliases"].append(a)
                for c in dup.get("context", []):
                    entry.setdefault("context", []).append(c)
                for ap in dup.get("appearance", []):
                    entry.setdefault("appearance", []).append(ap)
            logging.info(f"register_alias: Merged duplicate KB entry '{norm_alias}' into '{canonical_id}'")
            del kb[norm_alias]

        entry.setdefault("appearance", [])
        if entry.get("type") == "CHARACTER":
            entry["canonical_name"] = self._best_canonical_name(canonical_id, entry["aliases"])
        entry["last_seen"] = max(entry.get("last_seen", chapter), chapter)
        kb[canonical_id] = entry
        self.state.save_knowledge_bank(kb)
        
        # Update VectorDB centroid
        self.vectors.add_or_update_entity_context(
            canonical_id, 
            f"{alias} is an alias of {canonical_id}",
            entity_type=entry.get("type")
        )
        logging.info(f"Registered alias: '{alias}' -> '{canonical_id}'")

    # ------------------------------------------------------------------
    # PUBLIC: CONTEXT ENRICHMENT
    # ------------------------------------------------------------------

    def enrich_context(self, canonical_id: str, context_sentence: str, chapter: int):
        """Appends a new context sentence to the KB entry and VectorDB centroid.
        
        Called after entity resolution for each entity in entities_in_chapter.
        Over 2000+ chapters, this builds a rich context profile for each entity.
        """
        if not context_sentence or not context_sentence.strip():
            return
            
        kb = self.state.load_knowledge_bank()
        entry = kb.get(canonical_id)
        if not entry:
            return
        
        # Migrate old format
        if isinstance(entry, list):
            entry = {"type": "CHARACTER", "aliases": entry, "context": [], "first_seen": chapter, "last_seen": chapter}
        
        # Append context if not duplicate
        entry.setdefault("context", [])
        if context_sentence not in entry["context"]:
            entry["context"].append(context_sentence)
        
        entry["last_seen"] = max(entry.get("last_seen", chapter), chapter)
        kb[canonical_id] = entry
        self.state.save_knowledge_bank(kb)
        
        # Also update VectorDB centroid
        self.vectors.add_or_update_entity_context(
            canonical_id, context_sentence, entity_type=entry.get("type")
        )

    # ------------------------------------------------------------------
    # PRIVATE HELPERS
    # ------------------------------------------------------------------

    def _best_canonical_name(self, entity_id: str, aliases: list) -> str:
        """Pick the fullest display name among the aliases that is consistent with the blocking
        key (i.e. shares tokens with it) — so 'elric' is displayed as 'Elric Portman', not the war
        name 'Sword Demon Kasha', and 'hoven portman' wins over 'Mr. Portman'."""
        key_tokens = set(entity_id.split())
        best, best_score = None, (-1, -1)
        for a in aliases:
            if not isinstance(a, str) or not a.strip():
                continue
            na = self.normalize_name(a, entity_type="CHARACTER")
            a_tokens = set(na.split())
            consistent = (not key_tokens) or (key_tokens & a_tokens) or key_tokens.issubset(a_tokens) or a_tokens.issubset(key_tokens)
            if not consistent:
                continue
            score = (len(a_tokens), len(a))
            if score > best_score:
                best_score = score
                best = a.strip()
        return best or (aliases[0] if aliases else entity_id)

    def build_entity_digest(self, max_entities: int = 18) -> list:
        """LEAN 'who/what we know so far' digest for the chapter prompt — names + aliases + type
        ONLY (no long descriptions). Its single job is to make the model REUSE canonical names and
        recognize aliases (e.g. 'Tyria Portman' = 'Tyria Wyvern'). Kept compact on purpose so it
        doesn't overload a 32B's extraction. Most-recently-seen entities first."""
        kb = self.state.load_knowledge_bank()
        items = [(cid, e) for cid, e in kb.items() if isinstance(e, dict) and not e.get("generic")]
        items.sort(key=lambda kv: kv[1].get("last_seen", 0), reverse=True)

        lines = []
        for cid, e in items[:max_entities]:
            name = e.get("canonical_name") or cid
            etype = e.get("type", "CHARACTER")
            aliases = [a for a in e.get("aliases", []) if a and a.lower() != name.lower()]
            alias_str = f" (aka {', '.join(aliases[:3])})" if aliases else ""
            lines.append(f"- {name} [{etype}]{alias_str}")
        return lines

    def get_canonical_name(self, canonical_id: str) -> str:
        """Best human-readable name for an entity (for graph display)."""
        kb = self.state.load_knowledge_bank()
        entry = kb.get(canonical_id)
        if isinstance(entry, dict):
            return entry.get("canonical_name") or self._best_canonical_name(canonical_id, entry.get("aliases", []))
        return canonical_id

    @staticmethod
    def is_empty_description(value: str) -> bool:
        """True for non-descriptions the LLM emits when forced to fill a field
        ('Not described', 'no specific physical description mentioned', 'unknown', 'none')."""
        if not value or not value.strip():
            return True
        low = value.lower().strip()
        if low in ("none", "n/a", "na", "unknown", "not described", "not mentioned", "not specified", "-"):
            return True
        # Phrases that signal an absence of description rather than a real one.
        for cue in ("no specific", "not described", "no physical description", "no description",
                    "not mentioned", "no appearance", "no details", "none mentioned", "no specific physical"):
            if cue in low:
                return True
        return False

    def _append_attribute(self, canonical_id: str, field: str, value: str, chapter: int):
        """Shared incremental-append for list attributes (appearance, traits)."""
        if self.is_empty_description(value):
            return
        kb = self.state.load_knowledge_bank()
        entry = kb.get(canonical_id)
        if not isinstance(entry, dict):
            return
        entry.setdefault(field, [])
        tagged = f"Ch{chapter}: {value.strip()}" if chapter else value.strip()
        # Dedupe on the raw text (ignore the chapter tag) to avoid repeats.
        if not any(value.strip() in a for a in entry[field]):
            entry[field].append(tagged)
        kb[canonical_id] = entry
        self.state.save_knowledge_bank(kb)

    def update_appearance(self, canonical_id: str, appearance: str, chapter: int):
        """Incrementally accumulates physical-appearance descriptions for an entity."""
        self._append_attribute(canonical_id, "appearance", appearance, chapter)

    def update_traits(self, canonical_id: str, traits: str, chapter: int):
        """Incrementally accumulates personality/role traits for an entity (separate from context)."""
        self._append_attribute(canonical_id, "traits", traits, chapter)

    def _ensure_kb_entry_format(self, kb: dict, entity_id: str, raw_mention: str, entity_type: str, chapter: int):
        """Ensures a KB entry has the new schema format and adds the raw_mention as an alias."""
        entry = kb.get(entity_id, {})

        # Migrate old format (list of aliases -> dict)
        if isinstance(entry, list):
            entry = {"type": entity_type or "CHARACTER", "aliases": entry, "context": [], "first_seen": chapter, "last_seen": chapter}

        # Ensure all fields exist
        entry.setdefault("type", entity_type or "CHARACTER")
        entry.setdefault("aliases", [])
        entry.setdefault("context", [])
        entry.setdefault("appearance", [])
        entry.setdefault("traits", [])
        entry.setdefault("first_seen", chapter or 0)
        entry.setdefault("last_seen", chapter or 0)

        # Add raw_mention as alias if not present
        if raw_mention and raw_mention not in entry["aliases"]:
            entry["aliases"].append(raw_mention)

        # Keep canonical_name pointed at the fullest consistent name (characters only; for other
        # types the first/base name is already the right display).
        if entry.get("type") == "CHARACTER":
            entry["canonical_name"] = self._best_canonical_name(entity_id, entry["aliases"])
        else:
            entry.setdefault("canonical_name", raw_mention or entity_id)

        # Update last_seen
        if chapter:
            entry["last_seen"] = max(entry.get("last_seen", 0), chapter)

        kb[entity_id] = entry
        self.state.save_knowledge_bank(kb)

    def is_generic_role(self, normalized_name: str) -> bool:
        """True if the name is a generic occupational/role noun (e.g. 'butler', 'guards',
        'Portman servants', 'Wiven citizens') with no proper given name. Checks the HEAD noun (last
        token) and the first token, with simple plural folding, so collective forms are caught."""
        if not normalized_name:
            return False
        toks = normalized_name.split()
        if not toks:
            return False

        def _is_gen(tok):
            return tok in GENERIC_ROLE_NOUNS or (tok.endswith("s") and tok[:-1] in GENERIC_ROLE_NOUNS)

        # Head noun (English head is the last token: "Portman servants" -> "servants") or the
        # leading token ("butler of the house").
        return _is_gen(toks[-1]) or _is_gen(toks[0])

    def _create_new_kb_entry(self, kb: dict, normalized_name: str, raw_mention: str, entity_type: str, chapter: int):
        """Creates a brand new KB entry for a previously unseen entity."""
        kb[normalized_name] = {
            "type": entity_type or "CHARACTER",
            "canonical_name": raw_mention or normalized_name,
            "aliases": [raw_mention] if raw_mention else [],
            "context": [],
            "appearance": [],
            "traits": [],
            "first_seen": chapter or 0,
            "last_seen": chapter or 0,
            "generic": self.is_generic_role(normalized_name)
        }
        self.state.save_knowledge_bank(kb)
