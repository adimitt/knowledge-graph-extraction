from pydantic import BaseModel, Field, create_model, model_validator
from typing import List, Optional, Literal, Union, Dict, Any, Annotated

# ==========================================
# BASE EVENT & ENTITY PROFILE
# ==========================================

# Canonical, closed set of entity types. The richer the type vocabulary, the less the model
# hallucinates a wrong type (the same way CEREMONY stopped festivals being mislabeled).
#   TITLE    - epithets / war names / honorary titles ("Sword Demon", "Seven Masters of the
#              Continent", "Viscount of Portman" when used as a held title).
#   CREATURE - monsters, beasts, demonic beasts, undead, named non-human individuals.
#   CONCEPT  - abstract things: prophecies, laws, ideologies, named wars/events as background lore.
#   MATERIAL - raw substances/resources: ores, herbs, pills, elixirs, reagents, currencies.
#   DEITY    - gods, goddesses, divine/worshipped beings.
ALLOWED_ENTITY_TYPES = {
    "CHARACTER", "LOCATION", "ITEM", "ORGANIZATION", "ABILITY", "FACTION",
    "FAMILY", "CLAN", "TECHNIQUE", "RACE", "ARTIFACT", "CEREMONY",
    "TITLE", "CREATURE", "CONCEPT", "MATERIAL", "DEITY",
}

# Lightweight keyword cues for a *smart* fallback when the LLM emits an unknown/missing type,
# instead of blindly defaulting everything to CHARACTER. Order matters (first hit wins); specific
# classes go before generic ones. TITLE/CONCEPT have no reliable cues — we trust the LLM there.
_TYPE_INFERENCE_CUES = [
    ("CEREMONY", ("festival", "wedding", "marriage", "coronation", "funeral",
                  "ceremony", "ritual", "banquet", "celebration", "rite")),
    ("DEITY", ("god", "goddess", "deity")),
    ("CREATURE", ("monster", "beast", "undead", "ghoul", "wyrm", "hydra", "golem",
                  "behemoth", "kraken", "abomination", "zombie", "ogre", "slime",
                  "griffin", "chimera", "leviathan")),
    ("LOCATION", ("city", "town", "village", "mountain", "forest", "castle", "hall",
                  "palace", "estate", "mansion", "temple", "kingdom", "continent",
                  "valley", "river", "cave", "dungeon", "realm", "land", "street",
                  "square", "market", "tavern", "inn", "battlefield", "grave", "tomb")),
    ("MATERIAL", ("ore", "herb", "mineral", "elixir", "pill", "potion", "poison",
                  "medicine", "crystal", "reagent", "ingredient", "gemstone")),
    ("ITEM", ("sword", "blade", "dagger", "spear", "bow", "ring", "scroll",
              "armor", "shield", "staff", "talisman", "amulet",
              "letter", "book", "cane", "gun", "weapon", "artifact")),
    ("ORGANIZATION", ("family", "clan", "house", "sect", "guild", "empire", "kingdom",
                      "faction", "order", "council", "army", "alliance", "tribe")),
    ("ABILITY", ("technique", "skill", "spell", "ability", "magic", "cultivation")),
]


def infer_entity_type(name: str = "", context: str = "") -> str:
    """Heuristically infer an entity type from its name/context. Last resort is CHARACTER.

    Matches cues as WHOLE WORDS (not substrings) so names like 'Bart' don't match 'art' and
    'Quinn' doesn't match 'inn'. The entity name is weighted first (its own words are the strongest
    signal); context words are a weaker fallback.
    """
    import re as _re
    name_tokens = set(_re.findall(r"[a-z]+", (name or "").lower()))
    ctx_tokens = set(_re.findall(r"[a-z]+", (context or "").lower()))
    # Prefer a cue hit in the NAME itself, then fall back to context.
    for token_set in (name_tokens, ctx_tokens):
        for etype, cues in _TYPE_INFERENCE_CUES:
            for cue in cues:
                if cue in token_set:
                    return etype
    return "CHARACTER"


class EntityProfile(BaseModel):
    name: str = Field(..., description="The stripped, generic base name (e.g., 'Hideout', 'Orphanage', 'Artifact')")
    type: Literal["CHARACTER", "LOCATION", "ITEM", "ORGANIZATION", "ABILITY", "FACTION", "FAMILY", "CLAN", "TECHNIQUE", "RACE", "ARTIFACT", "CEREMONY", "TITLE", "CREATURE", "CONCEPT", "MATERIAL", "DEITY"]
    context: str = Field(..., description="The distinguishing qualities, ownership, or modifiers (e.g., 'Alice's secret base', 'Mysterious and glowing')")
    appearance: Optional[str] = Field(None, description="Physical appearance/description if stated in the text (e.g., 'tall man with a scar', 'glowing crimson blade')")
    traits: Optional[str] = Field(None, description="Personality, role, or other defining characteristics if stated")

    @model_validator(mode='before')
    @classmethod
    def sanitize_entity_type(cls, data: Any):
        if isinstance(data, dict):
            e_type = data.get('type')
            if not isinstance(e_type, str) or e_type.upper() not in ALLOWED_ENTITY_TYPES:
                # Smart fallback: infer from name/context cues before defaulting to CHARACTER.
                data['type'] = infer_entity_type(data.get('name', ''), data.get('context', ''))
            else:
                data['type'] = e_type.upper()
        return data

class BaseEvent(BaseModel):
    """Base class for all events. Fields are intentionally permissive to tolerate LLM variation."""
    event_category: str = Field("Micro", description="'Macro' or 'Micro'")
    event_type: str = Field(..., description="The type of event")
    participants: List[str] = Field(default_factory=list, description="All participants involved for linking")
    parent_macro_event_id: Optional[str] = Field(None, description="The name of the ongoing macro event this micro event belongs to, if any")
    description: Optional[str] = Field(None, description="A concise, SELF-CONTAINED 1-2 sentence factual summary of what happened in THIS event: name the people/places involved and the concrete outcome, written to make sense on its own. Used to retrieve the event semantically from the vector store after it is found in the graph.")

# ==========================================
# MACRO EVENTS
# ==========================================

class CombatEvent(BaseEvent):
    event_type: Literal["Combat_Event"] = "Combat_Event"
    name: Optional[str] = Field(None, description="A descriptive name like 'Righteous vs Demonic War'")
    status: Optional[str] = Field(None, description="'Started' or 'Ended'")
    started_chapter: Optional[int] = Field(None, description="Chapter this macro event started in")
    location: Optional[str] = None
    explicit_cause: Optional[str] = Field(None, description="Explicit reason for combat")
    roles: Dict[str, Any] = Field(default_factory=dict)

class StructuredCompetition(BaseEvent):
    event_type: Literal["Structured_Competition"] = "Structured_Competition"
    name: Optional[str] = None
    status: Optional[str] = None
    started_chapter: Optional[int] = None
    location: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class Exploration(BaseEvent):
    event_type: Literal["Exploration"] = "Exploration"
    name: Optional[str] = None
    status: Optional[str] = None
    started_chapter: Optional[int] = None
    location: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class TradingEvent(BaseEvent):
    event_type: Literal["Trading_Event"] = "Trading_Event"
    name: Optional[str] = None
    status: Optional[str] = None
    started_chapter: Optional[int] = None
    location: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class FormalGathering(BaseEvent):
    event_type: Literal["Formal_Gathering"] = "Formal_Gathering"
    name: Optional[str] = None
    status: Optional[str] = None
    started_chapter: Optional[int] = None
    location: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class CraftingProcess(BaseEvent):
    event_type: Literal["Crafting_Process"] = "Crafting_Process"
    name: Optional[str] = None
    status: Optional[str] = None
    started_chapter: Optional[int] = None
    location: Optional[str] = None
    target_item: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

# ==========================================
# MICRO EVENTS
# ==========================================

class VitalityChange(BaseEvent):
    event_type: Literal["Vitality_Change"] = "Vitality_Change"
    roles: Dict[str, Any] = Field(default_factory=dict)
    deltas: List[Dict[str, Any]] = Field(default_factory=list)

class ItemTransfer(BaseEvent):
    event_type: Literal["Item_Transfer"] = "Item_Transfer"
    item: Optional[str] = None
    transfer_method: Optional[str] = Field(None, description="e.g. 'Gifted', 'Bought', 'Stolen', 'Looted'")
    roles: Dict[str, Any] = Field(default_factory=dict)

class Breakthrough(BaseEvent):
    event_type: Literal["Breakthrough"] = "Breakthrough"
    old_realm: Optional[str] = None
    new_realm: Optional[str] = None
    success: Optional[bool] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class AbilityEvolution(BaseEvent):
    event_type: Literal["Ability_Evolution"] = "Ability_Evolution"
    old_ability: Optional[str] = None
    new_ability: Optional[str] = None
    tier_change: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class AbilityAcquisition(BaseEvent):
    event_type: Literal["Ability_Acquisition"] = "Ability_Acquisition"
    ability: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class AttributeChange(BaseEvent):
    event_type: Literal["Attribute_Change"] = "Attribute_Change"
    attribute: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)
    deltas: List[Dict[str, Any]] = Field(default_factory=list)

class AttributeReveal(BaseEvent):
    event_type: Literal["Attribute_Reveal"] = "Attribute_Reveal"
    attribute: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class AffiliationChange(BaseEvent):
    event_type: Literal["Affiliation_Change"] = "Affiliation_Change"
    action: Optional[str] = Field(None, description="e.g. 'Joined', 'Left', 'Expelled', 'Betrayed'")
    roles: Dict[str, Any] = Field(default_factory=dict)
    deltas: List[Dict[str, Any]] = Field(default_factory=list)

class RelationshipChange(BaseEvent):
    event_type: Literal["Relationship_Change"] = "Relationship_Change"
    new_relationship: Optional[str] = Field(None, description="e.g. 'Allies', 'Enemies', 'Distrustful', 'Romantic Interest'")
    roles: Dict[str, Any] = Field(default_factory=dict)

class IdentityReveal(BaseEvent):
    """Use when a hidden identity is unmasked, OR when a character is known to have an alias/war name/title.
    Examples: 'Elric IS Sword Demon Kasha', 'The Dark Lord IS actually Dragon Son'."""
    event_type: Literal["Identity_Reveal"] = "Identity_Reveal"
    roles: Dict[str, Any] = Field(default_factory=dict)

class TitleChange(BaseEvent):
    """Use when a character gains a new name or title due to a story event."""
    event_type: Literal["Title_Change"] = "Title_Change"
    old_name: Optional[str] = Field(None, description="The character's previous name/title")
    new_name: Optional[str] = Field(None, description="The character's new name/title after the event")
    reason: Optional[str] = Field(None, description="Why the title changed")
    roles: Dict[str, Any] = Field(default_factory=dict)

class ResourceDiscovery(BaseEvent):
    event_type: Literal["Resource_Discovery"] = "Resource_Discovery"
    resource: Optional[str] = None
    location: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class LocationStateChange(BaseEvent):
    event_type: Literal["Location_State_Change"] = "Location_State_Change"
    location: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)
    deltas: List[Dict[str, Any]] = Field(default_factory=list)

class LocationHierarchyReveal(BaseEvent):
    event_type: Literal["Location_Hierarchy_Reveal"] = "Location_Hierarchy_Reveal"
    parent_location: Optional[str] = None
    child_location: Optional[str] = None

class SchemeActivation(BaseEvent):
    event_type: Literal["Scheme_Activation"] = "Scheme_Activation"
    name: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class ProphecyOrVow(BaseEvent):
    event_type: Literal["Prophecy_or_Vow"] = "Prophecy_or_Vow"
    content: Optional[str] = None
    roles: Dict[str, Any] = Field(default_factory=dict)

class LoreExposition(BaseEvent):
    event_type: Literal["Lore_Exposition"] = "Lore_Exposition"
    topic: Optional[str] = None
    content: Optional[str] = None

class AbstractAnomaly(BaseEvent):
    event_type: Literal["Abstract_Anomaly"] = "Abstract_Anomaly"
    summary: Optional[str] = None

class MarriageEvent(BaseEvent):
    """Use for marriages, engagements, divorces, annulments."""
    event_type: Literal["Marriage_Event"] = "Marriage_Event"
    action: Optional[str] = Field(None, description="e.g. 'Married', 'Divorced', 'Engaged', 'Annulled'")
    roles: Dict[str, Any] = Field(default_factory=dict)

class DeathEvent(BaseEvent):
    """Use when a character dies or is confirmed dead."""
    event_type: Literal["Death_Event"] = "Death_Event"
    cause: Optional[str] = Field(None, description="Cause of death if known")
    roles: Dict[str, Any] = Field(default_factory=dict)
    deltas: List[Dict[str, Any]] = Field(default_factory=list)

class TravelEvent(BaseEvent):
    """Use when characters travel between known locations. NOT for exploration of unknown areas."""
    event_type: Literal["Travel_Event"] = "Travel_Event"
    origin: Optional[str] = Field(None, description="Where they departed from")
    destination: Optional[str] = Field(None, description="Where they arrived or are heading")
    roles: Dict[str, Any] = Field(default_factory=dict)

class GenericEvent(BaseEvent):
    """Fallback for when the LLM outputs an unknown event type."""
    event_type: Literal["Generic_Event"] = "Generic_Event"
    details: Dict[str, Any] = Field(default_factory=dict)
    roles: Dict[str, Any] = Field(default_factory=dict)

# ==========================================
# KNOWN EVENT TYPES SET
# ==========================================

KNOWN_EVENT_TYPES = {
    "Combat_Event", "Structured_Competition", "Exploration", "Trading_Event",
    "Formal_Gathering", "Crafting_Process", "Vitality_Change", "Item_Transfer",
    "Breakthrough", "Ability_Evolution", "Ability_Acquisition", "Attribute_Change",
    "Attribute_Reveal", "Affiliation_Change", "Relationship_Change", "Identity_Reveal",
    "Title_Change", "Resource_Discovery", "Location_State_Change", "Location_Hierarchy_Reveal",
    "Scheme_Activation", "Prophecy_or_Vow", "Lore_Exposition", "Abstract_Anomaly",
    "Marriage_Event", "Death_Event", "Travel_Event", "Generic_Event"
}

# ==========================================
# EVENT COLLECTION UNION
# ==========================================

EventUnion = Annotated[Union[
    # Macro Events
    CombatEvent, StructuredCompetition, Exploration, TradingEvent, FormalGathering, CraftingProcess,
    # Micro Events
    VitalityChange, ItemTransfer, Breakthrough, AbilityEvolution, AbilityAcquisition,
    AttributeChange, AttributeReveal, AffiliationChange, RelationshipChange,
    IdentityReveal, TitleChange,
    ResourceDiscovery, LocationStateChange, LocationHierarchyReveal, SchemeActivation,
    ProphecyOrVow, LoreExposition, AbstractAnomaly,
    MarriageEvent, DeathEvent, TravelEvent, GenericEvent
], Field(discriminator='event_type')]

# All macro event type strings for category inference
MACRO_EVENT_TYPES = {
    "Combat_Event", "Structured_Competition", "Exploration",
    "Trading_Event", "Formal_Gathering", "Crafting_Process"
}

class ChapterEvents(BaseModel):
    entities_in_chapter: List[EntityProfile] = Field(default_factory=list, description="List of all entities mentioned in these events, with their defining context.")
    events: List[EventUnion] = Field(default_factory=list, description="A list of events that occurred in this chapter")

    @model_validator(mode='before')
    @classmethod
    def sanitize_events(cls, data: Any):
        """Catch hallucinated event types BEFORE the discriminator runs, so Pydantic never crashes."""
        if isinstance(data, dict) and 'events' in data:
            events = data['events']
            if isinstance(events, list):
                for v in events:
                    if isinstance(v, dict):
                        et = v.get("event_type", "")
                        if et not in KNOWN_EVENT_TYPES:
                            v["details"] = {"original_type": et}
                            v["event_type"] = "Generic_Event"
        return data

class ArcUpdate(BaseModel):
    arc_name: Optional[str] = Field(None, description="Leave empty if it shouldn't change")
    new_arc_developments: Optional[str] = Field(None, description="A concise, factual plot progression")
    new_major_events: List[str] = Field(default_factory=list)
    magic_or_tech_system_updates: Optional[str] = Field(None, description="Any new info on power systems")

class ChapterSummary(BaseModel):
    summary: Optional[str] = Field(None, description="Dense, FACTUAL summary of the concrete details that matter (who, what, decisions, outcomes, new facts) — NOT prose narration")
    key_events: List[str] = Field(default_factory=list, description="Specific factual event statements")
    story_progression: Optional[str] = Field(None, description="A SHORT (2-4 sentence) narration of how the story moves in this chapter — the narrative flow, kept separate from the factual summary")

class ChapterOutput(BaseModel):
    chapter_summary: ChapterSummary
    arc_update: ArcUpdate
    events_data: ChapterEvents

# ==========================================
# EVENT TYPE REGISTRY (for Dynamic Routing)
# ==========================================

EVENT_TYPE_REGISTRY = {
    "Combat_Event": CombatEvent,
    "Structured_Competition": StructuredCompetition,
    "Exploration": Exploration,
    "Trading_Event": TradingEvent,
    "Formal_Gathering": FormalGathering,
    "Crafting_Process": CraftingProcess,
    "Vitality_Change": VitalityChange,
    "Item_Transfer": ItemTransfer,
    "Breakthrough": Breakthrough,
    "Ability_Evolution": AbilityEvolution,
    "Ability_Acquisition": AbilityAcquisition,
    "Attribute_Change": AttributeChange,
    "Attribute_Reveal": AttributeReveal,
    "Affiliation_Change": AffiliationChange,
    "Relationship_Change": RelationshipChange,
    "Identity_Reveal": IdentityReveal,
    "Title_Change": TitleChange,
    "Resource_Discovery": ResourceDiscovery,
    "Location_State_Change": LocationStateChange,
    "Location_Hierarchy_Reveal": LocationHierarchyReveal,
    "Scheme_Activation": SchemeActivation,
    "Prophecy_or_Vow": ProphecyOrVow,
    "Lore_Exposition": LoreExposition,
    "Abstract_Anomaly": AbstractAnomaly,
    "Marriage_Event": MarriageEvent,
    "Death_Event": DeathEvent,
    "Travel_Event": TravelEvent,
}

# Exposition / escape-hatch "events" that are not state-changing plot events. They are never
# offered to the model (excluded from triage + the dynamic safety net), and any that slip through
# (e.g. coerced Generic_Event) are dropped by the deterministic filter in chapter_processor before
# anything is graphed or logged. Lore_Exposition's genuine power-system payload is still captured —
# routed to arc_update.magic_or_tech_system_updates / maybe_append_power_system instead.
NOISE_EVENT_TYPES = {"Lore_Exposition", "Abstract_Anomaly", "Generic_Event"}

# Triage only offers concrete, loggable event types (noise types are excluded so the model is
# never nudged toward them).
ALL_EVENT_TYPE_NAMES = [t for t in EVENT_TYPE_REGISTRY.keys() if t not in NOISE_EVENT_TYPES]


def build_dynamic_chapter_output(event_types: List[str]):
    """Dynamically builds a ChapterOutput Pydantic model containing ONLY the specified event schemas.

    This is the core of the Dynamic Routing pattern. Instead of forcing the LLM to process
    all 27 event schemas (~15,000 tokens of schema definitions), we build a model with only
    the schemas identified by the Triage Router, dropping token usage significantly.
    """
    # Copy so we never mutate the caller's list (e.g. the triage result).
    event_types = list(event_types or [])

    # Core safety net: These micro-events are cheap token-wise but frequently
    # recognized by the LLM even if Triage misses them. Always include to prevent crashes.
    core_safety_net = [
        "Relationship_Change", "Affiliation_Change", "Vitality_Change",
        "Death_Event", "Travel_Event", "Item_Transfer",
        "Identity_Reveal", "Title_Change"
    ]
    for ce in core_safety_net:
        if ce not in event_types:
            event_types.append(ce)

    selected_classes = [EVENT_TYPE_REGISTRY[t] for t in event_types if t in EVENT_TYPE_REGISTRY]

    # Always include GenericEvent as a fallback for hallucinated types
    if GenericEvent not in selected_classes:
        selected_classes.append(GenericEvent)

    DynamicEventUnion = Annotated[Union[tuple(selected_classes)], Field(discriminator='event_type')]

    # NOTE: this dynamic model is built to produce a TRIMMED JSON schema for the prompt (token
    # economy). The LLM response is validated against the full ChapterOutput (which carries the
    # unknown-event-type -> Generic_Event coercion), so no validator is needed here.
    DynamicChapterEvents = create_model(
        'DynamicChapterEvents',
        entities_in_chapter=(List[EntityProfile], Field(default_factory=list, description="List of all entities mentioned in these events, with their defining context.")),
        events=(List[DynamicEventUnion], Field(default_factory=list, description="A list of events that occurred in this chapter"))
    )

    DynamicChapterOutput = create_model(
        'DynamicChapterOutput',
        chapter_summary=(ChapterSummary, ...),
        arc_update=(ArcUpdate, ...),
        events_data=(DynamicChapterEvents, ...)
    )

    return DynamicChapterOutput

class ChapterTriageResult(BaseModel):
    present_event_types: List[str] = Field(..., description="List of event types present in this chapter based on the text. Choose ONLY from the allowed event types.")
