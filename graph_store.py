import logging
from neo4j import GraphDatabase
from typing import Dict, List, Any


class NullGraphStore:
    """A no-op GraphStore used during INGESTION when the inline graph is disabled. The pipeline
    builds the KB + vectors (needed for cross-chapter continuity) but skips all Neo4j writes — the
    authoritative graph is built ONCE later by build_graph.py from the extraction log. Every method
    is a no-op returning None, so process_events / entity_resolution run unchanged while no Neo4j
    write quota is spent on a graph that would be rebuilt anyway. (find_last_shared_event -> None is
    handled by the caller, so SAME_THREAD edges are simply deferred to the replay.)"""

    def close(self):
        pass

    def __getattr__(self, _name):
        def _noop(*args, **kwargs):
            return None
        return _noop


class GraphStore:
    def __init__(self, uri: str, user: str, password: str):
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password), max_connection_lifetime=180)
            # Test connection
            self.driver.verify_connectivity()
            logging.info("Connected to Neo4j Aura DB successfully.")
        except Exception as e:
            logging.error(f"Failed to connect to Neo4j: {e}")
            self.driver = None

    def close(self):
        if self.driver:
            self.driver.close()

    def merge_entity(self, normalized_name: str, display_name: str, aliases: List[str] = None, entity_type: str = None, chapter: int = None, context: str = None):
        """Creates or updates an Entity Node, updating its Alias Table, type, and descriptions."""
        aliases = aliases or []
        query = """
        MERGE (e:Entity {normalized_name: $normalized_name})
        ON CREATE SET e.name = $display_name,
                      e.aliases = $aliases,
                      e.entity_type = $entity_type,
                      e.created_in_chapter = $chapter,
                      e.descriptions = CASE WHEN $context IS NOT NULL THEN [$context] ELSE [] END
        ON MATCH SET e.name = COALESCE($display_name, e.name),
                     e.aliases = coll.distinct(e.aliases + $aliases),
                     e.descriptions = CASE WHEN $context IS NOT NULL AND NOT $context IN COALESCE(e.descriptions, []) THEN COALESCE(e.descriptions, []) + [$context] ELSE e.descriptions END
        RETURN e
        """
        with self.driver.session() as session:
            session.run(query, normalized_name=normalized_name, display_name=display_name, aliases=aliases, entity_type=entity_type, chapter=chapter, context=context)

    def set_appearance(self, normalized_name: str, appearance: str):
        """Stores/extends the physical appearance description array on an entity node."""
        self._append_node_list(normalized_name, "appearance", appearance)

    def set_traits(self, normalized_name: str, traits: str):
        """Stores/extends the personality/role traits array on an entity node."""
        self._append_node_list(normalized_name, "traits", traits)

    def _append_node_list(self, normalized_name: str, prop: str, value: str):
        if not value or not value.strip():
            return
        # prop is from a fixed internal whitelist (never user/LLM input)
        if prop not in ("appearance", "traits"):
            return
        query = f"""
        MATCH (e:Entity {{normalized_name: $normalized_name}})
        SET e.{prop} = CASE
            WHEN $value IN COALESCE(e.{prop}, []) THEN e.{prop}
            ELSE COALESCE(e.{prop}, []) + [$value] END
        """
        with self.driver.session() as session:
            session.run(query, normalized_name=normalized_name, value=value.strip())

    def link_roles(self, event_id: str, role_map: Dict[str, List[str]]):
        """REIFICATION: connect every role-player to the EVENT node with its role, so the event
        is the hub and 'who did what' is recoverable from the event's incoming role edges
        (e.g. (victor)-[:HAS_ROLE {role:'victor'}]->(event)). This is the primary, event-centric
        representation; entity<->entity convenience edges are secondary.
        """
        # role_name -> list of entity normalized_names
        pairs = []
        for role_name, ents in (role_map or {}).items():
            if not role_name:
                continue
            if isinstance(ents, str):
                ents = [ents]
            for e in ents or []:
                if e:
                    pairs.append({"role": str(role_name), "entity": e})
        if not pairs:
            return
        query = """
        MATCH (ev:Event {id: $event_id})
        UNWIND $pairs AS p
        MERGE (e:Entity {normalized_name: p.entity})
        MERGE (e)-[r:HAS_ROLE {role: p.role}]->(ev)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, pairs=pairs)

    def link_entity_to_event(self, entity_name: str, event_id: str, role: str):
        """Links an Entity to an Event with a specific role label."""
        if not entity_name:
            return
        # Whitelist allowed roles to prevent Cypher injection
        allowed_roles = {"LOCATION", "TARGET_ITEM", "WEAPON", "RESOURCE", "DESTINATION", "ORIGIN"}
        if role not in allowed_roles:
            logging.warning(f"Blocked disallowed entity-event role: '{role}'")
            return
        query = f"""
        MATCH (ev:Event {{id: $event_id}})
        MERGE (e:Entity {{normalized_name: $entity_name}})
        MERGE (e)-[:{role}_IN]->(ev)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, entity_name=entity_name)

    @staticmethod
    def _safe_prop(name: str):
        """Sanitize a delta property NAME into a safe Cypher identifier. Property names can't be
        parameterized in Cypher, so instead of a fixed whitelist (which can't anticipate every
        novel's stat system — Physique, Magic Power, Qi, Mana, ...), we whitelist by CHARACTER CLASS:
        lowercase and map anything outside [a-z0-9_] to '_'. This blocks injection while accepting any
        legitimate attribute name."""
        import re as _re
        s = _re.sub(r"[^a-z0-9_]", "_", str(name or "").strip().lower()).strip("_")
        return s if (s and s[0].isalpha()) else None

    def apply_delta(self, normalized_name: str, property_name: str, new_value: Any, is_history: bool = False, chapter: int = None):
        """Applies a structured delta overwrite or appends to a history array (e.g. vitality_history)."""
        prop = self._safe_prop(property_name)
        if not prop:
            logging.warning(f"Skipping unusable delta property: '{property_name}'.")
            return
        if is_history:
            query = """
            MATCH (e:Entity {normalized_name: $normalized_name})
            SET e.`""" + prop + """` = COALESCE(e.`""" + prop + """`, []) + [$history_entry]
            """
            import json as _json
            history_entry = _json.dumps({"value": new_value, "chapter": chapter})
        else:
            query = f"""
            MATCH (e:Entity {{normalized_name: $normalized_name}})
            SET e.{prop} = $new_value
            """
        with self.driver.session() as session:
            if is_history:
                session.run(query, normalized_name=normalized_name, history_entry=history_entry)
            else:
                session.run(query, normalized_name=normalized_name, new_value=new_value, chapter=chapter)

    def add_name_history(self, normalized_name: str, old_name: str, new_name: str, chapter: int):
        """
        Appends a name change record to the entity's name_history array.
        This lets us answer "what was this character called in chapter 10?"
        Records are stored as JSON strings since Neo4j cannot store Maps as properties.
        Also updates the entity's current display name to new_name.
        """
        import json as _json
        history_entry = _json.dumps({"old_name": old_name, "new_name": new_name, "chapter": chapter})
        query = """
        MATCH (e:Entity {normalized_name: $normalized_name})
        SET e.name = $new_name,
            e.name_history = COALESCE(e.name_history, []) + [$history_entry]
        """
        with self.driver.session() as session:
            session.run(query, normalized_name=normalized_name, new_name=new_name, history_entry=history_entry)
        logging.info(f"Name history recorded: '{old_name}' -> '{new_name}' on entity '{normalized_name}' (ch{chapter})")

    def create_event(self, event_id: str, event_type: str, category: str, chapter: int, properties: Dict):
        """Creates the main Event Node (idempotent via MERGE) and links to Chapter."""
        query = """
        MERGE (ev:Event {id: $event_id})
        ON CREATE SET ev.type = $event_type, ev.category = $category, ev.chapter = $chapter
        SET ev += $properties
        
        MERGE (c_start:Chapter {number: $chapter})
        MERGE (ev)-[:STARTED_IN]->(c_start)
        
        // Default ENDED_IN to same chapter. Can be updated later for macro events.
        MERGE (c_end:Chapter {number: $chapter})
        MERGE (ev)-[:ENDED_IN]->(c_end)
        
        RETURN ev
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, event_type=event_type, category=category, chapter=chapter, properties=properties)

    def update_event_end(self, event_id: str, end_chapter: int):
        """Updates the ENDED_IN relationship to point to a new chapter and marks status as Ended."""
        query = """
        MATCH (ev:Event {id: $event_id})
        SET ev.status = 'Ended'
        WITH ev
        OPTIONAL MATCH (ev)-[old_rel:ENDED_IN]->()
        DELETE old_rel
        WITH ev
        MERGE (c_end:Chapter {number: $end_chapter})
        MERGE (ev)-[:ENDED_IN]->(c_end)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, end_chapter=end_chapter)

    def create_arc_node(self, arc_id: str, arc_number: int):
        """Creates or merges an Arc node."""
        query = """
        MERGE (a:Arc {id: $arc_id})
        ON CREATE SET a.arc_number = $arc_number
        """
        with self.driver.session() as session:
            session.run(query, arc_id=arc_id, arc_number=arc_number)

    def link_event_to_arc(self, event_id: str, arc_id: str):
        """Links an Event node to an Arc node."""
        query = """
        MATCH (ev:Event {id: $event_id})
        MATCH (a:Arc {id: $arc_id})
        MERGE (ev)-[:HAPPENED_IN_ARC]->(a)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, arc_id=arc_id)

    def link_participants(self, event_id: str, participant_names: List[str]):
        """Creates generic [:PARTICIPATED_IN] edges."""
        if not participant_names:
            return
        query = """
        MATCH (ev:Event {id: $event_id})
        UNWIND $participants AS p_name
        MERGE (e:Entity {normalized_name: p_name})
        MERGE (e)-[:PARTICIPATED_IN]->(ev)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, participants=participant_names)

    # ==================================================
    # SPECIFIC EVENT RELATIONSHIPS
    # ==================================================

    def link_item_transfer(self, event_id: str, giver: str, receiver: str, item: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (item_node:Entity {normalized_name: $item})
        MERGE (item_node)-[:INVOLVED_IN]->(ev)
        """
        if giver:
            query += """
            MERGE (g:Entity {normalized_name: $giver})
            MERGE (g)-[:GAVE {event_id: $event_id}]->(item_node)
            MERGE (g)-[:PARTICIPATED_IN]->(ev)
            """
        if receiver:
            query += """
            MERGE (r:Entity {normalized_name: $receiver})
            MERGE (r)-[:RECEIVED {event_id: $event_id}]->(item_node)
            MERGE (r)-[:PARTICIPATED_IN]->(ev)
            """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, giver=giver, receiver=receiver, item=item)

    def link_affiliation_change(self, event_id: str, member: str, faction: str, action: str):
        rel = "JOINED" if action.upper() == "JOINED" else "LEFT"
        query = f"""
        MATCH (ev:Event {{id: $event_id}})
        MERGE (m:Entity {{normalized_name: $member}})
        MERGE (f:Entity {{normalized_name: $faction}})
        MERGE (m)-[:{rel} {{event_id: $event_id}}]->(f)
        MERGE (m)-[:PARTICIPATED_IN]->(ev)
        MERGE (f)-[:INVOLVED_IN]->(ev)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, member=member, faction=faction)

    def link_status_condition(self, event_id: str, character: str, inflictor: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (c:Entity {normalized_name: $character})
        MERGE (c)-[:EXPERIENCED_STATUS_CHANGE]->(ev)
        """
        if inflictor:
            query += """
            MERGE (inf:Entity {normalized_name: $inflictor})
            MERGE (inf)-[:INFLICTED_STATUS_ON {event_id: $event_id}]->(c)
            MERGE (inf)-[:PARTICIPATED_IN]->(ev)
            """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, character=character, inflictor=inflictor)

    def link_combat(self, event_id: str, victor: str, defeated: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        """
        if victor and defeated:
            query += """
            MERGE (v1:Entity {normalized_name: $victor})
            MERGE (d1:Entity {normalized_name: $defeated})
            MERGE (v1)-[:DEFEATED {event_id: $event_id}]->(d1)
            """
        if victor:
            query += """
            MERGE (v2:Entity {normalized_name: $victor})
            MERGE (v2)-[:VICTOR_OF]->(ev)
            """
        if defeated:
            query += """
            MERGE (d2:Entity {normalized_name: $defeated})
            MERGE (d2)-[:DEFEATED_IN]->(ev)
            """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, victor=victor, defeated=defeated)

    def link_relationship_change(self, event_id: str, source: str, target: str, relationship: str = None, action: str = None):
        """Records a relationship change, storing WHAT the relationship is (e.g. 'Father-Son',
        'Allies', 'Enemies') and the action on the edge so it can actually be queried."""
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (s:Entity {normalized_name: $source})
        MERGE (t:Entity {normalized_name: $target})
        MERGE (s)-[r:CHANGED_RELATIONSHIP_WITH {event_id: $event_id}]->(t)
        SET r.relationship = $relationship, r.action = $action, r.chapter = ev.chapter
        MERGE (s)-[:PARTICIPATED_IN]->(ev)
        MERGE (t)-[:PARTICIPATED_IN]->(ev)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, source=source, target=target,
                        relationship=relationship, action=action)

    def link_micro_to_macro(self, micro_event_id: str, macro_event_id: str):
        """Links a micro event to the ongoing macro event it happened within (:PART_OF)."""
        if not micro_event_id or not macro_event_id or micro_event_id == macro_event_id:
            return
        query = """
        MATCH (micro:Event {id: $micro_id})
        MERGE (macro:Event {id: $macro_id})
        MERGE (micro)-[:PART_OF]->(macro)
        """
        with self.driver.session() as session:
            session.run(query, micro_id=micro_event_id, macro_id=macro_event_id)

    def link_event_cause(self, event_id: str, cause_text: str = None, cause_event_id: str = None):
        """Attaches causality to an event. If the cause is a known prior event, links
        (ev)-[:CAUSED_BY]->(cause_event); otherwise creates a (:Cause {text}) node so the reason
        is still queryable and backtrackable."""
        if cause_event_id:
            query = """
            MATCH (ev:Event {id: $event_id})
            MERGE (cause:Event {id: $cause_event_id})
            MERGE (ev)-[:CAUSED_BY]->(cause)
            """
            with self.driver.session() as session:
                session.run(query, event_id=event_id, cause_event_id=cause_event_id)
        elif cause_text and cause_text.strip():
            query = """
            MATCH (ev:Event {id: $event_id})
            MERGE (cause:Cause {text: $cause_text})
            MERGE (ev)-[:CAUSED_BY]->(cause)
            """
            with self.driver.session() as session:
                session.run(query, event_id=event_id, cause_text=cause_text.strip())

    def link_membership(self, member: str, group: str, role: str = None):
        """Attaches a (usually generic) entity to the group/household/family it belongs to,
        e.g. the Portman butler -> MEMBER_OF Portman family."""
        if not member or not group or member == group:
            return
        query = """
        MERGE (m:Entity {normalized_name: $member})
        MERGE (g:Entity {normalized_name: $group})
        MERGE (m)-[r:MEMBER_OF]->(g)
        SET r.role = COALESCE($role, r.role)
        """
        with self.driver.session() as session:
            session.run(query, member=member, group=group, role=role)

    def link_identity_reveal(self, event_id: str, revealed: str, alias: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (r:Entity {normalized_name: $revealed})
        MERGE (a:Entity {normalized_name: $alias})
        MERGE (r)-[:IS_ACTUALLY {event_id: $event_id}]->(a)
        MERGE (r)-[:IDENTITY_REVEALED_IN]->(ev)
        MERGE (a)-[:ALIAS_EXPOSED_IN]->(ev)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, revealed=revealed, alias=alias)

    def link_title_change(self, event_id: str, character: str, new_title: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (c:Entity {normalized_name: $character})
        MERGE (t:Entity {normalized_name: $new_title, type: 'TITLE'})
        MERGE (c)-[:GAINED_TITLE {event_id: $event_id}]->(t)
        MERGE (c)-[:PARTICIPATED_IN]->(ev)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, character=character, new_title=new_title)

    def link_resource_discovery(self, event_id: str, discoverer: str, resource: str, location: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (d:Entity {normalized_name: $discoverer})
        MERGE (r:Entity {normalized_name: $resource})
        MERGE (d)-[:DISCOVERED {event_id: $event_id}]->(r)
        MERGE (d)-[:DISCOVERED_IN]->(ev)
        MERGE (r)-[:WAS_DISCOVERED_IN]->(ev)
        """
        if location:
            query += """
            MERGE (loc:Entity {normalized_name: $location})
            MERGE (r)-[:LOCATED_AT {event_id: $event_id}]->(loc)
            MERGE (loc)-[:SITE_OF_DISCOVERY]->(ev)
            """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, discoverer=discoverer, resource=resource, location=location)

    def link_location_state_change(self, event_id: str, location: str, caused_by: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (l:Entity {normalized_name: $location})
        MERGE (l)-[:STATE_CHANGED_IN]->(ev)
        """
        if caused_by:
            query += """
            MERGE (c:Entity {normalized_name: $caused_by})
            MERGE (c)-[:CAUSED_CHANGE_IN {event_id: $event_id}]->(l)
            MERGE (c)-[:PARTICIPATED_IN]->(ev)
            """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, location=location, caused_by=caused_by)

    def link_location_hierarchy(self, event_id: str, parent: str, child: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (p:Entity {normalized_name: $parent})
        MERGE (c:Entity {normalized_name: $child})
        MERGE (c)-[:LOCATED_IN {event_id: $event_id}]->(p)
        MERGE (p)-[:HIERARCHY_REVEALED_IN]->(ev)
        MERGE (c)-[:HIERARCHY_REVEALED_IN]->(ev)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, parent=parent, child=child)

    def link_scheme_activation(self, event_id: str, mastermind: str, target: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (m:Entity {normalized_name: $mastermind})
        MERGE (m)-[:MASTERMINDED]->(ev)
        """
        if target:
            query += """
            MERGE (t:Entity {normalized_name: $target})
            MERGE (m)-[:SCHEMED_AGAINST {event_id: $event_id}]->(t)
            MERGE (t)-[:TARGETED_IN]->(ev)
            """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, mastermind=mastermind, target=target)

    def link_prophecy(self, event_id: str, swearer: str, target: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (s:Entity {normalized_name: $swearer})
        MERGE (s)-[:MADE_PROPHECY_IN]->(ev)
        """
        if target:
            query += """
            MERGE (t:Entity {normalized_name: $target})
            MERGE (s)-[:PROPHESIED_ABOUT {event_id: $event_id}]->(t)
            MERGE (t)-[:SUBJECT_OF_PROPHECY_IN]->(ev)
            """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, swearer=swearer, target=target)

    def link_generic_interaction(self, event_id: str, initiator: str, responder: str):
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (i:Entity {normalized_name: $initiator})
        MERGE (i)-[:INITIATED_INTERACTION]->(ev)
        """
        if responder:
            query += """
            MERGE (r:Entity {normalized_name: $responder})
            MERGE (i)-[:INTERACTED_WITH {event_id: $event_id}]->(r)
            MERGE (r)-[:RESPONDED_TO_INTERACTION]->(ev)
            """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, initiator=initiator, responder=responder)

    def link_marriage(self, event_id: str, party_a: str, party_b: str, action: str):
        """Creates marriage/engagement/divorce relationship between two entities."""
        if not party_a or not party_b: return
        rel = action.upper()  # MARRIED, DIVORCED, ENGAGED, ANNULLED
        query = f"""
        MATCH (ev:Event {{id: $event_id}})
        MERGE (a:Entity {{normalized_name: $party_a}})
        MERGE (b:Entity {{normalized_name: $party_b}})
        MERGE (a)-[:{rel} {{event_id: $event_id}}]->(b)
        MERGE (a)-[:PARTICIPATED_IN]->(ev)
        MERGE (b)-[:PARTICIPATED_IN]->(ev)
        """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, party_a=party_a, party_b=party_b)

    def link_death(self, event_id: str, deceased: str, killer: str):
        """Marks a character as deceased and links to killer if known."""
        if not deceased: return
        query = """
        MATCH (ev:Event {id: $event_id})
        MERGE (d:Entity {normalized_name: $deceased})
        SET d.vitality = 'deceased'
        MERGE (d)-[:DIED_IN]->(ev)
        """
        if killer:
            query += """
            MERGE (k:Entity {normalized_name: $killer})
            MERGE (k)-[:KILLED {event_id: $event_id}]->(d)
            MERGE (k)-[:PARTICIPATED_IN]->(ev)
            """
        with self.driver.session() as session:
            session.run(query, event_id=event_id, deceased=deceased, killer=killer)

    def create_same_thread_edge(self, current_event_id: str, past_event_id: str):
        """Links consecutive events involving the same participants."""
        query = """
        MATCH (ev1:Event {id: $current_event_id})
        MATCH (ev2:Event {id: $past_event_id})
        MERGE (ev1)-[:SAME_THREAD]->(ev2)
        """
        with self.driver.session() as session:
            session.run(query, current_event_id=current_event_id, past_event_id=past_event_id)

    def find_last_shared_event(self, entities: List[str], current_chapter: int):
        """Finds the last event where these entities participated together."""
        if not entities:
            return None
        # Dedupe so the participant_count == size comparison is correct (resolved_participants can
        # contain the same canonical id twice). Need at least 2 distinct entities for a "shared".
        entities = list(dict.fromkeys(entities))
        if len(entities) < 2:
            return None
        query = """
        MATCH (e:Entity)-[:PARTICIPATED_IN]->(ev:Event)
        WHERE e.normalized_name IN $entities AND ev.chapter < $chapter
        WITH ev, COUNT(DISTINCT e) AS participant_count
        WHERE participant_count = size($entities)
        RETURN ev.id AS event_id
        ORDER BY ev.chapter DESC LIMIT 1
        """
        with self.driver.session() as session:
            result = session.run(query, entities=entities, chapter=current_chapter)
            record = result.single()
            return record["event_id"] if record else None

    def defer_merge_entities(self, entity1: str, entity2: str):
        """Creates a MAYBE_SAME_AS edge for human review."""
        query = """
        MATCH (a:Entity {normalized_name: $e1})
        MATCH (b:Entity {normalized_name: $e2})
        MERGE (a)-[:MAYBE_SAME_AS]->(b)
        """
        with self.driver.session() as session:
            session.run(query, e1=entity1, e2=entity2)

    # ---------------------------------------------------------------- READ (Mini Wiki / retrieval)

    def get_entity_profile(self, normalized_name: str) -> Dict[str, Any]:
        """Read an entity's graph profile for display: its event timeline (type/chapter/arc/
        description), titles gained, and relationship events (the other party + what changed).
        Degrades to empty lists if the graph is unavailable."""
        out = {"events": [], "titles": [], "relationships": []}
        if not self.driver:
            return out
        with self.driver.session() as session:
            evs = session.run(
                """
                MATCH (e:Entity {normalized_name: $n})-[:PARTICIPATED_IN|HAS_ROLE]->(ev:Event)
                RETURN DISTINCT ev.type AS type, ev.chapter AS chapter, ev.arc AS arc,
                                ev.description AS description
                ORDER BY ev.chapter
                """, n=normalized_name)
            out["events"] = [dict(r) for r in evs]

            ts = session.run(
                """
                MATCH (e:Entity {normalized_name: $n})-[:GAINED_TITLE]->(t:Entity)
                RETURN DISTINCT t.normalized_name AS title
                """, n=normalized_name)
            out["titles"] = [r["title"] for r in ts]

            rels = session.run(
                """
                MATCH (e:Entity {normalized_name: $n})-[:PARTICIPATED_IN]->
                      (ev:Event {type: 'Relationship_Change'})<-[:PARTICIPATED_IN]-(o:Entity)
                WHERE o.normalized_name <> $n
                RETURN DISTINCT o.normalized_name AS other, ev.chapter AS chapter,
                                ev.description AS description
                ORDER BY ev.chapter
                """, n=normalized_name)
            out["relationships"] = [dict(r) for r in rels]
        return out

    def get_event_history(self, normalized_name: str, chapter_max: int = None,
                          event_type: str = None) -> List[Dict[str, Any]]:
        """An entity's events, ordered by chapter; optional spoiler boundary (chapter_max) and a
        single event_type filter."""
        if not self.driver:
            return []
        query = """
        MATCH (e:Entity {normalized_name: $n})-[:PARTICIPATED_IN|HAS_ROLE]->(ev:Event)
        WHERE ($cmax IS NULL OR ev.chapter <= $cmax)
          AND ($etype IS NULL OR ev.type = $etype)
        RETURN DISTINCT ev.type AS type, ev.chapter AS chapter, ev.arc AS arc,
                        ev.description AS description
        ORDER BY ev.chapter
        """
        with self.driver.session() as session:
            return [dict(r) for r in session.run(query, n=normalized_name, cmax=chapter_max, etype=event_type)]

    def get_shared_events(self, name_a: str, name_b: str, chapter_max: int = None) -> List[Dict[str, Any]]:
        """Events where BOTH entities participate — the substrate of their relationship — ordered by
        chapter, with an optional spoiler boundary."""
        if not self.driver:
            return []
        query = """
        MATCH (a:Entity {normalized_name: $a})-[:PARTICIPATED_IN|HAS_ROLE]->(ev:Event)
              <-[:PARTICIPATED_IN|HAS_ROLE]-(b:Entity {normalized_name: $b})
        WHERE ($cmax IS NULL OR ev.chapter <= $cmax)
        RETURN DISTINCT ev.type AS type, ev.chapter AS chapter, ev.arc AS arc,
                        ev.description AS description
        ORDER BY ev.chapter
        """
        with self.driver.session() as session:
            return [dict(r) for r in session.run(query, a=name_a, b=name_b, cmax=chapter_max)]

    def get_thread_timeline(self, name_a: str, name_b: str = None, chapter_max: int = None,
                            max_hops: int = 12) -> List[Dict[str, Any]]:
        """Reconstruct the SEQUENCE that led to the current situation. Anchors at the latest event
        involving the entity (or the PAIR), then walks SAME_THREAD backward (current->past) to gather
        the whole storyline thread, returned in chronological order. This is the linked-list-of-events
        timeline."""
        if not self.driver:
            return []
        if name_b:
            anchor_q = """
            MATCH (a:Entity {normalized_name: $a})-[:PARTICIPATED_IN|HAS_ROLE]->(ev:Event)
                  <-[:PARTICIPATED_IN|HAS_ROLE]-(b:Entity {normalized_name: $b})
            WHERE ($cmax IS NULL OR ev.chapter <= $cmax)
            RETURN ev.id AS id ORDER BY ev.chapter DESC LIMIT 1
            """
        else:
            anchor_q = """
            MATCH (a:Entity {normalized_name: $a})-[:PARTICIPATED_IN|HAS_ROLE]->(ev:Event)
            WHERE ($cmax IS NULL OR ev.chapter <= $cmax)
            RETURN ev.id AS id ORDER BY ev.chapter DESC LIMIT 1
            """
        walk_q = """
        MATCH (anchor:Event {id: $id})
        MATCH (anchor)-[:SAME_THREAD*0..%d]->(e:Event)
        WITH DISTINCT e ORDER BY e.chapter
        RETURN e.type AS type, e.chapter AS chapter, e.arc AS arc, e.description AS description
        """ % int(max_hops)
        with self.driver.session() as session:
            rec = session.run(anchor_q, a=name_a, b=name_b, cmax=chapter_max).single()
            if not rec:
                return []
            return [dict(r) for r in session.run(walk_q, id=rec["id"])]

    def merge_nodes(self, canonical_name: str, duplicate_name: str):
        """Merges a duplicate alias node into the canonical node, transferring all relationships and properties."""
        query = """
        MATCH (c:Entity {normalized_name: $canonical})
        MATCH (d:Entity {normalized_name: $duplicate})
        CALL apoc.refactor.mergeNodes([c, d], {
            properties: "combine",
            mergeRels: true
        })
        YIELD node
        RETURN node
        """
        with self.driver.session() as session:
            try:
                session.run(query, canonical=canonical_name, duplicate=duplicate_name)
                logging.info(f"Merged Neo4j nodes: '{duplicate_name}' into '{canonical_name}'")
            except Exception as e:
                logging.error(f"Failed to merge Neo4j nodes (APOC might not be available): {e}")
                # Fallback: Just delete the duplicate if APOC fails to avoid dangling nodes
                fallback_query = "MATCH (d:Entity {normalized_name: $duplicate}) DETACH DELETE d"
                session.run(fallback_query, duplicate=duplicate_name)

    def rollback_chapter(self, chapter: int):
        """Rolls back ALL graph changes made during a specific chapter."""
        event_prefix = f"evt_ch{chapter}_"
        with self.driver.session() as session:
            # 1. Delete all explicit entity-to-entity relationships created by this chapter's events
            session.run("""
                MATCH ()-[r]->() 
                WHERE r.event_id STARTS WITH $event_prefix
                DELETE r
            """, event_prefix=event_prefix)

            # 2. Delete all events from this chapter (and their connected edges like PARTICIPATED_IN)
            session.run("MATCH (ev:Event {chapter: $chapter}) DETACH DELETE ev", chapter=chapter)
            
            # 3. Delete any entity nodes that were FIRST CREATED in this chapter
            session.run("""
                MATCH (e:Entity {created_in_chapter: $chapter})
                DETACH DELETE e
            """, chapter=chapter)

            # 4. Delete the Chapter node if we explicitly created it
            session.run("MATCH (c:Chapter {number: $chapter}) DETACH DELETE c", chapter=chapter)
            
            # 5. Delete any Arc nodes that no longer have any events linked to them
            session.run("""
                MATCH (a:Arc)
                WHERE NOT (a)<-[:HAPPENED_IN_ARC]-(:Event)
                DETACH DELETE a
            """)

            # 6. Clean up any remaining completely orphaned entity nodes
            session.run("MATCH (e:Entity) WHERE NOT (e)--() DETACH DELETE e")

            # 7. Clean up Cause nodes left dangling after their events were deleted
            session.run("MATCH (c:Cause) WHERE NOT (c)<-[:CAUSED_BY]-() DETACH DELETE c")
            
        logging.info(f"Successfully rolled back Graph DB events, relationships, and chapter-created entities for chapter {chapter}")

    def clear_database(self):
        """WARNING: Deletes all nodes and relationships."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
