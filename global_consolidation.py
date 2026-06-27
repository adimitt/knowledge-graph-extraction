"""
Tier 3 — Global Entity Resolution Consolidation.
=================================================
Incremental resolution is greedy and order-dependent: it must decide "same entity or new?" the
instant it first sees a mention, with no knowledge of later chapters. So a marriage surname change
("Tyria Wyvern" -> "Tyria Portman") that the model doesn't explicitly flag ends up as two entities.

This pass runs ONCE at the end, with the FULL knowledge bank, and re-clusters entities using three
signals at once:
  - name similarity   (string)
  - context similarity (cosine of the entity context-centroid embeddings)
  - a hard relative/honorific VETO (never merge father/daughter, husband/wife, siblings)

Pairs scoring above `auto_threshold` are unioned (auto-merged). Pairs in the middle band get a
`MAYBE_SAME_AS` edge for human review instead of a silent wrong merge. Because it runs on the KB,
it is driven entirely by the (free) Tier-2 replay — no LLM calls.
"""
import logging
import math
from collections import defaultdict


class GlobalConsolidator:
    def __init__(self, er_engine, state_manager):
        self.er = er_engine
        self.state = state_manager
        self.vectors = er_engine.vectors

    # ---- signals -------------------------------------------------------------

    def _entity_embeddings(self) -> dict:
        """Embed each CHARACTER entity's STORED KB context directly — canonical name + aliases +
        per-chapter context + traits — and key by canonical id.

        We deliberately embed the authoritative KB text here rather than reading the separately
        maintained `entity_centroids` collection: the KB context is the complete, source-of-truth
        description (every chapter's context + traits), so the match is robust and self-contained
        (no dependency on a running centroid that can drift or fail to populate)."""
        kb = self.state.load_knowledge_bank()
        ids, texts = [], []
        for k, v in kb.items():
            if not isinstance(v, dict) or v.get("type") != "CHARACTER":
                continue
            parts = [v.get("canonical_name") or k]
            parts += list(v.get("aliases", []) or [])
            parts += list(v.get("context", []) or [])
            parts += list(v.get("traits", []) or [])
            profile = " ".join(str(p) for p in parts if p).strip()
            if profile:
                ids.append(k)
                texts.append(profile)
        emb = {}
        if not texts:
            return emb
        try:
            vecs = self.vectors.embedding_fn(texts)  # one batched embedding call
            for k, vec in zip(ids, vecs):
                if vec is not None and len(vec):
                    emb[k] = list(vec)
        except Exception as e:
            logging.warning(f"Consolidation: could not embed KB context ({e}); context signal off.")
        return emb

    @staticmethod
    def _cosine(a, b) -> float:
        if a is None or b is None:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else 0.0

    # ---- clustering ----------------------------------------------------------

    def find_clusters(self, auto_threshold=0.87, review_threshold=0.80):
        """Returns (merges, maybe): merges = {canonical_id: [member_ids]} for auto-merge clusters;
        maybe = [(a, b, score)] borderline pairs for the review queue."""
        kb = self.state.load_knowledge_bank()
        emb = self._entity_embeddings()
        ids = [k for k, v in kb.items() if isinstance(v, dict) and v.get("type") == "CHARACTER"]

        parent = {i: i for i in ids}
        def find(x):
            root = x
            while parent[root] != root:
                root = parent[root]
            while parent[x] != root:           # path compression
                parent[x], x = root, parent[x]
            return root
        def union(a, b):
            parent[find(a)] = find(b)

        maybe = []
        # Blocking: only compare entities sharing a GIVEN name. A surname change keeps the given
        # name, so this catches "tyria wyvern"/"tyria portman" while keeping the O(n^2) comparison
        # tiny (within-block only). The given token is name-order-aware (Korean "Kim Dokja" blocks
        # on "dokja", not the shared surname "kim") so ORV's many Kims don't pile into one block.
        blocks = defaultdict(list)
        for i in ids:
            blocks[self.er._given_token(i.split()) or i].append(i)

        for _gn, members in blocks.items():
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    a, b = members[x], members[y]
                    # Hard veto: relatives / titled references are different people.
                    if self.er.given_name_conflict(a, b, "CHARACTER"):
                        continue
                    # Blocking already guarantees a shared given-name token (a strong same-person
                    # prior for a surname change), and the veto removed relatives/spouses. So the
                    # discriminator among survivors is CONTEXT similarity. Name-string sim is the
                    # WRONG signal here: a marriage surname change makes "tyria wyvern"/"tyria
                    # portman" score LOW on purpose. We need the embedding, so skip if it's missing.
                    if a not in emb or b not in emb:
                        continue
                    score = self._cosine(emb[a], emb[b])
                    if score >= auto_threshold:
                        union(a, b)
                    elif score >= review_threshold:
                        maybe.append((a, b, round(score, 3)))

        clusters = defaultdict(list)
        for i in ids:
            clusters[find(i)].append(i)
        merges = {root: m for root, m in clusters.items() if len(m) > 1}
        return merges, maybe

    # ---- apply ---------------------------------------------------------------

    def apply_to_kb(self, merges: dict) -> int:
        """Fold each cluster into one canonical KB entry. Canonical = earliest first_seen (most
        established); ties broken by the longer (more complete) name. Returns #entities removed."""
        kb = self.state.load_knowledge_bank()
        removed = 0
        for _root, members in merges.items():
            members = [m for m in members if m in kb]
            if len(members) < 2:
                continue
            canon = min(members, key=lambda m: (kb[m].get("first_seen", 10**9), -len(m)))
            centry = kb[canon]
            for m in members:
                if m == canon:
                    continue
                dup = kb.get(m, {})
                for f in ("aliases", "context", "appearance", "traits"):
                    centry.setdefault(f, [])
                    for v in (dup.get(f, []) or []):
                        if v not in centry[f]:
                            centry[f].append(v)
                disp = dup.get("canonical_name") or m
                if disp not in centry.setdefault("aliases", []):
                    centry["aliases"].append(disp)
                centry["first_seen"] = min(centry.get("first_seen", 10**9), dup.get("first_seen", 10**9))
                del kb[m]
                removed += 1
            centry["canonical_name"] = self.er._best_canonical_name(canon, centry.get("aliases", []))
            kb[canon] = centry
            logging.info(f"Consolidated {members} -> {canon!r}")
        self.state.save_knowledge_bank(kb)
        self.state.flush_knowledge_bank()
        return removed

    def write_review_queue(self, graph, maybe: list):
        """Persist borderline pairs as MAYBE_SAME_AS edges in the graph for human review."""
        if not maybe:
            return
        for a, b, score in maybe:
            try:
                graph.defer_merge_entities(a, b)
            except Exception as e:
                logging.warning(f"Could not write MAYBE_SAME_AS {a}~{b}: {e}")
        logging.info(f"Consolidation: flagged {len(maybe)} borderline pair(s) as MAYBE_SAME_AS.")
