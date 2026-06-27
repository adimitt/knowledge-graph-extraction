"""
Zero-shot NER pre-pass (GLiNER, optional fastcoref) that SEEDS candidate named entities into the
chapter prompt. Purpose: lift entity RECALL — the LLM tends to miss named entities (multi-word
factions like "Seven Great Masters of the Continent", secondary characters, places mentioned in
passing). GLiNER scans the raw chapter text and produces a candidate list that is injected into the
prompt as a hint; the LLM still arbitrates types/context and is told to ignore false positives, so
this only adds recall without forcing junk into the graph.

Gated behind LLM_NER_PREPASS=1 so the pipeline runs without the heavy deps when disabled.
"""
import logging
import re


class NERPrepass:
    # Domain-tuned zero-shot labels for noble-court / cultivation web novels.
    DOMAIN_LABELS = [
        "person", "location", "organization", "family", "faction",
        "item", "artifact", "title", "ability", "creature", "deity",
    ]

    # Common role/relationship/generic nouns GLiNER tags as entities but which are NOT named
    # entities. Anything whose tokens are ALL in this set is dropped (e.g. "his father", "noble").
    _ROLE_STOPWORDS = {
        "father", "mother", "son", "daughter", "brother", "sister", "wife", "husband",
        "parent", "child", "children", "uncle", "aunt", "cousin", "nephew", "niece",
        "lord", "lady", "sir", "miss", "master", "mistress", "servant", "maid", "butler",
        "knight", "noble", "nobleman", "mercenary", "soldier", "guard", "king", "queen",
        "prince", "princess", "duke", "duchess", "count", "baron", "viscount", "emperor",
        "man", "woman", "girl", "boy", "child", "person", "people", "family", "estate",
        "talent", "ability", "skill", "power", "house", "home", "the", "his", "her", "their",
    }

    def __init__(self, model_name="urchade/gliner_medium-v2.1", threshold=0.5,
                 chunk_chars=1500, max_candidates=40):
        self.model_name = model_name
        self.threshold = threshold
        self.chunk_chars = chunk_chars
        self.max_candidates = max_candidates
        self._model = None

    def _load(self):
        if self._model is None:
            from gliner import GLiNER
            logging.info(f"Loading GLiNER model '{self.model_name}' (one-time, ~50s)...")
            self._model = GLiNER.from_pretrained(self.model_name)
            logging.info("GLiNER model loaded.")
        return self._model

    def _is_named(self, text: str) -> bool:
        """Keep only proper-noun-like candidates: at least one capitalized alphabetic token, and
        not made up ENTIRELY of generic role words. Drops 'his father', 'estate', 'talent', 'noble'
        while keeping 'Elric Portman', 'Lord Wyvern', 'Seven Great Masters'."""
        toks = re.findall(r"[A-Za-z]+", text)
        if not toks:
            return False
        if not any(t[0].isupper() for t in toks):
            return False
        if all(t.lower() in self._ROLE_STOPWORDS for t in toks):
            return False
        return True

    def extract_candidates(self, text: str) -> list:
        """Return a deduped, score-ranked list of candidate named-entity strings for the chapter."""
        if not text:
            return []
        model = self._load()
        best = {}
        for i in range(0, len(text), self.chunk_chars):
            chunk = text[i:i + self.chunk_chars]
            try:
                preds = model.predict_entities(chunk, self.DOMAIN_LABELS, threshold=self.threshold)
            except Exception as e:
                logging.warning(f"GLiNER prediction failed on a chunk: {e}")
                continue
            for e in preds:
                t = re.sub(r"\s+", " ", e["text"].strip())
                if not self._is_named(t):
                    continue
                if t not in best or e["score"] > best[t]:
                    best[t] = e["score"]
        ranked = sorted(best.items(), key=lambda kv: -kv[1])[: self.max_candidates]
        return [t for t, _ in ranked]
