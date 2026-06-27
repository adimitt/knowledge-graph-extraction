import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
import requests
import logging
from typing import List, Dict, Optional, Any

class RemoteOllamaEmbeddingFunction(EmbeddingFunction):
    def __init__(self, url="http://localhost:11434/api/embed", model_name="nomic-embed-text"):
        self.url = url
        self.model_name = model_name

    def __call__(self, input: Documents) -> Embeddings:
        try:
            # Try the modern batch endpoint first
            response = requests.post(
                self.url,
                json={
                    "model": self.model_name,
                    "input": input
                }
            )
            
            # If 404, it might be an older Ollama version that only has /api/embeddings
            if response.status_code == 404 and self.url.endswith("/api/embed"):
                logging.warning("Ollama /api/embed endpoint not found. Falling back to /api/embeddings (sequential). Please consider updating Ollama.")
                fallback_url = self.url.replace("/api/embed", "/api/embeddings")
                embeddings = []
                for text in input:
                    res = requests.post(fallback_url, json={"model": self.model_name, "prompt": text})
                    if res.status_code == 404:
                         raise ValueError(f"Model '{self.model_name}' not found. Did you run 'ollama pull {self.model_name}'?")
                    res.raise_for_status()
                    embeddings.append(res.json()["embedding"])
                return embeddings
                
            if response.status_code == 404:
                raise ValueError(f"Model '{self.model_name}' not found. Did you run 'ollama pull {self.model_name}'?")
                
            response.raise_for_status()
            data = response.json()
            return data["embeddings"]
        except Exception as e:
            logging.error(f"Failed to embed text with Ollama. Is the model '{self.model_name}' pulled? Error: {e}")
            raise e

class VectorStore:
    def __init__(self, db_path="output/chroma_db", summary_collection="novel_summaries", entity_collection="entity_centroids"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.embedding_fn = RemoteOllamaEmbeddingFunction()
        
        self.summary_collection = self.client.get_or_create_collection(
            name=summary_collection,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
        
        self.entity_collection = self.client.get_or_create_collection(
            name=entity_collection,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )

    # =====================================================
    # SUMMARIES (Hierarchical RAG)
    # =====================================================

    def add_summaries(self, documents: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
        """
        Adds summary documents with hierarchical metadata (novel, arc, chapter).
        """
        batch_size = 50
        for i in range(0, len(documents), batch_size):
            end = i + batch_size
            logging.info(f"Embedding and inserting summaries batch {i} to {end}...")
            self.summary_collection.upsert(
                documents=documents[i:end],
                metadatas=metadatas[i:end],
                ids=ids[i:end]
            )

    def query_summaries(self, query_text: str, level: str = "chapter", n_results: int = 5, arc_filter: int = None):
        """
        Queries the summary collection.
        'level' can be 'chapter', 'arc', or 'novel' to support broad vs specific LLM routing.
        """
        where_clause = {"level": level}
        if arc_filter is not None:
            where_clause["arc"] = arc_filter

        return self.summary_collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where_clause
        )

    # =====================================================
    # ENTITY CENTROIDS (Context Building)
    # =====================================================

    # Maximum number of recent context sentences kept per entity. Unbounded concatenation would
    # eventually exceed the embedder's context window (silently truncating, degrading recall) and
    # is not a true centroid. A rolling window keeps the profile fresh and bounded.
    MAX_CONTEXT_SENTENCES = 40
    _CTX_SEP = " ||| "

    def add_or_update_entity_context(self, normalized_name: str, context_sentence: str, entity_type: str = None):
        """
        Appends a new sentence to an entity's context profile (bounded rolling window) and
        re-embeds. Also stores entity_type in metadata for type-aware filtering.
        """
        if not context_sentence or not context_sentence.strip():
            return

        # Fetch existing profile
        existing = self.entity_collection.get(ids=[normalized_name])

        if existing and existing["documents"] and len(existing["documents"]) > 0:
            current_context = existing["documents"][0]
            sentences = [s for s in current_context.split(self._CTX_SEP) if s.strip()]
            # Preserve existing type if no new type is provided
            existing_meta = existing["metadatas"][0] if existing["metadatas"] else {}
            stored_type = existing_meta.get("entity_type") or entity_type
        else:
            sentences = []
            stored_type = entity_type

        # Append (dedupe) and keep only the most recent N sentences.
        if context_sentence not in sentences:
            sentences.append(context_sentence)
        sentences = sentences[-self.MAX_CONTEXT_SENTENCES:]
        new_context = self._CTX_SEP.join(sentences)

        self.entity_collection.upsert(
            documents=[new_context],
            metadatas=[{"name": normalized_name, "entity_type": stored_type or ""}],
            ids=[normalized_name]
        )

    def find_similar_entities(self, context_sentence: str, n_results: int = 3, entity_type: str = None):
        """
        Performs an Embedding ANN Retrieval to find candidate entities based on context.
        When entity_type is provided, only entities of that type are returned,
        preventing cross-type false matches (e.g. CHARACTER 'Dragon' -> LOCATION 'Dragon's Lair').
        """
        if self.entity_collection.count() == 0:
            return {"ids": [[]], "distances": [[]]}

        # Build optional type filter
        where_clause = None
        if entity_type:
            where_clause = {"entity_type": entity_type}

        # Count matching entities for this type to avoid n_results > collection size
        if where_clause:
            try:
                type_count = len(self.entity_collection.get(where=where_clause)["ids"])
            except Exception:
                type_count = self.entity_collection.count()
        else:
            type_count = self.entity_collection.count()

        if type_count == 0:
            return {"ids": [[]], "distances": [[]]}

        actual_n = min(n_results, type_count)
        query_kwargs = {
            "query_texts": [context_sentence],
            "n_results": actual_n
        }
        if where_clause:
            query_kwargs["where"] = where_clause

        return self.entity_collection.query(**query_kwargs)
