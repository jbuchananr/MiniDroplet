import os
import uuid
from datetime import datetime

import requests
import chromadb
from chromadb import EmbeddingFunction, Documents, Embeddings


class MiniMaxEmbeddingFunction(EmbeddingFunction):
    """Custom ChromaDB embedding function backed by MiniMax embo-01.

    Uses type='db' when storing documents and type='query' when retrieving —
    MiniMax optimizes the vectors differently for each role.
    """

    MODEL = "embo-01"
    ENDPOINT = "https://api.minimax.chat/v1/embeddings"

    def __init__(self):
        self.api_key = os.environ["MINIMAX_API_KEY"]
        self.group_id = os.environ["MINIMAX_GROUP_ID"]

    def _embed(self, texts: list[str], embed_type: str) -> list[list[float]]:
        response = requests.post(
            f"{self.ENDPOINT}?GroupId={self.group_id}",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.MODEL, "texts": texts, "type": embed_type},
            timeout=30,
        )
        response.raise_for_status()
        return [item["embedding"] for item in response.json()["vectors"]]

    def __call__(self, input: Documents) -> Embeddings:
        """Called by ChromaDB when indexing documents — use 'db' embedding type."""
        return self._embed(list(input), "db")

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query with 'query' type for better retrieval accuracy."""
        return self._embed([query], "query")[0]


# Lazy-initialized singletons
_collection = None
_embedding_fn: MiniMaxEmbeddingFunction | None = None


def _get_collection():
    global _collection, _embedding_fn
    if _collection is None:
        _embedding_fn = MiniMaxEmbeddingFunction()
        client = chromadb.HttpClient(host="localhost", port=8000)
        _collection = client.get_or_create_collection(
            name="agent_memory",
            embedding_function=_embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"[memory] Connected to ChromaDB. Collection has {_collection.count()} memories.")
    return _collection, _embedding_fn


def store_memory(text: str, memory_type: str = "fact", source: str = "conversation") -> None:
    """Store a discrete memory.

    Args:
        text: The fact or information to store.
        memory_type: One of 'fact', 'preference', 'tool_result', 'task_outcome'.
        source: Which tool or process produced this memory.
    """
    try:
        col, _ = _get_collection()
        col.add(
            documents=[text],
            ids=[str(uuid.uuid4())],
            metadatas=[{
                "timestamp": datetime.utcnow().isoformat(),
                "type": memory_type,
                "source": source,
            }],
        )
        print(f"[memory] Stored [{memory_type}|{source}]: {text[:80]}")
    except Exception as e:
        print(f"[memory] Failed to store memory: {e}")


def retrieve_memories(query: str, n_results: int = 3, memory_type: str | None = None) -> list[str]:
    """Retrieve the most semantically relevant memories for a query.

    Args:
        query: The search query (embedded with 'query' type for better accuracy).
        n_results: Number of memories to return.
        memory_type: Optional filter to restrict to a specific memory type.

    Returns:
        List of memory strings, most relevant first. Empty list if none found.
    """
    try:
        col, emb_fn = _get_collection()
        count = col.count()
        if count == 0:
            return []

        # Use query-type embedding — MiniMax optimizes these differently from db vectors
        query_embedding = emb_fn.embed_query(query)

        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, count),
        }
        if memory_type:
            kwargs["where"] = {"type": memory_type}

        results = col.query(**kwargs)
        docs = results["documents"][0]
        print(f"[memory] Retrieved {len(docs)} memories for: {query[:60]}")
        return docs
    except Exception as e:
        print(f"[memory] Failed to retrieve memories: {e}")
        return []
