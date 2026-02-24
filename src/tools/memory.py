import os
import uuid
from datetime import datetime

import chromadb
from sentence_transformers import SentenceTransformer

# all-MiniLM-L6-v2: 22MB, 384-dim, fast CPU inference — good small local embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_collection = None
_embedder: SentenceTransformer | None = None


def init_memory() -> None:
    """Eagerly initialize the embedding model and ChromaDB connection.

    Call this once at startup after load_dotenv() so the model is warm
    before the first user message arrives.
    """
    global _collection, _embedder

    print(f"[memory] Loading embedding model: {EMBEDDING_MODEL}")
    _embedder = SentenceTransformer(EMBEDDING_MODEL)
    print(f"[memory] Embedding model ready.")

    client = chromadb.CloudClient(
        api_key=os.environ["CHROMA_DB_API_KEY"],
        tenant=os.environ["CHROMA_TENANT"],
        database=os.environ["CHROMA_DATABASE"],
    )
    # Do not pass embedding_function — we compute and pass embeddings manually
    # to avoid conflicts with whatever function config ChromaDB has persisted.
    _collection = client.get_or_create_collection(
        name="agent_memory",
        metadata={"hnsw:space": "cosine"},
    )
    print(f"[memory] Connected to ChromaDB Cloud. Collection has {_collection.count()} memories.")


def _embed(texts: list[str]) -> list[list[float]]:
    return _embedder.encode(texts, normalize_embeddings=True).tolist()


def store_memory(text: str, memory_type: str = "fact", source: str = "conversation") -> None:
    """Store a discrete memory.

    Args:
        text: The fact or information to store.
        memory_type: One of 'fact', 'preference', 'tool_result', 'task_outcome'.
        source: Which tool or process produced this memory.
    """
    if _collection is None:
        print("[memory] Skipping store — not initialized.")
        return
    try:
        _collection.add(
            documents=[text],
            embeddings=_embed([text]),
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
        query: Natural language query — embedded locally, no API call.
        n_results: Number of memories to return.
        memory_type: Optional filter ('fact', 'preference', 'tool_result', 'task_outcome').

    Returns:
        List of memory strings, most relevant first. Empty list if none found.
    """
    if _collection is None:
        return []
    try:
        count = _collection.count()
        if count == 0:
            return []

        kwargs: dict = {
            "query_embeddings": _embed([query]),
            "n_results": min(n_results, count),
        }
        if memory_type:
            kwargs["where"] = {"type": memory_type}

        results = _collection.query(**kwargs)
        docs = results["documents"][0]
        print(f"[memory] Retrieved {len(docs)} memories for: {query[:60]}")
        return docs
    except Exception as e:
        print(f"[memory] Failed to retrieve memories: {e}")
        return []
