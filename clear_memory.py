"""Delete all embeddings from the agent_memory ChromaDB collection."""

import os
from dotenv import load_dotenv
import chromadb

load_dotenv()

client = chromadb.CloudClient(
    api_key=os.environ["CHROMA_DB_API_KEY"],
    tenant=os.environ["CHROMA_TENANT"],
    database=os.environ["CHROMA_DATABASE"],
)

collection = client.get_or_create_collection(name="agent_memory")
count = collection.count()

if count == 0:
    print("Collection is already empty.")
else:
    # Delete the collection and recreate it — faster than fetching all IDs
    client.delete_collection("agent_memory")
    client.create_collection(name="agent_memory", metadata={"hnsw:space": "cosine"})
    # No embedding_function attached — agent.py computes and passes embeddings manually.
    print(f"Cleared {count} memories from agent_memory.")
