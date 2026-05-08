import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from dotenv import load_dotenv

load_dotenv()


def get_client() -> QdrantClient:
    """
    Returns a configured QdrantClient.

    Reads QDRANT_URL and QDRANT_API_KEY from environment variables.
    If QDRANT_API_KEY is empty (local Docker setup), connects without auth.

    Usage:
        from utils.qdrant_client import get_client
        client = get_client()
    """
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    api_key = os.getenv("QDRANT_API_KEY", "").strip()

    if api_key:
        # Cloud Qdrant: needs API key for authentication
        return QdrantClient(url=url, api_key=api_key)
    else:
        # Local Qdrant (Docker): no auth needed
        return QdrantClient(url=url)


def get_collection_name() -> str:
    """Returns the collection name from env, defaulting to 'arxiv_papers'."""
    return os.getenv("QDRANT_COLLECTION", "arxiv_papers")


def ensure_collection_exists(client: QdrantClient, collection_name: str, vector_size: int) -> None:
    """
    Creates the Qdrant collection if it doesn't already exist.

    WHY THIS CHECK:
        Calling recreate_collection() unconditionally would wipe all your
        stored vectors every time you re-run any part of the pipeline.
        This function only creates the collection on first run.

    Args:
        client:          Active QdrantClient instance
        collection_name: Name for the vector collection
        vector_size:     Dimension of your embedding vectors
                         (768 for SPECTER / all-mpnet-base-v2)
    """
    existing = [c.name for c in client.get_collections().collections]

    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )
        print(f"[Qdrant] Created collection '{collection_name}' (dim={vector_size})")
    else:
        print(f"[Qdrant] Collection '{collection_name}' already exists — skipping creation")
