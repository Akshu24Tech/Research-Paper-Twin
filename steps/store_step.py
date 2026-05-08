import logging

import pandas as pd
from qdrant_client.models import PointStruct
from tqdm import tqdm
from zenml import step

from utils.qdrant_client import ensure_collection_exists, get_client, get_collection_name

logger = logging.getLogger(__name__)

CHUNK_SIZE = 256  # Number of points per upsert call


@step(enable_cache=False) 
def store_step(df: pd.DataFrame) -> None:
    """
    Upsert paper vectors + metadata into Qdrant.

    Args:
        df: DataFrame with columns including 'embedding' (numpy array),
            'id', 'title', 'abstract', 'categories', 'authors'

    HOW TO VERIFY:
        After running, open Qdrant dashboard:
        - Local:  http://localhost:6333/dashboard
        - Cloud:  https://cloud.qdrant.io → your cluster → Collections
        You should see your collection with N vectors.
    """
    client = get_client()
    collection_name = get_collection_name()
    print(collection_name)
    
    if df.empty or "embedding" not in df.columns or df["embedding"].isna().all():
        logger.error("DataFrame is empty or has no embeddings — skipping upsert. Check upstream steps.")
        return

    vector_size = len(df["embedding"].iloc[0])
    logger.info(f"Vector dimension: {vector_size}")

    ensure_collection_exists(client, collection_name, vector_size)

    logger.info(f"Preparing {len(df):,} points for upsert...")

    points = []
    for i, row in df.iterrows():
        points.append(
            PointStruct(
                id=i,  
                vector=row["embedding"].tolist(), 
                payload={
                    "arxiv_id":   row["id"],
                    "title":      row["title"],
                    "abstract":   row["abstract"][:1000], 
                    "categories": row["categories"],
                    "authors":    str(row.get("authors", ""))[:200],
                    "arxiv_url":  f"https://arxiv.org/abs/{row['id']}",
                },
            )
        )

    total_chunks = (len(points) + CHUNK_SIZE - 1) // CHUNK_SIZE
    logger.info(f"Upserting in {total_chunks} chunks of {CHUNK_SIZE}...")

    for i in tqdm(range(0, len(points), CHUNK_SIZE), desc="Upserting to Qdrant"):
        chunk = points[i : i + CHUNK_SIZE]
        client.upsert(collection_name=collection_name, points=chunk)

    info = client.get_collection(collection_name)
    stored = info.points_count
    logger.info(f"Done. Collection '{collection_name}' now has {stored:,} points.")

    if stored < len(df) * 0.95:
        logger.warning(
            f"Expected ~{len(df):,} points but only found {stored:,}. "
            "Some upserts may have failed — check Qdrant logs."
        )
