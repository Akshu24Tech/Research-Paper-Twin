import os
import logging

import pandas as pd
from datasets import load_dataset
from dotenv import load_dotenv
from zenml import step

load_dotenv()
logger = logging.getLogger(__name__)


@step(enable_cache=True)  # ZenML skips this step on re-runs if nothing changed
def load_dataset_step(n_to_load: int = 100_000) -> pd.DataFrame:
    """
    Load raw ArXiv paper metadata from HuggingFace.

    Args:
        n_to_load: Number of papers to load (passed explicitly so ZenML
                   detects changes and invalidates cache correctly)

    Returns:
        DataFrame with columns: id, title, abstract, categories, authors
    """
    logger.info(f"Loading {n_to_load:,} papers from HuggingFace (streaming)...")

    dataset = load_dataset(
        "gfissore/arxiv-abstracts-2021",
        split="train",
        streaming=True,
    )

    records = []
    for i, item in enumerate(dataset):
        if i >= n_to_load:
            break

        # categories is stored as a string like "['cs.LG', 'cs.AI']" — flatten to space-separated
        raw_cats = item.get("categories", "")
        if isinstance(raw_cats, list):
            categories = " ".join(raw_cats)
        else:
            # strip brackets/quotes from string representation
            categories = str(raw_cats).strip("[]'\" ").replace("', '", " ").replace('", "', " ")

        records.append({
            "id":         item.get("id", ""),
            "title":      item.get("title", "").strip().replace("\n", " "),
            "abstract":   item.get("abstract", "").strip().replace("\n", " "),
            "categories": categories,
            "authors":    str(item.get("authors", ""))[:200],
        })

        if (i + 1) % 10_000 == 0:
            logger.info(f"  Loaded {i + 1:,} papers...")

    df = pd.DataFrame(records)
    logger.info(f"Done. Loaded {len(df):,} papers. Columns: {list(df.columns)}")

    # Log sample category values so we can verify the format
    if len(df) > 0 and "categories" in df.columns:
        sample_cats = df["categories"].dropna().head(10).tolist()
        logger.info(f"Sample category values: {sample_cats}")

    return df
