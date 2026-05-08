import os
import logging

import pandas as pd
from dotenv import load_dotenv
from zenml import step

load_dotenv()
logger = logging.getLogger(__name__)


@step(enable_cache=True)
def sample_step(
    df: pd.DataFrame,
    category_filter: str = "",  
    n: int = 0,                 
) -> pd.DataFrame:
    """
    Filter by ArXiv category and sample N papers.

    Args:
        df:              Raw DataFrame from load_dataset_step
        category_filter: ArXiv category prefix, e.g. "cs." or "cs.LG"
                         Empty string = keep all categories
        n:               Number of papers to keep after filtering

    Returns:
        Cleaned, sampled DataFrame ready for embedding

    HOW TO TUNE:
        - Set CATEGORY_FILTER=cs.AI in .env for AI papers only
        - Set PAPERS_TO_EMBED=50000 for larger index (slower but better recall)
    """
    if not category_filter:
        category_filter = os.getenv("CATEGORY_FILTER", "cs.")
    if n == 0:
        n = int(os.getenv("PAPERS_TO_EMBED", 20_000))

    original_count = len(df)
    logger.info(f"Starting with {original_count:,} papers")

    if category_filter:
        df = df[df["categories"].str.contains(category_filter, na=False)]
        logger.info(f"After category filter '{category_filter}': {len(df):,} papers")

    df = df.dropna(subset=["abstract", "title"])
    df = df[df["abstract"].str.len() > 50]
    df = df[df["title"].str.len() > 5]
    logger.info(f"After dropping bad rows: {len(df):,} papers")

    df = df.drop_duplicates(subset=["id"])
    logger.info(f"After deduplication: {len(df):,} papers")

    actual_n = min(n, len(df))
    df = df.sample(n=actual_n, random_state=42).reset_index(drop=True)
    logger.info(f"Final sample: {actual_n:,} papers")

    df["title"] = df["title"].str.strip().str.replace(r"\s+", " ", regex=True)
    df["abstract"] = df["abstract"].str.strip().str.replace(r"\s+", " ", regex=True)

    return df
