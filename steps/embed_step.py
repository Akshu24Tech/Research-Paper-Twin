import os
import logging
from typing import Annotated

import torch
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from zenml import step

load_dotenv()
logger = logging.getLogger(__name__)


def _format_text_for_model(row: pd.Series, model_name: str) -> str:
    """
    Format paper text for the specific model's expected input.

    SPECTER was trained on "title [SEP] abstract" format.
    Using this exact format gives better embeddings than plain concatenation.

    all-mpnet works best with plain concatenation.
    """
    title = row["title"]
    abstract = row["abstract"]

    if "specter" in model_name.lower():
        return f"{title} [SEP] {abstract}"
    else:
        return f"{title}. {abstract[:400]}"


@step(enable_cache=True)
def embed_step(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate embeddings for each paper using a sentence-transformer.

    Args:
        df: Filtered DataFrame from sample_step

    Returns:
        Same DataFrame with an "embedding" column containing numpy arrays

    HOW TO TUNE:
        - Change EMBEDDING_MODEL in .env to switch models
        - Increase batch_size if you have more RAM (speeds up processing)
        - Set show_progress_bar=False to reduce log output in production
    """
    model_name = os.getenv("EMBEDDING_MODEL", "allenai-specter")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # GPU: batch_size=256+ is safe; CPU: keep at 32 to avoid OOM
    batch_size = 256 if device == "cuda" else 32

    logger.info(f"Loading embedding model: '{model_name}' on {device.upper()}...")
    logger.info("(First run will download ~400 MB and cache locally)")

    model = SentenceTransformer(model_name, device=device)

    embedding_dim = model.get_sentence_embedding_dimension()
    logger.info(f"Model loaded. Embedding dimension: {embedding_dim}")

    logger.info("Formatting text inputs...")
    texts = [_format_text_for_model(row, model_name) for _, row in df.iterrows()]

    if not texts:
        logger.warning("No papers to embed — dataframe is empty. Check your CATEGORY_FILTER and PAPERS_TO_LOAD settings.")
        df["embedding"] = pd.Series(dtype=object)
        return df

    logger.info(f"Embedding {len(texts):,} papers on {device.upper()} (batch_size={batch_size})...")
    if device == "cpu":
        logger.info("No GPU detected — running on CPU (~10-15 min for 20k papers)")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,  
        normalize_embeddings=True,
                                   
    )

    df = df.copy()
    df["embedding"] = list(embeddings)

    logger.info(f"Embedding complete. Shape of first vector: {embeddings[0].shape}")
    return df
