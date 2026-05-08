import os

from dotenv import load_dotenv
from zenml import pipeline

from steps.embed_step import embed_step
from steps.load_dataset_step import load_dataset_step
from steps.sample_step import sample_step
from steps.store_step import store_step

load_dotenv()


@pipeline(name="arxiv_embedding_pipeline")
def embedding_pipeline(
    category_filter: str = "cs.",
    n: int = 20_000,
    n_to_load: int = 100_000,
) -> None:
    """
    Full offline pipeline: Load → Filter → Embed → Store

    Args:
        category_filter: ArXiv category prefix to keep (e.g. "cs.", "cs.AI")
        n:               Number of papers to embed and store
        n_to_load:       Number of papers to fetch from HuggingFace
    """
    raw_df = load_dataset_step(n_to_load=n_to_load)

    sampled_df = sample_step(
        df=raw_df,
        category_filter=category_filter,
        n=n,
    )

    embedded_df = embed_step(df=sampled_df)

    store_step(df=embedded_df)
