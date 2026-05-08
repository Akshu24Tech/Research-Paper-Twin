import os
import sys

from dotenv import load_dotenv

load_dotenv()

# ── Validate environment before running ──────────────────────────────────────
def validate_env() -> bool:
    required = ["QDRANT_URL"]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        print(f"[ERROR] Missing required environment variables: {missing}")
        print("        Copy .env.example to .env and fill in your values.")
        return False
    return True


def main():
    if not validate_env():
        sys.exit(1)

    from pipelines.embedding_pipeline import embedding_pipeline

    # Read config from .env
    category_filter = os.getenv("CATEGORY_FILTER", "cs.")
    n = int(os.getenv("PAPERS_TO_EMBED", 20_000))
    n_to_load = int(os.getenv("PAPERS_TO_LOAD", 100_000))

    print("=" * 60)
    print("Research Paper Twin — Embedding Pipeline")
    print("=" * 60)
    print(f"  Category filter : {category_filter or '(all categories)'}")
    print(f"  Papers to embed : {n:,}")
    print(f"  Embedding model : {os.getenv('EMBEDDING_MODEL', 'allenai-specter')}")
    print(f"  Qdrant URL      : {os.getenv('QDRANT_URL')}")
    print(f"  Collection      : {os.getenv('QDRANT_COLLECTION', 'arxiv_papers')}")
    print("=" * 60)
    print()
    print("Starting pipeline... (check http://localhost:8237 for dashboard)")
    print()

    # Run the pipeline
    # ZenML handles: step execution, artifact storage, caching, logging
    embedding_pipeline(
        category_filter=category_filter,
        n=n,
        n_to_load=n_to_load,
    )

    print()
    print("=" * 60)
    print("Pipeline complete! You can now run the Streamlit app:")
    print("  streamlit run app/streamlit_app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
