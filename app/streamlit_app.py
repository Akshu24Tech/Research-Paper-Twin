import os
import sys

import streamlit as st
from dotenv import load_dotenv

# Make sure imports from project root work when running `streamlit run app/streamlit_app.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv()


# ── Cached resource loaders ───────────────────────────────────────────────────
# @st.cache_resource: loaded once, shared across all sessions.
# Without this, every button click reloads the 400 MB model.

@st.cache_resource
def load_embedding_model():
    """Load and cache the sentence-transformer model."""
    from sentence_transformers import SentenceTransformer
    model_name = os.getenv("EMBEDDING_MODEL", "allenai-specter")
    st.write(f"Loading embedding model: `{model_name}`...")
    return SentenceTransformer(model_name)


@st.cache_resource
def load_qdrant_client():
    """Load and cache the Qdrant client connection."""
    from utils.qdrant_client import get_client
    return get_client()


def embed_query(query: str, model) -> list:
    """
    Embed the user's query using the same model used in the pipeline.

    For SPECTER: formats as "query [SEP] " (title slot is empty for queries,
    abstract slot holds the query — this is the recommended SPECTER usage
    for search queries).
    """
    model_name = os.getenv("EMBEDDING_MODEL", "allenai-specter")
    if "specter" in model_name.lower():
        text = f"{query} [SEP] "
    else:
        text = query

    vector = model.encode(text, normalize_embeddings=True)
    return vector.tolist()


def search_papers(query_vector: list, top_k: int) -> list:
    """
    Search Qdrant for the top-K most similar paper vectors.

    Returns:
        List of ScoredPoint objects, each with:
          .score   → cosine similarity (0 to 1, higher = more similar)
          .payload → dict with title, abstract, arxiv_id, arxiv_url, categories
    """
    client = load_qdrant_client()
    collection = os.getenv("QDRANT_COLLECTION", "arxiv_papers")

    # client.search() was removed in qdrant-client v1.10+; use query_points instead
    response = client.query_points(
        collection_name=collection,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )
    return response.points


def explain_similarity(query: str, paper_title: str, paper_abstract: str) -> str:
    """
    Use Claude to explain why a paper is similar to the user's query.

    WHY HAIKU (not Sonnet/Opus):
        We call this for EACH result (up to 10 papers).
        Haiku is ~10x cheaper and fast enough for 2-3 sentence explanations.
        Sonnet would be overkill and expensive for this task.

    Returns:
        2-3 sentence explanation string, or empty string if API key not set.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return ""

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        prompt = f"""A researcher has this idea or abstract:
---
{query[:600]}
---

They found this related paper:
Title: {paper_title}
Abstract: {paper_abstract[:500]}

In exactly 2-3 sentences, explain specifically what conceptual overlap makes these related.
Be concrete: mention shared methods, problems, or concepts — not just "both are about AI".
Do not start with "Both" or "This paper"."""

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=150,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()

    except Exception as e:
        return f"(Explanation unavailable: {e})"


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Research Paper Twin",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Research Paper Twin")
st.markdown(
    "Find ArXiv papers that are semantically similar to your research idea or abstract. "
    "Powered by [SPECTER](https://arxiv.org/abs/2004.07180) embeddings + Qdrant vector search."
)

# ── Sidebar: settings ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    top_k = st.slider(
        "Number of results",
        min_value=3,
        max_value=15,
        value=5,
        help="How many similar papers to return",
    )

    show_explanations = st.checkbox(
        "Show AI explanations (why similar?)",
        value=bool(os.getenv("ANTHROPIC_API_KEY", "").strip()),
        help="Requires ANTHROPIC_API_KEY in .env. Uses Claude Haiku.",
    )

    st.divider()
    st.markdown("**Model info**")
    st.code(os.getenv("EMBEDDING_MODEL", "allenai-specter"))
    st.markdown("**Collection**")
    st.code(os.getenv("QDRANT_COLLECTION", "arxiv_papers"))

    st.divider()
    st.markdown("**Example queries to try:**")
    examples = [
        "Attention mechanisms for long-range dependencies in transformers",
        "Reinforcement learning from human feedback for language models",
        "Graph neural networks for molecular property prediction",
        "Self-supervised learning without labeled data",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["query_text"] = ex

# ── Main query area ───────────────────────────────────────────────────────────
query = st.text_area(
    "Your research idea or abstract",
    value=st.session_state.get("query_text", ""),
    height=150,
    placeholder="Paste your abstract, or describe your research idea in 1-3 sentences...",
)

search_clicked = st.button("🔍 Find similar papers", type="primary", use_container_width=True)

# ── Search and display results ────────────────────────────────────────────────
if search_clicked and query.strip():
    # Load model (cached after first load)
    model = load_embedding_model()

    with st.spinner("Embedding your query..."):
        query_vector = embed_query(query.strip(), model)

    with st.spinner(f"Searching {os.getenv('QDRANT_COLLECTION', 'arxiv_papers')} collection..."):
        results = search_papers(query_vector, top_k)

    if not results:
        st.warning(
            "No results found. Make sure the pipeline has been run "
            "and the Qdrant collection is populated."
        )
    else:
        st.success(f"Found {len(results)} similar papers")
        st.divider()

        for i, result in enumerate(results):
            p = result.payload
            score = result.score

            # Similarity score color: green > 0.7, yellow > 0.5, red < 0.5
            if score >= 0.7:
                score_color = "🟢"
            elif score >= 0.5:
                score_color = "🟡"
            else:
                score_color = "🔴"

            with st.expander(
                f"{score_color} #{i+1} — {p.get('title', 'Untitled')}  "
                f"(similarity: {score:.3f})",
                expanded=(i < 3),  # auto-expand top 3 results
            ):
                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(f"**Categories:** `{p.get('categories', 'N/A')}`")
                    if p.get("authors"):
                        st.markdown(f"**Authors:** {p['authors'][:150]}...")

                with col2:
                    arxiv_url = p.get("arxiv_url", f"https://arxiv.org/abs/{p.get('arxiv_id', '')}")
                    st.link_button("Open on ArXiv →", arxiv_url, use_container_width=True)

                st.markdown("**Abstract:**")
                st.markdown(p.get("abstract", "No abstract available"))

                # Optional: LLM explanation of similarity
                if show_explanations:
                    with st.spinner("Generating explanation..."):
                        explanation = explain_similarity(
                            query=query,
                            paper_title=p.get("title", ""),
                            paper_abstract=p.get("abstract", ""),
                        )
                    if explanation:
                        st.info(f"**Why similar?** {explanation}")

elif search_clicked and not query.strip():
    st.warning("Please enter a research idea or abstract before searching.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Built with ZenML · Qdrant · SPECTER · Streamlit | "
    "Data: [ArXiv](https://arxiv.org) via HuggingFace"
)
