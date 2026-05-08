# Research Paper Twin 🔬

Find ArXiv papers semantically similar to your research idea or abstract.
Built on the same architecture as the [Twin Celebrity App](https://www.theneuralmaze.com/p/the-power-of-embeddings-twin-celebrity) — swapping face embeddings for scientific paper embeddings.

---

## What it does

Paste a research idea or abstract → the app returns the most conceptually similar papers from a pre-indexed ArXiv corpus, with similarity scores and (optionally) an AI-generated explanation of *why* each paper is relevant.

---

## Architecture

```
OFFLINE (run once):
HuggingFace ArXiv dataset
    → ZenML Step 1: Load 100k papers
    → ZenML Step 2: Filter by category, sample 20k
    → ZenML Step 3: Embed with SPECTER (768-dim vectors)
    → ZenML Step 4: Upsert to Qdrant

ONLINE (every query):
User query text
    → Embed with same SPECTER model
    → Qdrant cosine similarity search
    → Top-K results displayed in Streamlit
    → (Optional) Claude explains why each paper is similar
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd research-paper-twin

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Set up Qdrant

**Option A — Qdrant Cloud (recommended, free tier available):**
1. Go to [cloud.qdrant.io](https://cloud.qdrant.io)
2. Create a free cluster
3. Copy the cluster URL and generate an API key

**Option B — Local Docker:**
```bash
docker run -p 6333:6333 qdrant/qdrant
# URL will be http://localhost:6333, no API key needed
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env with your Qdrant URL, API key, and other settings
```

### 4. Initialise ZenML

```bash
zenml init          # run once per project, creates .zen/ folder
zenml login --local # starts local dashboard at http://localhost:8237
```

### 5. Run the embedding pipeline (once)

```bash
python run_pipeline.py
```

This runs all 4 ZenML steps and populates your Qdrant collection.
**Expected time on CPU: ~15-25 minutes.**

You can watch progress:
- Terminal: tqdm progress bars
- ZenML dashboard: `http://localhost:8237`
- Qdrant dashboard: `http://localhost:6333/dashboard` (local) or Qdrant Cloud UI

### 6. Start the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

Opens at `http://localhost:8501`

---

## Project structure

```
research-paper-twin/
├── steps/
│   ├── load_dataset_step.py   # Step 1: HuggingFace → DataFrame
│   ├── sample_step.py         # Step 2: Filter by category, sample N
│   ├── embed_step.py          # Step 3: SPECTER embeddings
│   └── store_step.py          # Step 4: Upsert to Qdrant
├── pipelines/
│   └── embedding_pipeline.py  # ZenML pipeline: wires steps together
├── app/
│   └── streamlit_app.py       # Query UI + results display
├── utils/
│   └── qdrant_client.py       # Shared Qdrant connection helper
├── run_pipeline.py            # Entry point: runs the pipeline
├── requirements.txt
└── .env.example
```

---

## Configuration (.env)

| Variable | Default | Description |
|---|---|---|
| `QDRANT_URL` | required | Your Qdrant cluster URL |
| `QDRANT_API_KEY` | — | Qdrant API key (leave empty for local) |
| `QDRANT_COLLECTION` | `arxiv_papers` | Name for the vector collection |
| `EMBEDDING_MODEL` | `allenai-specter` | Model for generating embeddings |
| `PAPERS_TO_LOAD` | `100000` | How many papers to fetch from HuggingFace |
| `PAPERS_TO_EMBED` | `20000` | How many papers to embed and store |
| `CATEGORY_FILTER` | `cs.` | ArXiv category prefix filter |
| `ANTHROPIC_API_KEY` | — | Optional, enables AI explanations in app |

---

## Embedding model comparison

| Model | Quality for science | Speed (CPU) | Notes |
|---|---|---|---|
| `allenai-specter` | ⭐⭐⭐⭐⭐ | Moderate | Trained on citation graph, best for scientific text |
| `all-mpnet-base-v2` | ⭐⭐⭐⭐ | Faster | General-purpose, good cross-domain recall |
| `all-MiniLM-L6-v2` | ⭐⭐⭐ | Fastest | Use for prototyping only |

---

## Extending this project

### Add a LangGraph agent layer

Instead of just returning search results, build an agent that:
1. Takes a vague topic description
2. Uses Qdrant search as a tool
3. Synthesizes a summary of the paper cluster found
4. Identifies a potential research gap

This directly extends your existing LangGraph + RAG work.

### Add category filtering in the UI

```python
# In streamlit_app.py, add to sidebar:
category = st.selectbox("Filter by field", ["All", "cs.AI", "cs.LG", "cs.CL", "cs.CV"])

# Then pass a filter to Qdrant search:
results = client.search(
    collection_name=collection,
    query_vector=query_vector,
    query_filter=Filter(
        must=[FieldCondition(key="categories", match=MatchText(text=category))]
    ) if category != "All" else None,
    limit=top_k,
)
```

### Scale up the corpus

Change `PAPERS_TO_EMBED=100000` in `.env` and re-run the pipeline.
ZenML will skip Steps 1-2 (cached) and only re-run Steps 3-4.

---

## Troubleshooting

**"Collection not found" error in app:**
The pipeline hasn't been run yet. Run `python run_pipeline.py` first.

**Results look irrelevant:**
Make sure `EMBEDDING_MODEL` in `.env` is the same value used when running the pipeline. Mismatched models give meaningless similarity scores.

**Embedding step is very slow:**
Normal on CPU for 20k papers (~10-15 min). You can reduce `PAPERS_TO_EMBED=5000` for a quick test run, then scale up.

**ZenML dashboard not opening:**
Run `zenml login --local` in a separate terminal, then open `http://localhost:8237`.
