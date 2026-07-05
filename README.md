# CBSOTProject2_Ai_research_paper_intelligence_system
# 🔍 ML-ArXiv Semantic Search Engine

A semantic search engine that lets you query over 15,000+ Machine Learning research papers using natural language — powered by sentence embeddings, FAISS vector search, AI-generated summaries, and automatic keyword extraction.

Instead of matching keywords, this engine understands the *meaning* of your query and retrieves the most conceptually similar papers, then summarizes and extracts key phrases from the results.

---

## ✨ Features

- **Semantic Search** — Find papers by meaning, not just exact keyword matches
- **Fast Vector Retrieval** — FAISS-powered similarity search across thousands of papers in milliseconds
- **AI Summarization** — Auto-generates short, readable summaries of paper abstracts using a BART model
- **Keyword Extraction** — Pulls out key phrases/topics from papers using KeyBERT
- **Cached Embeddings** — Embeddings and the FAISS index are saved to disk so they're computed once, not on every run

---

## 🗂️ Dataset

This project uses the **[ML-ArXiv-Papers](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers)** dataset from Hugging Face — a collection of Machine Learning research paper titles and abstracts scraped from arXiv.

From the full dataset, the first 50,000 rows are used, keeping only the `title` and `abstract` columns.

---

## 🏗️ How It Works (Pipeline)

```
1. Load dataset (Hugging Face)
        │
2. Clean data → combine title + abstract into `paper_text`
        │
3. Generate embeddings (SentenceTransformer: all-MiniLM-L6-v2 → 384-dim vectors)
        │
4. Normalize embeddings (L2) + build a FAISS index (Inner Product ≈ Cosine Similarity)
        │
5. Encode user query → normalize → search FAISS index → get top-k matches
        │
6. Summarize matched abstracts (BART: distilbart-cnn-12-6)
        │
7. Extract keywords from matched papers (KeyBERT)
```

---

## 🛠️ Tech Stack

| Component            | Tool / Library                                      |
|-----------------------|-----------------------------------------------------|
| Data loading           | `datasets` (Hugging Face)                          |
| Data handling          | `pandas`, `numpy`                                   |
| Embeddings             | `sentence-transformers` (`all-MiniLM-L6-v2`)        |
| Similarity search      | `faiss` (Flat Index, Inner Product)                 |
| Summarization          | `transformers` (`sshleifer/distilbart-cnn-12-6`)    |
| Keyword extraction     | `keybert`                                           |
| Similarity metric      | `scikit-learn` (`cosine_similarity`, used in EDA)   |

---

## 📁 Project Structure

```
├── data/
│   ├── cleaned_arxiv_papers.csv      # Cleaned dataset (title + abstract + paper_text)
│   ├── arxiv_embeddings.npy          # Cached sentence embeddings (384-dim)
│   └── paper_faiss.index             # Saved FAISS index
│
├── notebooks/
│   ├── EDA.ipynb                     # Data loading, cleaning & embedding generation
│   └── Search_Engine.ipynb           # FAISS indexing, search, summarization & keywords
│
├── dataset.md                        # Link to the source dataset
└── README.md
```

> **Note:** Paths in the notebooks (e.g. `../data/...`) assume the notebooks live inside a `notebooks/` folder, one level below the project root — adjust paths if your folder layout differs.

---

## ⚙️ Setup

**1. Clone the repo and install dependencies:**

```bash
pip install datasets pandas numpy sentence-transformers scikit-learn faiss-cpu transformers keybert
```

**2. Run the notebooks in order:**

- **`EDA.ipynb`** — Downloads the dataset, cleans the text, generates embeddings with `all-MiniLM-L6-v2`, and caches both the cleaned data (`cleaned_arxiv_papers.csv`) and embeddings (`arxiv_embeddings.npy`) to the `data/` folder.
- **`Search_Engine.ipynb`** — Loads the cached data/embeddings, builds (or loads) a FAISS index, and runs semantic search, summarization, and keyword extraction.

---

## 🚀 Usage

Once the index is built, search the paper database with a single function call:

```python
search_paper("deep learning for medical image analysis", k=5)
```

This prints the top-k most similar papers with their similarity scores, titles, and abstract previews.

For results with auto-generated AI summaries:

```python
search_and_summarize("deep learning in medical science", k=5)
```

This returns the top-k papers along with a short BART-generated summary of each abstract.

For extracting key topics/phrases from a specific paper:

```python
keywords = kw_model.extract_keywords(
    text,
    keyphrase_ngram_range=(1, 3),
    stop_words=None
)
```

Using `keyphrase_ngram_range=(1, 3)` allows multi-word phrases (like "deep learning") to be captured together, rather than split into single words.

---

## 💡 Key Design Decisions

- **`all-MiniLM-L6-v2`** was chosen as the embedding model for its strong balance of speed and semantic quality (384-dimensional vectors).
- **L2 normalization + FAISS Inner Product (`IndexFlatIP`)** is used instead of a raw L2/Euclidean index, since normalized inner product is mathematically equivalent to cosine similarity — and much faster inside FAISS.
- **Embeddings and the FAISS index are cached to disk** so re-running the notebook doesn't require re-encoding ~15,000+ papers every time (encoding the full dataset takes a while, so this is a big time saver).
- **`distilbart-cnn-12-6`** is used for summarization instead of a larger BART variant to keep the model lightweight (~300MB vs ~1.6GB) while still producing good quality summaries.

---

## 🔮 Possible Future Improvements

- Wrap the search function in a simple API (FastAPI/Flask) or web UI (Streamlit)
- Add filtering by publication year or category, if available in the dataset
- Experiment with an approximate FAISS index (e.g. `IndexIVFFlat`) for larger-scale datasets
- Add re-ranking of results using a cross-encoder for higher precision
