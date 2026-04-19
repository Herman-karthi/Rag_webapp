# RAG Chatbot — Setup & Run Guide

## What's in this package

| File | Purpose |
|------|---------|
| `rag_backend.py` | Python FastAPI server — all 5 RAG modes |
| `rag_chatbot.html` | Beautiful frontend — open in any browser |
| `requirements.txt` | Python dependencies |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Set your API keys (optional — defaults in code)

```bash
export GROQ_API_KEY="your_key"
export NEO4J_URI="neo4j+s://..."
export NEO4J_USER="..."
export NEO4J_PASSWORD="..."
```

### 3. Start the backend

```bash
uvicorn rag_backend:app --reload --port 8000
```

### 4. Open the frontend

Open `rag_chatbot.html` in your browser (just double-click it).

---

## The 5 Modes

| Mode | Algorithm | Best for |
|------|-----------|---------|
| **Fast** | IVF (Inverted File Index) | Quick answers, large datasets |
| **Deep** | HNSW (Hierarchical Navigable Small World) | High recall, balanced speed |
| **Precise** | FlatL2 (Exact brute-force) | Maximum accuracy, smaller files |
| **Explorer** | Node2Vec (Random-walk graph embeddings) | Discovering hidden connections |
| **Graph** | TF-IDF + Graph RAG | Keyword + semantic hybrid search |

---

## How to Use

1. Open the app in your browser
2. Upload a `.txt`, `.md`, or `.csv` file using the sidebar upload zone
3. Select a retrieval mode from the left panel
4. Type your question and press Enter
5. Switch modes anytime — the same file stays loaded

**The uploaded file persists until you upload a new one.** If you restart the backend, previously indexed chunks are reloaded automatically from disk.

---

## File Support

- `.txt` — Plain text files
- `.md` — Markdown documents  
- `.csv` — CSV files (treated as text)

Files are split into overlapping chunks of ~400 characters for retrieval.

---

## Node2Vec note

The Explorer mode builds a similarity graph on first run (cached as `rag_data/indices/node2vec_graph.pkl`). This may take 30–60 seconds for large files. Subsequent queries are instant from cache. Uploading a new file clears the cache.

---

## Dependencies

```
fastapi
uvicorn
faiss-cpu
sentence-transformers
groq
openai
networkx
node2vec
neo4j
scikit-learn
spacy
python-multipart
numpy
```
