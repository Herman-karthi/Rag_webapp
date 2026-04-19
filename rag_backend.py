"""
RAG Chatbot Backend — FastAPI
Supports 5 modes: Fast (IVF), Deep (HNSW), Precise (FlatL2), Explorer (Node2Vec), Graph (TF-IDF+GraphRAG)

HOW TO RUN:
    pip install fastapi uvicorn faiss-cpu sentence-transformers groq openai \
                networkx node2vec neo4j scikit-learn spacy python-multipart \
                langchain-community
    python -m spacy download en_core_web_sm
    uvicorn rag_backend:app --reload --port 8000

CORS is enabled for localhost:3000 and localhost:5173 (Vite/React dev servers).
"""

import os, re, json, time, shutil, warnings
from pathlib import Path
from typing import Optional, List

import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# CONFIG  — replace keys with yours or set env vars
# ──────────────────────────────────────────────────────────────
GROQ_API_KEY   = os.getenv("GROQ_API_KEY",   "grok_api_key")
NEO4J_URI      = os.getenv("NEO4J_URI",      "neo4j+s://2a2d9f99.databases.neo4j.io")
NEO4J_USER     = os.getenv("NEO4J_USER",     "2a2d9f99")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "LYdvh2S_yn5iqk9BsrMkL2CM_9Bg6LIbZ0c7bY36jJI")

LLM_MODEL      = "llama-3.1-8b-instant"
EMBED_MODEL    = "all-MiniLM-L6-v2"
CHUNK_SIZE     = 400      # chars per chunk
CHUNK_OVERLAP  = 80
TOP_K          = 5
DATA_DIR       = Path("rag_data")
INDEX_DIR      = DATA_DIR / "indices"
CHUNKS_FILE    = DATA_DIR / "chunks.json"

DATA_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────────────────────
# LAZY IMPORTS (heavy libs loaded only when needed)
# ──────────────────────────────────────────────────────────────
_embed_model   = None
_groq_client   = None
_openai_client = None

def get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer(EMBED_MODEL)
    return _embed_model

def get_groq():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client

def get_openai_groq():
    global _openai_client
    if _openai_client is None:
        import openai
        _openai_client = openai.OpenAI(
            api_key=GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1"
        )
    return _openai_client

# ──────────────────────────────────────────────────────────────
# CHUNKING
# ──────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks."""
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if len(c) > 30]

# ──────────────────────────────────────────────────────────────
# FILE INGESTION  (shared across all modes)
# ──────────────────────────────────────────────────────────────
_current_chunks: List[str] = []
_current_embeddings = None

def load_chunks_from_disk():
    global _current_chunks, _current_embeddings
    if CHUNKS_FILE.exists():
        with open(CHUNKS_FILE) as f:
            _current_chunks = json.load(f)
    return _current_chunks

def ingest_file(content: str):
    """Chunk text, embed, and save indices for all modes."""
    global _current_chunks, _current_embeddings
    import faiss

    chunks = chunk_text(content)
    if not chunks:
        raise ValueError("No usable text found in the uploaded file.")

    model = get_embed_model()
    embeddings = model.encode(chunks, show_progress_bar=False).astype("float32")
    dim = embeddings.shape[1]

    # Save chunks
    with open(CHUNKS_FILE, "w") as f:
        json.dump(chunks, f)

    # ── FlatL2 ──────────────────────────────────────────────
    idx_l2 = faiss.IndexFlatL2(dim)
    idx_l2.add(embeddings)
    faiss.write_index(idx_l2, str(INDEX_DIR / "flat_l2.index"))

    # ── IVF ─────────────────────────────────────────────────
    nlist = min(max(4, len(chunks) // 10), 100)
    quantizer = faiss.IndexFlatL2(dim)
    idx_ivf = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)
    idx_ivf.train(embeddings)
    idx_ivf.add(embeddings)
    faiss.write_index(idx_ivf, str(INDEX_DIR / "ivf.index"))

    # ── HNSW ────────────────────────────────────────────────
    idx_hnsw = faiss.IndexHNSWFlat(dim, 32)
    idx_hnsw.add(embeddings)
    faiss.write_index(idx_hnsw, str(INDEX_DIR / "hnsw.index"))

    # ── TF-IDF sparse matrix ────────────────────────────────
    from sklearn.feature_extraction.text import TfidfVectorizer
    import pickle
    vectorizer = TfidfVectorizer(max_features=30000, ngram_range=(1, 2),
                                  sublinear_tf=True, min_df=1)
    tfidf_matrix = vectorizer.fit_transform(chunks)
    with open(INDEX_DIR / "tfidf.pkl", "wb") as f:
        pickle.dump((vectorizer, tfidf_matrix), f)

    # Save dense embeddings for graph modes
    np.save(str(INDEX_DIR / "embeddings.npy"), embeddings)

    _current_chunks = chunks
    _current_embeddings = embeddings
    return len(chunks)

# ──────────────────────────────────────────────────────────────
# LLM CALL
# ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful, precise question-answering assistant.
Answer ONLY using the provided context passages.
Be concise and direct. Do not mention "context" or "passages" in your answer.
If the answer is not in the context, say so briefly."""

def call_llm(question: str, context_passages: List[str]) -> str:
    context = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(context_passages))
    client = get_groq()
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            max_tokens=512,
            temperature=0.1,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

# ──────────────────────────────────────────────────────────────
# MODE IMPLEMENTATIONS
# ──────────────────────────────────────────────────────────────

def mode_fast(question: str, chunks: List[str]) -> dict:
    """IVF — Inverted File Index. Fast approximate nearest-neighbour search."""
    import faiss
    model = get_embed_model()
    qvec = model.encode([question]).astype("float32")
    idx = faiss.read_index(str(INDEX_DIR / "ivf.index"))
    idx.nprobe = 8
    t0 = time.perf_counter()
    _, ids = idx.search(qvec, k=TOP_K)
    latency_ms = (time.perf_counter() - t0) * 1000
    passages = [chunks[i] for i in ids[0] if i < len(chunks)]
    answer = call_llm(question, passages)
    return {"answer": answer, "latency_ms": round(latency_ms, 2),
            "chunks_used": len(passages), "mode": "fast"}


def mode_deep(question: str, chunks: List[str]) -> dict:
    """HNSW — Hierarchical Navigable Small World graph. High recall, scalable."""
    import faiss
    model = get_embed_model()
    qvec = model.encode([question]).astype("float32")
    idx = faiss.read_index(str(INDEX_DIR / "hnsw.index"))
    t0 = time.perf_counter()
    _, ids = idx.search(qvec, k=TOP_K)
    latency_ms = (time.perf_counter() - t0) * 1000
    passages = [chunks[i] for i in ids[0] if i < len(chunks)]
    answer = call_llm(question, passages)
    return {"answer": answer, "latency_ms": round(latency_ms, 2),
            "chunks_used": len(passages), "mode": "deep"}


def mode_precise(question: str, chunks: List[str]) -> dict:
    """FlatL2 — Exact brute-force L2 search. 100% accurate, exhaustive."""
    import faiss
    model = get_embed_model()
    qvec = model.encode([question]).astype("float32")
    idx = faiss.read_index(str(INDEX_DIR / "flat_l2.index"))
    t0 = time.perf_counter()
    _, ids = idx.search(qvec, k=TOP_K)
    latency_ms = (time.perf_counter() - t0) * 1000
    passages = [chunks[i] for i in ids[0] if i < len(chunks)]
    answer = call_llm(question, passages)
    return {"answer": answer, "latency_ms": round(latency_ms, 2),
            "chunks_used": len(passages), "mode": "precise"}


def mode_explorer(question: str, chunks: List[str]) -> dict:
    """Node2Vec — Graph random-walk embeddings fused with dense search."""
    import networkx as nx
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    import pickle

    model = get_embed_model()
    qvec = model.encode([question]).astype("float32")[0]

    embeddings = np.load(str(INDEX_DIR / "embeddings.npy"))

    # Dense similarity
    dense_scores = embeddings @ qvec
    top_dense = np.argsort(dense_scores)[::-1][:20]

    # Build/load lightweight graph (similarity graph of top nodes)
    cache_path = INDEX_DIR / "node2vec_graph.pkl"
    SIM_THRESH = 0.50

    t0 = time.perf_counter()

    if cache_path.exists():
        with open(cache_path, "rb") as f:
            n2v_emb = pickle.load(f)
    else:
        # Build similarity graph
        try:
            from node2vec import Node2Vec
        except ImportError:
            # Fallback: pure dense search if node2vec not installed
            ids = top_dense[:TOP_K]
            passages = [chunks[i] for i in ids if i < len(chunks)]
            answer = call_llm(question, passages)
            latency_ms = (time.perf_counter() - t0) * 1000
            return {"answer": answer, "latency_ms": round(latency_ms, 2),
                    "chunks_used": len(passages), "mode": "explorer",
                    "note": "node2vec not installed, used dense fallback"}

        G = nx.Graph()
        N = min(len(embeddings), 500)  # cap for speed
        sims = embeddings[:N] @ embeddings[:N].T
        for i in range(N):
            for j in range(i+1, N):
                if sims[i, j] > SIM_THRESH:
                    G.add_edge(i, j, weight=float(sims[i, j]))

        n2v = Node2Vec(G, dimensions=64, walk_length=20, num_walks=100,
                       workers=2, quiet=True)
        m = n2v.fit(window=5, min_count=1)
        n2v_emb = np.zeros((len(embeddings), 64), dtype=np.float32)
        for node in G.nodes():
            try:
                vec = m.wv[str(node)]
                norm = np.linalg.norm(vec)
                n2v_emb[node] = vec / norm if norm > 0 else vec
            except KeyError:
                pass
        with open(cache_path, "wb") as f:
            pickle.dump(n2v_emb, f)

    # Fused search: 60% dense + 40% graph
    centroid = n2v_emb[top_dense].mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm > 0:
        centroid /= norm
    graph_scores = n2v_emb @ centroid

    combined = 0.6 * dense_scores + 0.4 * graph_scores
    ids = np.argsort(combined)[::-1][:TOP_K]
    latency_ms = (time.perf_counter() - t0) * 1000

    passages = [chunks[i] for i in ids if i < len(chunks)]
    answer = call_llm(question, passages)
    return {"answer": answer, "latency_ms": round(latency_ms, 2),
            "chunks_used": len(passages), "mode": "explorer"}


def mode_graph(question: str, chunks: List[str]) -> dict:
    """TF-IDF + Graph RAG — Hybrid: sparse keywords + dense + noun-graph re-ranking."""
    import pickle
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    import networkx as nx

    model = get_embed_model()
    qvec = model.encode([question]).astype("float32")[0]
    embeddings = np.load(str(INDEX_DIR / "embeddings.npy"))

    with open(INDEX_DIR / "tfidf.pkl", "rb") as f:
        vectorizer, tfidf_matrix = pickle.load(f)

    t0 = time.perf_counter()

    # TF-IDF retrieval
    q_tfidf = vectorizer.transform([question])
    tfidf_scores = cos_sim(q_tfidf, tfidf_matrix).flatten()

    # Dense retrieval
    dense_scores = embeddings @ qvec

    # Normalize & fuse (35% TF-IDF, 65% dense)
    def _norm(arr):
        mx = arr.max()
        return arr / mx if mx > 0 else arr

    fused = 0.35 * _norm(tfidf_scores) + 0.65 * _norm(dense_scores)

    # Graph re-ranking: build a small noun-entity graph and boost connected passages
    try:
        # Simple keyword overlap graph boost
        query_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', question.lower()))
        stopwords = {'this','that','what','which','when','where','from','have',
                     'with','about','there','their','they','your','will','been'}
        query_keywords = query_words - stopwords

        boost = np.zeros(len(chunks))
        for i, chunk in enumerate(chunks):
            chunk_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', chunk.lower()))
            overlap = len(query_keywords & chunk_words)
            boost[i] = overlap / max(len(query_keywords), 1)

        final_scores = fused + 0.2 * _norm(boost)
    except Exception:
        final_scores = fused

    ids = np.argsort(final_scores)[::-1][:TOP_K]
    latency_ms = (time.perf_counter() - t0) * 1000

    passages = [chunks[i] for i in ids if i < len(chunks)]
    answer = call_llm(question, passages)
    return {"answer": answer, "latency_ms": round(latency_ms, 2),
            "chunks_used": len(passages), "mode": "graph"}


# ──────────────────────────────────────────────────────────────
# FASTAPI APP
# ──────────────────────────────────────────────────────────────
app = FastAPI(title="RAG Chatbot API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str
    mode: str  # fast | deep | precise | explorer | graph

class QueryResponse(BaseModel):
    answer: str
    mode: str
    latency_ms: float
    chunks_used: int
    note: Optional[str] = None

@app.get("/health")
def health():
    has_data = CHUNKS_FILE.exists()
    return {"status": "ok", "has_data": has_data,
            "chunks": len(_current_chunks) if _current_chunks else 0}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a text file to use as the knowledge base."""
    if not file.filename.endswith((".txt", ".md", ".csv")):
        raise HTTPException(400, "Only .txt, .md, and .csv files are supported.")
    content = (await file.read()).decode("utf-8", errors="ignore")
    if len(content.strip()) < 100:
        raise HTTPException(400, "File is too short or empty.")
    # Clear old node2vec cache since data changed
    cache = INDEX_DIR / "node2vec_graph.pkl"
    if cache.exists():
        cache.unlink()
    n_chunks = ingest_file(content)
    return {"status": "ok", "filename": file.filename, "chunks": n_chunks}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    # Load chunks if not in memory
    chunks = _current_chunks or load_chunks_from_disk()
    if not chunks:
        raise HTTPException(400, "No knowledge base loaded. Please upload a file first.")

    mode = req.mode.lower().strip()
    mode_fn = {
        "fast":    mode_fast,
        "deep":    mode_deep,
        "precise": mode_precise,
        "explorer": mode_explorer,
        "graph":   mode_graph,
    }.get(mode)

    if mode_fn is None:
        raise HTTPException(400, f"Unknown mode: {mode}. Choose from fast/deep/precise/explorer/graph")

    try:
        result = mode_fn(req.question, chunks)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Query failed: {e}")

    return QueryResponse(**result)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
