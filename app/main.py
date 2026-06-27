"""
SERVE PIPELINE (online).  One request at a time:

  user query -> clean (same as training) -> embed -> cosine similarity
             -> rank top-k -> JSON response

Run from the project root with:   uvicorn app.main:app --reload
Interactive docs:                 http://127.0.0.1:8000/docs
"""
import pickle
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from gensim.models import Word2Vec

import config
from src.preprocess import clean_text
from src.embed import document_vector
from src.search import cosine_top_k
from app.schemas import SearchRequest, SearchResponse, SearchResult

# Artifacts are loaded ONCE at startup and kept in memory.
STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- startup: load everything the API needs ----
    STATE["model"] = Word2Vec.load(str(config.W2V_MODEL_PATH))
    with open(config.DOC_VECTORS_PATH, "rb") as f:
        STATE["doc_vectors"] = pickle.load(f)
    with open(config.INDEX_PATH, "rb") as f:
        STATE["metadata"] = pickle.load(f)
    print(f"Loaded model + {len(STATE['metadata'])} document vectors.")
    yield
    # ---- shutdown ----
    STATE.clear()


app = FastAPI(title="Document Similarity Engine", version="1.0.0", lifespan=lifespan)

# Let the frontend call the API during development (lock this down in prod).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    ready = "model" in STATE
    return {
        "status": "ok" if ready else "loading",
        "documents": len(STATE.get("metadata", [])),
    }


@app.post("/similar", response_model=SearchResponse)
def similar(req: SearchRequest):
    if "model" not in STATE:
        raise HTTPException(503, "Model is still loading, try again in a moment.")

    tokens = clean_text(req.query)                      # SAME cleaning as training
    if not tokens:
        raise HTTPException(400, "Query has no usable words after cleaning.")

    q_vec = document_vector(tokens, STATE["model"])
    hits = cosine_top_k(q_vec, STATE["doc_vectors"], k=req.top_k)
    if not hits:
        raise HTTPException(422, "None of the query words are in the model vocabulary.")

    meta = STATE["metadata"]
    results = [
        SearchResult(
            id=meta[i]["id"],
            title=meta[i]["title"],
            category=meta[i]["category"],
            snippet=meta[i]["snippet"],
            score=round(score, 4),
        )
        for i, score in hits
    ]
    return SearchResponse(query=req.query, count=len(results), results=results)
