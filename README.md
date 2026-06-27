# Document Similarity Engine

Semantic search over the **BBC News Archive** using **Word2Vec** document embeddings.
Type a query in plain English and get back the most *meaning-similar* articles —
not just keyword matches.

Built with: Python · spaCy · Gensim (Word2Vec) · NumPy · FastAPI · Uvicorn.

---

## Architecture

Two pipelines that share one embedding store:

- **Build (offline)** — `python -m src.train`
  `load CSV → clean (spaCy) → train Word2Vec → average word vectors → save to disk`
- **Serve (online)** — `uvicorn app.main:app`
  `query → same cleaning → embed → cosine similarity → rank Top-K → JSON`

The **exact same cleaning function** (`src/preprocess.py`) runs on both sides — that
is what keeps the query and the documents in the same vector space.

---

## Project structure

```
document-similarity-engine/
├── config.py                 # all paths + hyperparameters
├── requirements.txt
├── README.md
├── data/
│   ├── raw/bbc_news.csv               # download from Kaggle (gitignored)
│   └── embeddings/word2vec_vectors.pkl  # generated
├── models/
│   ├── word2vec.model                 # generated
│   └── similarity_index.pkl           # generated (doc metadata)
├── src/
│   ├── preprocess.py         # spaCy cleaning (shared)
│   ├── embed.py              # average word vectors + L2 normalize
│   ├── search.py             # cosine similarity + top-k
│   └── train.py              # the build pipeline
├── app/
│   ├── main.py               # FastAPI app: /similar, /health
│   └── schemas.py            # request/response models
└── frontend/
    └── index.html            # reference search UI
```

---

## Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Download the **BBC News Archive** CSV from Kaggle and place it at
`data/raw/bbc_news.csv`.

## Build the model

```bash
python -m src.train
```

This writes `models/word2vec.model`, `models/similarity_index.pkl`, and
`data/embeddings/word2vec_vectors.pkl`.

## Run the API

```bash
uvicorn app.main:app --reload
```

Interactive docs at <http://127.0.0.1:8000/docs>.
Open `frontend/index.html` in a browser to try the UI.

---

## API contract (for the frontend)

### `POST /similar`

**Request**
```json
{ "query": "stock market interest rate cut", "top_k": 5 }
```

**Response `200`**
```json
{
  "query": "stock market interest rate cut",
  "count": 5,
  "results": [
    {
      "id": 1423,
      "title": "Bank holds rates at 4.75%",
      "category": "business",
      "snippet": "The Bank of England has decided to hold interest rates...",
      "score": 0.8123
    }
  ]
}
```

**Errors**
| Code | Meaning |
|------|---------|
| 400  | Query is empty after cleaning |
| 422  | No query words are in the model vocabulary (full OOV) |
| 503  | Model still loading |

### `GET /health`
```json
{ "status": "ok", "documents": 2225 }
```

---

## Handoff to the fullstack developer

The repo only contains **code**. The trained artifacts are large and gitignored, so
ship them separately:

1. Zip the generated folders: `models/` and `data/embeddings/`.
2. Send that zip alongside the repo link (or attach to a GitHub Release).
3. The dev drops them back into the same paths, runs `uvicorn app.main:app`, and the
   `/similar` contract above is ready to wire into any frontend.
