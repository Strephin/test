"""
BUILD PIPELINE (offline).  Run this once, or whenever the data changes.

    load data  ->  clean (spaCy)  ->  train Word2Vec  ->  average vectors  ->  save artifacts

Run from the project root with:   python -m src.train
"""
import pickle

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

import config
from src.preprocess import clean_corpus
from src.embed import document_vector, l2_normalize
from src.load_data import load_bbc


def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5  Loading data ...")
    df = load_bbc(config.RAW_DATA_PATH)
    print(f"     -> {len(df)} documents loaded")

    print("2/5  Cleaning with spaCy ...")
    tokenized_docs = clean_corpus(df["text"].tolist())

    print("3/5  Training Word2Vec ...")
    model = Word2Vec(
        sentences=tokenized_docs,
        vector_size=config.VECTOR_SIZE,
        window=config.WINDOW,
        min_count=config.MIN_COUNT,
        workers=config.WORKERS,
        sg=config.SG,
        epochs=config.EPOCHS,
    )
    model.save(str(config.W2V_MODEL_PATH))
    print(f"     -> vocabulary size: {len(model.wv)}")

    print("4/5  Building & normalizing document vectors ...")
    doc_vectors = np.vstack([document_vector(toks, model) for toks in tokenized_docs])
    doc_vectors = l2_normalize(doc_vectors)
    with open(config.DOC_VECTORS_PATH, "wb") as f:
        pickle.dump(doc_vectors.astype(np.float32), f)

    print("5/5  Saving metadata index ...")
    metadata = [
        {
            "id": int(i),
            "title": str(row.title),
            "category": str(row.category),
            "snippet": str(row.text)[:240],
        }
        for i, row in df.iterrows()
    ]
    with open(config.INDEX_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("\nDone. Artifacts written:")
    print(f"  - {config.W2V_MODEL_PATH}")
    print(f"  - {config.DOC_VECTORS_PATH}")
    print(f"  - {config.INDEX_PATH}")


if __name__ == "__main__":
    main()
