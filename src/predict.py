"""
Interactive manual test for the Document Similarity Engine.
Type a sentence and see the most similar BBC articles, ranked by meaning.

Uses the SAME cleaning, embedding and ranking as the build and the API,
so results match what /similar returns.

Run AFTER training:   python -m src.predict
"""
import pickle

from gensim.models import Word2Vec

import config
from src.preprocess import clean_text
from src.embed import document_vector
from src.search import cosine_top_k


def main(top_k: int = 5):
    print("Loading model and document vectors ...")
    model = Word2Vec.load(str(config.W2V_MODEL_PATH))
    with open(config.DOC_VECTORS_PATH, "rb") as f:
        doc_vectors = pickle.load(f)
    with open(config.INDEX_PATH, "rb") as f:
        metadata = pickle.load(f)
    print(f"Ready. {len(metadata)} documents loaded.\n")

    print("Type a sentence to search (or 'quit' to exit).")
    while True:
        query = input("\nQuery: ").strip()
        if query.lower() in {"quit", "exit", "q", ""}:
            print("Bye.")
            break

        tokens = clean_text(query)                       # same cleaning as training
        if not tokens:
            print("  No usable words after cleaning - try something longer.")
            continue

        q_vec = document_vector(tokens, model)
        hits = cosine_top_k(q_vec, doc_vectors, k=top_k)
        if not hits:
            print("  None of those words are in the model vocabulary.")
            continue

        print(f"\nTop {len(hits)} matches:")
        for rank, (i, score) in enumerate(hits, 1):
            m = metadata[i]
            print(f"  {rank}. [{score:.3f}] ({m['category']}) {m['title']}")
            print(f"       {m['snippet'][:120]}...")


if __name__ == "__main__":
    main()