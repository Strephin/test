"""
Model evaluation -- how good are the similarities, numerically?

Every BBC article carries a category (business, sport, tech, ...). A good
semantic engine should return neighbours from the SAME category. We report:

  1. category purity@k -- across the top-k neighbours, how often they share
     the source document's category.
  2. a nearest-neighbour confusion matrix -- for each document's single
     closest neighbour, which category did it land in? Rows are the true
     category, columns are the neighbour's category. A strong diagonal is good.

This is a RETRIEVAL metric, not a classifier's confusion matrix: there is no
predicted label, only "which category is the most similar document in?".

Run AFTER training:   python -m src.evaluate
"""
import pickle
from collections import defaultdict

import numpy as np

import config
from src.search import cosine_top_k


def main(sample_size: int = 300, k: int = 5, seed: int = 42):
    with open(config.DOC_VECTORS_PATH, "rb") as f:
        doc_vectors = pickle.load(f)
    with open(config.INDEX_PATH, "rb") as f:
        metadata = pickle.load(f)

    categories = [m["category"] for m in metadata]
    labels = sorted(set(categories))
    n = len(metadata)

    rng = np.random.default_rng(seed)
    sample = rng.choice(n, size=min(sample_size, n), replace=False)

    hits, total = 0, 0
    matrix = defaultdict(lambda: defaultdict(int))
    for i in sample:
        results = cosine_top_k(doc_vectors[i], doc_vectors, k=k + 1)
        neighbours = [j for j, _ in results if j != i][:k]
        if not neighbours:
            continue
        matrix[categories[i]][categories[neighbours[0]]] += 1   # top-1 neighbour
        for j in neighbours:                                    # purity over all k
            total += 1
            if categories[j] == categories[i]:
                hits += 1

    purity = hits / total if total else 0.0
    print(f"Evaluated {len(sample)} documents, top-{k} neighbours each.")
    print(f"Category purity@{k}: {purity:.3f}  ({hits}/{total} neighbours matched)")
    print("Higher is better -- ~0.20 would be random for 5 balanced categories.\n")

    print("Nearest-neighbour confusion matrix")
    print("(rows = true category, columns = top-1 neighbour's category)\n")
    lw = max(len(l) for l in labels) + 1
    cw = 10
    print(" " * lw + "".join(f"{l[:4]:>{cw}}" for l in labels))
    for true in labels:
        cells = "".join(f"{matrix[true][pred]:>{cw}}" for pred in labels)
        print(f"{true:<{lw}}{cells}")


if __name__ == "__main__":
    main()
