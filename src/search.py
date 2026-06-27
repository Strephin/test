"""
Cosine similarity + Top-K ranking.

Because we already L2-normalized every document vector at build time,
cosine similarity reduces to a single dot product between the (normalized)
query vector and the document matrix. For the BBC dataset (~2,225 docs)
this brute-force search is effectively instant — no ANN index needed.
"""
import numpy as np


def cosine_top_k(query_vec: np.ndarray, doc_matrix_norm: np.ndarray, k: int = 5):
    """Return the top-k most similar documents.

    Args:
        query_vec        : raw (un-normalized) query vector, shape (D,)
        doc_matrix_norm  : L2-normalized document matrix, shape (N, D)
        k                : how many results to return
    Returns:
        list of (doc_index, score) tuples, sorted by score descending.
        Empty list if the query vector is all zeros (full OOV query).
    """
    q = np.asarray(query_vec, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return []
    q = q / q_norm

    scores = doc_matrix_norm @ q                      # (N,) cosine similarities
    k = min(k, scores.shape[0])
    top_idx = np.argpartition(-scores, k - 1)[:k]      # fast top-k (unsorted)
    top_idx = top_idx[np.argsort(-scores[top_idx])]    # sort those k by score
    return [(int(i), float(scores[i])) for i in top_idx]