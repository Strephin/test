"""
Turn a list of clean tokens into a single dense vector by AVERAGING the
Word2Vec vectors of the words we know. This is the "Average Word Vectors"
step in the architecture — one vector per document.
"""
import numpy as np


def document_vector(tokens, model) -> np.ndarray:
    """Average the Word2Vec vectors of in-vocabulary tokens.

    Out-of-vocabulary (OOV) words — words the model never saw during
    training — are simply skipped. If NONE of the tokens are known we
    return a zero vector (the caller decides what to do with that)."""
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    if not vecs:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization. After this, cosine similarity is just a
    dot product, which makes search a single fast matrix multiply."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9          # avoid divide-by-zero on empty docs
    return matrix / norms
