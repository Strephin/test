"""
Functional tests for the Document Similarity Engine.
These confirm the building blocks work and that the error paths behave.
They do NOT need the trained model, so they run fast and in CI.

Run from the project root:   pytest -q
(install pytest once with:   pip install pytest )
"""
import numpy as np

from src.preprocess import clean_text
from src.embed import l2_normalize
from src.search import cosine_top_k


def test_clean_text_drops_stopwords_and_short_tokens():
    tokens = clean_text("The cats are running quickly in a field")
    assert "the" not in tokens          # stopwords removed
    assert all(len(t) > 2 for t in tokens)   # 1-2 char noise removed
    assert len(tokens) > 0


def test_clean_text_empty_input():
    assert clean_text("") == []


def test_l2_normalize_unit_rows():
    mat = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    out = l2_normalize(mat)
    assert np.isclose(np.linalg.norm(out[0]), 1.0)   # 3-4-5 -> unit length
    assert np.isclose(np.linalg.norm(out[1]), 0.0)   # empty row stays zero


def test_cosine_top_k_ranks_correctly():
    docs = l2_normalize(np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.9, 0.1],
    ], dtype=np.float32))
    query = np.array([1.0, 0.0], dtype=np.float32)
    hits = cosine_top_k(query, docs, k=2)
    assert hits[0][0] == 0          # identical doc ranks first
    assert hits[1][0] == 2          # near-parallel doc ranks second


def test_cosine_top_k_handles_zero_query():
    docs = l2_normalize(np.ones((3, 2), dtype=np.float32))
    assert cosine_top_k(np.zeros(2, dtype=np.float32), docs, k=3) == []
