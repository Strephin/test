import numpy as np
from src.embed import l2_normalize
from src.search import cosine_top_k

docs = l2_normalize(np.array([[1.0, 0.0],
                              [0.0, 1.0],
                              [0.9, 0.1]]))
query = np.array([1.0, 0.0])

print("Unit length:", np.linalg.norm(docs[0]))
print("Top-2 matches:", cosine_top_k(query, docs, k=2))