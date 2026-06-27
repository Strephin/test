"""
Central configuration for the Document Similarity Engine.
Every path and hyperparameter lives here so the build pipeline (train.py)
and the serve pipeline (app/main.py) always agree.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ----- Data paths -----
RAW_DATA_PATH   = BASE_DIR / "data" / "raw" / "bbc-news-data.csv"     # downloaded from Kaggle
EMBEDDINGS_DIR  = BASE_DIR / "data" / "embeddings"
DOC_VECTORS_PATH = EMBEDDINGS_DIR / "word2vec_vectors.pkl"       # one vector per document

# ----- Model paths -----
MODELS_DIR     = BASE_DIR / "models"
W2V_MODEL_PATH = MODELS_DIR / "word2vec.model"                  # trained Word2Vec model
INDEX_PATH     = MODELS_DIR / "similarity_index.pkl"            # doc metadata (id/title/category/snippet)

# ----- Word2Vec hyperparameters -----
VECTOR_SIZE = 200    # dimensions of each word embedding
WINDOW      = 5      # context window size
MIN_COUNT   = 3      # ignore words that appear fewer than 3 times
WORKERS     = 4      # CPU cores for training
SG          = 1      # 1 = Skip-gram, 0 = CBOW
EPOCHS      = 30     # training passes over the corpus

# ----- Search defaults -----
DEFAULT_TOP_K = 5
