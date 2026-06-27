"""
Load the BBC News Archive CSV into a tidy DataFrame.
Kept in its own module so both the data-understanding step (explore_data.py)
and the build pipeline (train.py) reuse the exact same loader.
"""
import pandas as pd


def load_bbc(csv_path) -> pd.DataFrame:
    """Load the BBC News Archive CSV.

    Different Kaggle BBC datasets name their columns differently
    (content/text, title/headline, category/label), so we auto-detect
    them. Returns a tidy frame with: title, category, text.
    """
    df = pd.read_csv(csv_path, sep="\t")
    cols = {c.lower().strip(): c for c in df.columns}

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None

    text_col  = pick("content", "text", "article", "description", "body")
    title_col = pick("title", "headline", "heading")
    cat_col   = pick("category", "label", "topic", "class")

    if text_col is None:
        raise ValueError(
            f"No text column found in {list(df.columns)}. "
            "Expected one of: content, text, article, body."
        )

    df = df.rename(columns={text_col: "text"})
    df["title"]    = df[title_col] if title_col else df["text"].astype(str).str.slice(0, 60)
    df["category"] = df[cat_col] if cat_col else "uncategorized"
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    return df[["title", "category", "text"]]
