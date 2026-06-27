"""
Quick data-understanding pass over the BBC News Archive.
Run this right after you place the CSV at data/raw/bbc_news.csv to confirm
the file loads and to see what you are actually working with.

Run from the project root:   python -m src.explore_data
"""
import config
from src.load_data import load_bbc          # reuse the same loader the build uses


def main():
    df = load_bbc(config.RAW_DATA_PATH)

    print(f"Rows (documents): {len(df)}")
    print(f"Columns         : {list(df.columns)}\n")

    print("Documents per category:")
    print(df["category"].value_counts().to_string(), "\n")

    lengths = df["text"].astype(str).str.split().apply(len)
    print("Article length (words):")
    print(f"  min {lengths.min()}  |  mean {lengths.mean():.0f}  |  max {lengths.max()}\n")

    print("Sample document:")
    row = df.iloc[0]
    print(f"  title    : {row.title}")
    print(f"  category : {row.category}")
    print(f"  text     : {str(row.text)[:200]} ...")


if __name__ == "__main__":
    main()
    