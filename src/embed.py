"""
embed.py — Generate sentence embeddings from anonymised_prose column.

Uses all-mpnet-base-v2 (768-dim) for strong semantic representation.
Processes both public (train) and private (test) CSVs.
"""

import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

MODEL_NAME = "all-MiniLM-L6-v2"   # 384-dim, ~6x faster on CPU vs mpnet; strong quality
BATCH_SIZE = 128


def load_prose(csv_path: str) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(csv_path)
    texts = df["anonymised_prose"].fillna("").tolist()
    return df, texts


def generate_embeddings(csv_path: str, output_npy: str, model: SentenceTransformer | None = None) -> np.ndarray:
    df, texts = load_prose(csv_path)
    print(f"  Loaded {len(texts)} texts from {csv_path}")

    if model is None:
        print(f"  Loading model: {MODEL_NAME}")
        model = SentenceTransformer(MODEL_NAME)

    print("  Encoding...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )

    np.save(output_npy, embeddings)
    print(f"  Saved embeddings {embeddings.shape} -> {output_npy}")
    return embeddings


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    public_csv  = os.path.join(base, "vcbench_final_public_-_vcbench_final_public.csv")
    private_csv = os.path.join(base, "vcbench_final_private_-_vcbench_final_private.csv")
    public_emb  = os.path.join(base, "data", "public_embeddings.npy")
    private_emb = os.path.join(base, "data", "private_embeddings.npy")

    print("=== Loading embedding model ===")
    model = SentenceTransformer(MODEL_NAME)

    print("\n=== Public (train) embeddings ===")
    generate_embeddings(public_csv, public_emb, model)

    print("\n=== Private (test) embeddings ===")
    generate_embeddings(private_csv, private_emb, model)

    print("\nDone.")
