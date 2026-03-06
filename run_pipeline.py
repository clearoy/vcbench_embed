"""
run_pipeline.py — End-to-end pipeline (LGBM only).

Steps:
  1. Generate embeddings for public + private CSVs
  2. Train LGBM with 5-fold CV, select best F0.5 threshold
  3. Evaluate on private test set → results_test.txt + predictions_private.csv
"""

import os
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "src"))

PUBLIC_EMB  = os.path.join(BASE, "data", "public_embeddings.npy")
PRIVATE_EMB = os.path.join(BASE, "data", "private_embeddings.npy")
MODEL_PATH  = os.path.join(BASE, "models", "lgbm_model.pkl")
CONFIG_PATH = os.path.join(BASE, "models", "config.pkl")


def step_embed():
    print("\n" + "=" * 60)
    print("STEP 1: Generate Embeddings")
    print("=" * 60)
    from sentence_transformers import SentenceTransformer
    import embed as emb_mod

    model       = SentenceTransformer(emb_mod.MODEL_NAME)
    public_csv  = os.path.join(BASE, "vcbench_final_public_-_vcbench_final_public.csv")
    private_csv = os.path.join(BASE, "vcbench_final_private_-_vcbench_final_private.csv")

    print("\n[Public]")
    emb_mod.generate_embeddings(public_csv, PUBLIC_EMB, model)
    print("\n[Private]")
    emb_mod.generate_embeddings(private_csv, PRIVATE_EMB, model)


def step_train():
    print("\n" + "=" * 60)
    print("STEP 2: Train LGBM Classifier")
    print("=" * 60)
    import train as train_mod
    return train_mod.train()


def step_evaluate(threshold):
    print("\n" + "=" * 60)
    print("STEP 3: Evaluate on Private Test Set")
    print("=" * 60)
    import evaluate as eval_mod
    return eval_mod.evaluate(threshold=threshold)


def main():
    t0 = time.time()

    if os.path.exists(PUBLIC_EMB) and os.path.exists(PRIVATE_EMB):
        print("\n[Skip] Embeddings already exist.")
    else:
        step_embed()

    threshold = step_train()
    f05       = step_evaluate(threshold)

    print(f"\n{'=' * 60}")
    print(f"Done in {time.time() - t0:.1f}s")
    print(f"Private Test F0.5: {f05:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
