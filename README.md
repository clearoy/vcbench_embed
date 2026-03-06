# Startup Success Prediction — Pure Embedding Pipeline

Predicts founder success from natural-language profile text using sentence embeddings + LightGBM.

```
anonymised_prose  →  all-MiniLM-L6-v2  →  PCA(150)  →  LightGBM  →  binary prediction
```

## Results

| Split | Threshold | Precision | Recall | F0.5 |
|---|---|---|---|---|
| Validation (OOF, 5-fold) | 0.34 | 0.2506 | 0.2617 | 0.2527 |
| Private Test | 0.34 | 0.2563 | 0.3284 | **0.2680** |

Metric optimised: **F0.5** (weights precision 2× over recall).

## Project Structure

```
vcbench_embed/
├── src/
│   ├── embed.py       # Generate sentence embeddings from prose text
│   ├── train.py       # 5-fold CV training + threshold tuning
│   └── evaluate.py    # Evaluate on private test set, save per-row CSV
├── data/              # Generated .npy embedding files (gitignored)
├── models/            # Saved model + PCA + config (gitignored)
├── run_pipeline.py    # End-to-end orchestrator
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Run the full pipeline

```bash
python run_pipeline.py
```

This runs all three steps in order, skipping embedding generation if `.npy` files already exist.

### Run steps individually

```bash
# Step 1 — generate embeddings (public + private)
python src/embed.py

# Step 2 — train LGBM with 5-fold CV, select threshold
python src/train.py

# Step 3 — evaluate on private test set
python src/evaluate.py
```

## Output Files

| File | Description |
|---|---|
| `results_val.txt` | OOF validation metrics (F0.5, precision, recall) |
| `results_test.txt` | Private test metrics |
| `predictions_private.csv` | Per-row: `founder_uuid, label_true, prob_success, threshold, predict_success` |

## Design Choices

| Choice | Rationale |
|---|---|
| `all-MiniLM-L6-v2` | 384-dim, ~6× faster than mpnet on CPU, strong quality |
| `PCA(150)` | Reduces 384→150 dims; retains 96.3% variance; cuts LGBM overfitting |
| `class_weight="balanced"` | Handles 9:1 class imbalance (405 success / 4095 failure) |
| Threshold sweep (0.05–0.95) | Default 0.5 threshold is wrong for F0.5; CV sweep finds optimal |
| OOF threshold selection | Picks whichever of OOF-global vs per-fold-median gives higher OOF F0.5 |

## Data Format

Expected columns in input CSVs:

| Column | Description |
|---|---|
| `founder_uuid` | Unique founder ID |
| `success` | Label (1 = success, 0 = failure) |
| `anonymised_prose` | Natural-language founder profile (used for embedding) |
