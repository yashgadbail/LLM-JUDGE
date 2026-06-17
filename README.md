# LLM-JUDGE — Hardware-Optimized Pipeline (RTX 4060)

This repository implements a hardware-optimized training and inference pipeline for the Kaggle LLM Classification Finetuning competition, tuned for RTX 4060 laptops (8GB VRAM, 24GB RAM).

## Table of Contents

1. [Setup](#setup)
2. [Data Preparation](#data-preparation)
3. [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
4. [Preprocessing](#preprocessing)
5. [Training](#training)
6. [Inference](#inference)
7. [Ensemble](#ensemble)
8. [Submission](#submission)
9. [Troubleshooting](#troubleshooting)

---

## Setup

### 1. Create Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell
# or
.venv\Scripts\activate.bat   # Windows Command Prompt
```

### 2. Install Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

**GPU Support (CUDA 11.8):**
If using GPU, install PyTorch with CUDA support:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Verify GPU availability:

```powershell
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## Data Preparation

Ensure the following CSV files are in the `data/` directory:

- `train.csv` — Training data with columns: `text`, `label` (0, 1, or 2)
- `test.csv` — Test data with column: `text`
- `sample_submission.csv` — Submission template with column: `id`, `label`

---

## Exploratory Data Analysis (EDA)

Analyze dataset statistics, class distribution, and text length:

```powershell
python src/eda.py --input data/train.csv --out reports/ --chunksize 500
```

**Output:**
- `reports/dataset_stats.json` — Dataset statistics
- `reports/class_distribution.png` — Class distribution histogram
- `reports/text_length_distribution.png` — Text length histogram

---

## Preprocessing

Format prompts/responses, truncate texts, and balance classes:

```powershell
python src/preprocess.py --input data/train.csv --out data/processed_train.csv --max_length 1024 --augment
```

**Options:**
- `--max_length` — Max token length (default: 1024)
- `--augment` — Enable response swapping for augmentation
- `--out` — Output path (default: `data/processed_train.csv`)

**Output:**
- `data/processed_train.csv` — Preprocessed training data

---

## Training

Train a DeBERTa model with stratified k-fold cross-validation:

### Single-Fold Test (Quick Smoke Test)

```powershell
python src/train.py `
  --train_csv data/processed_train.csv `
  --folds 1 `
  --epochs 1 `
  --batch_size 2 `
  --output_dir models/test_fold `
  --max_length 512
```

### Full Multi-Fold Training

```powershell
python src/train.py `
  --train_csv data/processed_train.csv `
  --model_name microsoft/deberta-v3-base `
  --folds 5 `
  --epochs 2 `
  --batch_size 8 `
  --lr 5e-6 `
  --weight_decay 0.01 `
  --max_length 1024 `
  --output_dir models/ `
  --gradient_checkpointing `
  --clip_norm 0.5 `
  --warmup_ratio 0.1
```

**Training Parameters:**
- `--folds` — Number of cross-validation folds (default: 5)
- `--epochs` — Training epochs per fold (default: 2)
- `--batch_size` — Batch size (default: 8; reduce to 4 if OOM)
- `--lr` — Learning rate (default: 5e-6)
- `--weight_decay` — L2 regularization (default: 0.01)
- `--max_length` — Max token length (default: 1024)
- `--gradient_checkpointing` — Enable gradient checkpointing (saves memory)
- `--use_amp` — Enable mixed precision (AMP) training
- `--clip_norm` — Gradient clipping norm (default: 0.5)
- `--warmup_ratio` — Warmup ratio for scheduler (default: 0.1)

**Output:**
- `models/fold_0/`, `models/fold_1/`, ... — Trained model checkpoints and tokenizers

---

## Inference

Generate predictions on test data using trained models:

### Single Model Inference

```powershell
python src/inference.py `
  --model_dir models/fold_0 `
  --test_csv data/test.csv `
  --output_csv predictions_fold_0.csv `
  --batch_size 16 `
  --max_length 1024
```

### Multi-Model Inference (All Folds)

```powershell
for ($i = 0; $i -lt 5; $i++) {
  python src/inference.py `
    --model_dir models/fold_$i `
    --test_csv data/test.csv `
    --output_csv predictions_fold_$i.csv
}
```

**Options:**
- `--model_dir` — Path to trained model directory
- `--test_csv` — Test data CSV path
- `--output_csv` — Output prediction CSV
- `--batch_size` — Inference batch size (default: 16)
- `--max_length` — Max token length (default: 1024)

**Output:**
- `predictions_fold_0.csv`, `predictions_fold_1.csv`, etc. — Per-fold predictions

---

## Ensemble

Combine predictions from multiple folds using averaging:

```powershell
python src/ensemble.py `
  --pred_csvs predictions_fold_0.csv predictions_fold_1.csv predictions_fold_2.csv predictions_fold_3.csv predictions_fold_4.csv `
  --output_csv ensemble_submission.csv `
  --method average
```

**Options:**
- `--pred_csvs` — Space-separated list of prediction CSVs
- `--output_csv` — Output ensemble CSV
- `--method` — Ensemble method: `average`, `weighted_average`, `voting` (default: `average`)

**Output:**
- `ensemble_submission.csv` — Final ensemble predictions

---

## Submission

Format the final ensemble predictions as a submission:

```powershell
python -c "
import pandas as pd
preds = pd.read_csv('ensemble_submission.csv')
preds.to_csv('submission.csv', index=False)
print('Submission ready:', preds.shape)
"
```

Upload `submission.csv` to Kaggle.

---

## Troubleshooting

### Out-of-Memory (OOM) Errors

If training fails with OOM:

1. Reduce batch size:
   ```powershell
   --batch_size 4
   ```

2. Reduce max sequence length:
   ```powershell
   --max_length 768
   ```

3. Enable gradient checkpointing:
   ```powershell
   --gradient_checkpointing
   ```

4. Switch to a smaller model:
   ```powershell
   --model_name microsoft/deberta-v3-small
   ```

### NaN Loss During Training

- Ensure model is in float32 (not fp16).
- Lower learning rate: `--lr 1e-6`
- Enable gradient clipping: `--clip_norm 0.5`
- Disable AMP: do not use `--use_amp`

### Slow Training

- Increase batch size (if memory allows): `--batch_size 16`
- Reduce max sequence length: `--max_length 768`
- Disable gradient checkpointing: remove `--gradient_checkpointing`

### Model Download Failures

Set HuggingFace token for higher rate limits:

```powershell
$env:HF_TOKEN = "your_token_here"
```

---

## Model Architecture

- **Base Model:** `microsoft/deberta-v3-base` (12 layers, 384M params)
- **Task:** 3-class classification (labels 0, 1, 2)
- **Training:** Stratified k-fold CV with cosine annealing scheduler
- **Optimization:** AdamW with weight decay and gradient clipping
- **Data Augmentation:** Response swapping for class balance

---

## Notes

- Training uses float32 precision on GPU for stability.
- Gradient checkpointing reduces memory at slight compute cost.
- Default configuration fits RTX 4060 (8GB VRAM).
- For CPU-only training, use `--batch_size 2` and `--epochs 1` for smoke tests.
- Ensemble typically improves validation accuracy by 1–2% over single models.


You're right to question it. **46.94% is modest**, but let me give you context:

**Why it might be okay:**
- **Random baseline: 33.33%** (1 out of 3 classes)
- **Your model: 46.94%** = **+13.6 percentage points above random** (~41% improvement)
- Consistent across all 5 folds (low variance = good generalization)
- This is a **challenging task** - judging which LLM response is "better" is subjective

**Why it might not be okay:**
- Top competitors likely have 60%+ accuracy on this task
- With only RTX 4060 (8GB VRAM), you're limited to:
  - Smaller models (DeBERTa-base vs larger variants)
  - Smaller batch sizes (4-8 vs 32-64)
  - Fewer epochs (2 vs 5-10)
  - Shorter sequences (512 vs 1024)

**Ways to improve (if you had more compute):**

1. **Larger model**: DeBERTa-v3-large (+300M params vs base) = ~3-5% boost
2. **More epochs**: Train 5+ epochs instead of 2 = ~3-5% boost
3. **Longer sequences**: 1024 tokens instead of 512 = ~2-3% boost
4. **Better preprocessing**: Better prompt/response formatting
5. **Hyperparameter tuning**: Different LR, batch size, warmup

**For now:**
Your **ensemble predictions** (averaging 5 folds) will likely perform **better than individual fold accuracy**. The leaderboard score is what matters - you won't know if 46.94% is competitive until you submit.
