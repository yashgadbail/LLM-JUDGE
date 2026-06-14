# LLM-JUDGE — Hardware-Optimized Pipeline (RTX 4060)

This repository implements a hardware-optimized training and inference pipeline for the Kaggle LLM Classification Finetuning competition, tuned for an RTX 4060 laptop (8GB VRAM, 24GB RAM).

Quick setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

Quick run (EDA & preprocess)

```bash
python src/eda.py --input data/train.csv --out reports/
python src/preprocess.py --input data/train.csv --out data/processed_train.csv
```

Train (single fold test)

```bash
python src/train.py --train_csv data/processed_train.csv --fold 0 --epochs 2 --batch_size 8
```

Inference (single model)

```bash
python src/inference.py --model_dir models/fold_0 --test_csv data/test.csv --out submissions/pred_fold0.csv
```

Ensemble

```bash
python src/ensemble.py --preds submissions/pred_fold0.csv submissions/pred_fold1.csv --out submissions/submission.csv
```

Notes

- Training uses mixed precision (AMP) and gradient checkpointing to fit models on 8GB VRAM.
- Default model: `microsoft/deberta-v3-base`.
- If you have OOMs, reduce `--batch_size` to 4 or `--max_length` to 768.
