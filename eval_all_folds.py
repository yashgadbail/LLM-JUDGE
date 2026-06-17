import pandas as pd
import torch
import time
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
import sys
sys.path.append('src')
from dataset import LLMJudgeDataset

# Load data
print("Loading data...")
df = pd.read_csv('data/processed_train.csv')
print(f'Total samples: {len(df)}')

# Create stratified folds
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_splits = list(skf.split(df['text'], df['label']))

print("\n" + "="*60)
print("FOLD VALIDATION ACCURACIES (sampled: 1000 examples per fold)")
print("="*60)

all_accuracies = []

for fold_idx in range(5):
    print(f'\nFold {fold_idx}...')
    
    # Get validation split
    _, val_idx = fold_splits[fold_idx]
    val_df = df.iloc[val_idx].reset_index(drop=True)
    
    # Sample 1000 for quick check
    val_df = val_df.sample(min(1000, len(val_df)), random_state=42).reset_index(drop=True)
    print(f'  Validation samples: {len(val_df)}')
    
    # Load model and tokenizer
    model_dir = f'models/full_cv/fold_{fold_idx}'
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    except Exception as e:
        print(f'  ERROR loading model: {e}')
        continue
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    # Evaluate
    ds = LLMJudgeDataset(val_df, tokenizer, max_length=512)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    
    t0 = time.time()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            preds = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device)).logits.argmax(dim=-1)
            correct += (preds == batch['labels'].to(device)).sum().item()
            total += batch['labels'].size(0)
    
    accuracy = correct / total
    elapsed = time.time() - t0
    print(f'  Accuracy: {accuracy:.4f} ({elapsed:.1f}s)')
    all_accuracies.append(accuracy)
    
    # Clear GPU memory
    del model, tokenizer
    torch.cuda.empty_cache()

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
for i, acc in enumerate(all_accuracies):
    print(f'Fold {i}: {acc:.4f}')

if all_accuracies:
    import numpy as np
    print(f'Average: {np.mean(all_accuracies):.4f} ± {np.std(all_accuracies):.4f}')
print("="*60)
