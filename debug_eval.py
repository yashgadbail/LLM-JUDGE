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
t0 = time.time()
df = pd.read_csv('data/processed_train.csv')
print(f'Data loaded: {time.time()-t0:.2f}s')

# Get fold 0 validation split
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
_, val_idx = list(skf.split(df['text'], df['label']))[0]
val_df = df.iloc[val_idx].reset_index(drop=True)
print(f'Fold 0 validation: {len(val_df)} samples')

# Load model
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained('models/full_cv/fold_0', use_fast=True)
model = AutoModelForSequenceClassification.from_pretrained('models/full_cv/fold_0')
print(f'Model loaded: {time.time()-t0:.2f}s')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
model.to(device)
model.eval()

# Create dataset
t0 = time.time()
ds = LLMJudgeDataset(val_df, tokenizer, max_length=512)
print(f'Dataset created: {time.time()-t0:.2f}s')

# Create loader (don't iterate yet)
loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
print(f'DataLoader created')

# Test single batch
print('\nGetting first batch...')
t0 = time.time()
batch = next(iter(loader))
print(f'First batch fetched: {time.time()-t0:.2f}s')
print(f'Batch input_ids shape: {batch["input_ids"].shape}')

# Test single inference
print('\nRunning inference on first batch...')
t0 = time.time()
with torch.no_grad():
    preds = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device)).logits.argmax(dim=-1)
inf_time = time.time() - t0
print(f'Single batch inference: {inf_time:.2f}s for {batch["input_ids"].size(0)} samples')
print(f'Estimated total time for all {len(val_df)} samples: {inf_time * (len(val_df) / batch["input_ids"].size(0)):.1f}s')

# Test loop with timing
print('\nRunning full evaluation with timing...')
t0 = time.time()
correct = total = 0
for i, batch in enumerate(loader):
    if i % 100 == 0:
        print(f'  Batch {i}/{len(loader)} at {time.time()-t0:.1f}s')
    
    with torch.no_grad():
        preds = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device)).logits.argmax(dim=-1)
        correct += (preds == batch['labels'].to(device)).sum().item()
        total += batch['labels'].size(0)

print(f'\nTotal time: {time.time()-t0:.1f}s')
print(f'Fold 0 Accuracy: {correct/total:.4f}')
