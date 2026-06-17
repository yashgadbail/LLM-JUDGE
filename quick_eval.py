import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
import sys
sys.path.append('src')
from dataset import LLMJudgeDataset

# Load data
df = pd.read_csv('data/processed_train.csv')

# Get fold 0 validation split (sampled)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
_, val_idx = list(skf.split(df['text'], df['label']))[0]
val_df = df.iloc[val_idx].reset_index(drop=True)

# Sample 1000 for quick check
val_df = val_df.sample(min(1000, len(val_df)), random_state=42).reset_index(drop=True)
print(f'Fold 0 validation (sampled): {len(val_df)} samples')

# Load model
tokenizer = AutoTokenizer.from_pretrained('models/full_cv/fold_0', use_fast=True)
model = AutoModelForSequenceClassification.from_pretrained('models/full_cv/fold_0')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

# Evaluate
ds = LLMJudgeDataset(val_df, tokenizer, max_length=512)
loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

correct = total = 0
with torch.no_grad():
    for batch in loader:
        preds = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device)).logits.argmax(dim=-1)
        correct += (preds == batch['labels'].to(device)).sum().item()
        total += batch['labels'].size(0)

print(f'Fold 0 Accuracy (sample): {correct/total:.4f}')
