import argparse
import os
import sys
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader

# Ensure project root is on sys.path so local modules can be imported when running from scripts/
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
src_dir = os.path.join(root, 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from dataset import LLMJudgeDataset

parser = argparse.ArgumentParser()
parser.add_argument('--train_csv', default='data/processed_train.csv')
parser.add_argument('--models_dir', default='models/full_cv')
parser.add_argument('--max_length', type=int, default=512)
parser.add_argument('--batch_size', type=int, default=16)
args = parser.parse_args()

print('Loading dataset...', args.train_csv)
df = pd.read_csv(args.train_csv)
X = df['text']
y = df['label']
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_indices = list(skf.split(X,y))

completed = sorted([d for d in os.listdir(args.models_dir) if d.startswith('fold_')])
print('Found completed model dirs:', completed)

for d in completed:
    fold_idx = int(d.split('_')[-1])
    _, val_idx = fold_indices[fold_idx]
    val_df = df.iloc[val_idx].reset_index(drop=True)

    model_dir = os.path.join(args.models_dir, d)
    print('\nEvaluating', model_dir, 'on its validation split (len=', len(val_df),')')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    ds = LLMJudgeDataset(val_df, tokenizer, max_length=args.max_length)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    acc = correct / total if total>0 else 0.0
    print(f'Fold {fold_idx} val accuracy: {acc:.4f} ({correct}/{total})')
