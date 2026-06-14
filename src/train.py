import argparse
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW, get_cosine_schedule_with_warmup
from dataset import LLMJudgeDataset
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm


def train_fold(train_df, val_df, args, fold_idx=0):
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_ds = LLMJudgeDataset(train_df, tokenizer, max_length=args.max_length)
    val_ds = LLMJudgeDataset(val_df, tokenizer, max_length=args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3)
    model.gradient_checkpointing_enable()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=total_steps)

    scaler = torch.cuda.amp.GradScaler()

    best_val_loss = 1e9
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f'Fold {fold_idx} Epoch {epoch}')
        for batch in pbar:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            with torch.cuda.amp.autocast():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            pbar.set_postfix({'loss': loss.item()})

        # validation
        model.eval()
        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                with torch.cuda.amp.autocast():
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                total_loss += loss.item() * input_ids.size(0)
                n += input_ids.size(0)
        val_loss = total_loss / n
        print(f'Fold {fold_idx} Epoch {epoch} val_loss {val_loss}')
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            out_dir = os.path.join(args.output_dir, f'fold_{fold_idx}')
            os.makedirs(out_dir, exist_ok=True)
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
    return best_val_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv', required=True)
    parser.add_argument('--model_name', default='microsoft/deberta-v3-base')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--max_length', type=int, default=1024)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--output_dir', default='models')
    args = parser.parse_args()

    df = pd.read_csv(args.train_csv)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)

    X = df['text']
    y = df['label']

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        print(f'Starting fold {fold_idx} with {len(train_df)} train and {len(val_df)} val')
        train_fold(train_df, val_df, args, fold_idx=fold_idx)

if __name__ == '__main__':
    main()
