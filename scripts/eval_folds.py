import pandas as pd
import torch
import numpy as np
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
import sys
sys.path.append('src')
from dataset import LLMJudgeDataset


def evaluate_fold(fold_idx, train_df, models_dir='models/full_cv', batch_size=16, max_length=512):
    """Evaluate a single fold"""
    # Get validation indices for this fold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_splits = list(skf.split(train_df['text'], train_df['label']))
    _, val_idx = fold_splits[fold_idx]
    val_df = train_df.iloc[val_idx].reset_index(drop=True)
    
    # Load model and tokenizer
    model_dir = f'{models_dir}/fold_{fold_idx}'
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    # Create dataset and loader
    ds = LLMJudgeDataset(val_df, tokenizer, max_length=max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Evaluate
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1)
            
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = correct / total
    return accuracy, all_preds, all_labels


def main():
    # Load processed training data
    train_df = pd.read_csv('data/processed_train.csv')
    print(f'Loaded {len(train_df)} training samples')
    
    all_fold_preds = []
    all_fold_labels = []
    
    print('\n' + '='*50)
    print('FOLD VALIDATION ACCURACIES')
    print('='*50)
    
    accuracies = []
    for fold_idx in range(5):
        print(f'\nEvaluating Fold {fold_idx}...', end=' ')
        acc, preds, labels = evaluate_fold(fold_idx, train_df)
        accuracies.append(acc)
        print(f'Accuracy: {acc:.4f}')
        all_fold_preds.append(preds)
        all_fold_labels.append(labels)
    
    print('\n' + '='*50)
    print('SUMMARY')
    print('='*50)
    for i, acc in enumerate(accuracies):
        print(f'Fold {i}: {acc:.4f}')
    print(f'Average: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}')
    print('='*50)


if __name__ == '__main__':
    main()
