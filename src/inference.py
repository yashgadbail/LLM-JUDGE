import argparse
import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from dataset import LLMJudgeDataset
from torch.utils.data import DataLoader
import numpy as np


def predict(model_dir, test_csv, out_csv, batch_size=8, max_length=1024):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    test_df = pd.read_csv(test_csv)
    # build 'text' column using formatting assuming test has prompt/response_a/response_b
    if 'text' not in test_df.columns:
        def make_text(row):
            return '[PROMPT]\n\n' + str(row.get('prompt','')) + '\n\n[RESPONSE_A]\n\n' + str(row.get('response_a','')) + '\n\n[RESPONSE_B]\n\n' + str(row.get('response_b',''))
        test_df['text'] = test_df.apply(make_text, axis=1)

    ds = LLMJudgeDataset(test_df, tokenizer, max_length=max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ids = []
    preds = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds.append(probs)
    preds = np.vstack(preds)
    out_df = pd.DataFrame(preds, columns=['winner_model_a', 'winner_model_b', 'winner_tie'])
    out_df.insert(0, 'id', test_df['id'].values)
    out_df.to_csv(out_csv, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--test_csv', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--max_length', type=int, default=1024)
    args = parser.parse_args()
    predict(args.model_dir, args.test_csv, args.out_csv, args.batch_size, args.max_length)

if __name__ == '__main__':
    main()
