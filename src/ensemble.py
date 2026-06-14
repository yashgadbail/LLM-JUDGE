import argparse
import pandas as pd
import numpy as np


def average_preds(pred_files, out_file):
    dfs = [pd.read_csv(p) for p in pred_files]
    ids = dfs[0]['id']
    probs = np.stack([df[['winner_model_a','winner_model_b','winner_tie']].values for df in dfs], axis=0)
    mean = probs.mean(axis=0)
    out = pd.DataFrame(mean, columns=['winner_model_a','winner_model_b','winner_tie'])
    out.insert(0, 'id', ids)
    out.to_csv(out_file, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preds', nargs='+', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    average_preds(args.preds, args.out)

if __name__ == '__main__':
    main()
