import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import Counter


def analyze_lengths(csv_path, chunksize=10000):
    prompt_lens = []
    a_lens = []
    b_lens = []
    counts = Counter()
    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        for _, row in chunk.iterrows():
            prompt = str(row.get('prompt', ''))
            a = str(row.get('response_a', ''))
            b = str(row.get('response_b', ''))
            prompt_lens.append(len(prompt.split()))
            a_lens.append(len(a.split()))
            b_lens.append(len(b.split()))
            # labels
            if 'winner_model_a' in row and 'winner_model_b' in row and 'winner_tie' in row:
                # assume one-hot style or probabilities
                if row.get('winner_model_a', 0) == 1:
                    counts['A'] += 1
                elif row.get('winner_model_b', 0) == 1:
                    counts['B'] += 1
                elif row.get('winner_tie', 0) == 1:
                    counts['Tie'] += 1
    return prompt_lens, a_lens, b_lens, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', default='reports/')
    parser.add_argument('--chunksize', type=int, default=10000)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    p_l, a_l, b_l, counts = analyze_lengths(args.input, chunksize=args.chunksize)

    pd.DataFrame({'prompt_len': p_l}).describe().to_csv(os.path.join(args.out, 'prompt_stats.csv'))
    pd.DataFrame({'response_a_len': a_l}).describe().to_csv(os.path.join(args.out, 'a_stats.csv'))
    pd.DataFrame({'response_b_len': b_l}).describe().to_csv(os.path.join(args.out, 'b_stats.csv'))

    # plots
    plt.figure(figsize=(6,4))
    sns.histplot(p_l, bins=50)
    plt.title('Prompt length distribution (words)')
    plt.savefig(os.path.join(args.out, 'prompt_length.png'), bbox_inches='tight')

    plt.figure(figsize=(6,4))
    sns.histplot(a_l, bins=50, color='C1', label='A')
    sns.histplot(b_l, bins=50, color='C2', label='B', alpha=0.6)
    plt.legend()
    plt.title('Response length distribution (words)')
    plt.savefig(os.path.join(args.out, 'response_length.png'), bbox_inches='tight')

    # class distribution
    pd.DataFrame.from_dict(counts, orient='index', columns=['count']).to_csv(os.path.join(args.out, 'class_distribution.csv'))


if __name__ == '__main__':
    main()
