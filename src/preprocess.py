import argparse
import pandas as pd
from tqdm import tqdm

"""
Preprocess pipeline:
- Convert rows into single text block with markers
- Apply response swapping augmentation
- Apply smart head+tail truncation using token counts (word-level fallback)
"""


def head_tail_truncate(text, keep_head, keep_tail, sep=' '):
    tokens = text.split(sep)
    if len(tokens) <= keep_head + keep_tail:
        return text
    head = tokens[:keep_head]
    tail = tokens[-keep_tail:]
    return ' '.join(head + tail)


def format_row(row, prompt_head=128, resp_head=256, resp_tail=256):
    prompt = str(row.get('prompt', ''))
    a = str(row.get('response_a', ''))
    b = str(row.get('response_b', ''))

    prompt_t = head_tail_truncate(prompt, prompt_head, 0)
    a_t = head_tail_truncate(a, resp_head, resp_tail)
    b_t = head_tail_truncate(b, resp_head, resp_tail)

    text = '[PROMPT]\n\n' + prompt_t + '\n\n[RESPONSE_A]\n\n' + a_t + '\n\n[RESPONSE_B]\n\n' + b_t
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', default='data/processed_train.csv')
    parser.add_argument('--chunksize', type=int, default=10000)
    args = parser.parse_args()

    out_rows = []
    for chunk in pd.read_csv(args.input, chunksize=args.chunksize):
        for _, row in chunk.iterrows():
            row_text = format_row(row)
            # determine label: prefer winnerModelA/B/tie as 0/1/2
            label = None
            if 'winner_model_a' in row and row.get('winner_model_a', 0) == 1:
                label = 0
            elif 'winner_model_b' in row and row.get('winner_model_b', 0) == 1:
                label = 1
            else:
                label = 2

            out_rows.append({'id': row.get('id'), 'text': row_text, 'label': label})
            # swapped
            swapped_text = '[PROMPT]\n\n' + str(row.get('prompt','')) + '\n\n[RESPONSE_A]\n\n' + str(row.get('response_b','')) + '\n\n[RESPONSE_B]\n\n' + str(row.get('response_a',''))
            swapped_label = 1 if label == 0 else 0 if label == 1 else 2
            out_rows.append({'id': str(row.get('id')) + '_swap', 'text': swapped_text, 'label': swapped_label})

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(args.out, index=False)

if __name__ == '__main__':
    main()
