from torch.utils.data import Dataset
import torch

class LLMJudgeDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=1024, text_col='text', label_col='label'):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_col = text_col
        self.label_col = label_col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.loc[idx]
        text = row[self.text_col]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.label_col in self.df.columns:
            label = int(row[self.label_col])
            item['labels'] = torch.tensor(label, dtype=torch.long)
        return item
