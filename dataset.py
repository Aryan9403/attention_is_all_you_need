import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from vocab import build_vocab, encode


class TranslationDataset(Dataset):
    def __init__(self, src_path, tgt_path, src_vocab=None, tgt_vocab=None):
        with open(src_path, encoding="utf-8") as f:
            src_lines = f.readlines()
        with open(tgt_path, encoding="utf-8") as f:
            tgt_lines = f.readlines()

        self.src_vocab = src_vocab if src_vocab is not None else build_vocab(src_lines)
        self.tgt_vocab = tgt_vocab if tgt_vocab is not None else build_vocab(tgt_lines)

        self.src_encoded = [torch.tensor(encode(line.strip(), self.src_vocab)) for line in src_lines]
        self.tgt_encoded = [torch.tensor(encode(line.strip(), self.tgt_vocab)) for line in tgt_lines]

    def __len__(self):
        return len(self.src_encoded)

    def __getitem__(self, idx):
        return self.src_encoded[idx], self.tgt_encoded[idx]


def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=0)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=0)
    return src_padded, tgt_padded


def get_dataloader(src_path, tgt_path, batch_size, shuffle=True, src_vocab=None, tgt_vocab=None):
    dataset = TranslationDataset(src_path, tgt_path, src_vocab=src_vocab, tgt_vocab=tgt_vocab)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return loader, dataset.src_vocab, dataset.tgt_vocab
