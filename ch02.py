from re import split, sub

import tiktoken
from torch import tensor
from torch.utils.data import DataLoader, Dataset


class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {token_id: token for token, token_id in vocab.items()}

    def encode(self, text):
        preprocessed = split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [token for token in preprocessed if token.strip()]
        return [self.str_to_int[token] for token in preprocessed]

    def decode(self, token_ids):
        text = " ".join([self.int_to_str[token_id] for token_id in token_ids])

        # remove space before specified punctuations
        text = sub(r'\s+([,.?!"()\'])', r"\1", text)
        return text


class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {token_id: token for token, token_id in vocab.items()}
        self.UNKNOWN = "<|unk|>"

    def encode(self, text):
        preprocessed = split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [token for token in preprocessed if token.strip()]
        preprocessed = [
            item if item in self.str_to_int else self.UNKNOWN for item in preprocessed
        ]
        return [self.str_to_int[token] for token in preprocessed]

    def decode(self, token_ids):
        text = " ".join([self.int_to_str[token_id] for token_id in token_ids])

        # remove space before specified punctuations
        text = sub(r'\s+([,.?!"()\'])', r"\1", text)
        return text


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(tensor(input_chunk))
            self.target_ids.append(tensor(target_chunk))

    def __getitem__(self, index):
        return self.input_ids[index], self.target_ids[index]

    def __len__(self):
        return len(self.input_ids)


def create_dataloader_v1(
    txt,
    batch_size=4,
    max_length=256,
    stride=128,
    shuffle=True,
    drop_last=True,
    num_workers=0,
):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
