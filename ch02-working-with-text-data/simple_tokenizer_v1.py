from re import split, sub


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
