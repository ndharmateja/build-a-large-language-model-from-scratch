from math import sqrt

from torch import inf, ones, softmax, triu
from torch.nn import Dropout, Linear, Module


class CausalAttention(Module):
    def __init__(self, d_in, d_out, context_length, p_dropout, qkv_bias=False):
        super().__init__()
        self.W_query = Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = Dropout(p=p_dropout)
        self.d_out = d_out
        self.register_buffer(
            "mask",
            triu(ones(context_length, context_length), diagonal=1),
        )

    def forward(self, x):
        # x's shape is batch_size x num_tokens x d_in
        # compute the query, key and value vectors
        batch_size, num_tokens, d_in = x.shape
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # compute omegas (attention scores)
        # keys                          : batch_size x num_tokens x d_out = 2 x 6 x 2
        # keys.transpose(1, 2)          : batch_size x d_out x num_tokens = 2 x 2 x 6
        # queries                       : batch_size x num_tokens x d_out = 2 x 6 x 2
        # queries @ keys.transpose(1, 2): 2 x 6 x 2 @ 2 x 2 x 6 => 2 x 6 x 6
        # as matrix multiplication is always done on the last two dimensions
        # (..., m, n) @ (..., n, p) = (..., m, p)
        attention_scores = queries @ keys.transpose(1, 2)

        # apply causal attention mask (inplace)
        # attention_scores: 2 x 6 x 6
        # mask            : 6 x 6 => 1 x 6 x 6 => 2 x 6 x 6 (using broadcasting)
        attention_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -inf)
        attention_weights = softmax(attention_scores / sqrt(self.d_out), dim=-1)

        # apply dropout
        attention_weights = self.dropout(attention_weights)

        # compute the context vectors
        # shape of context_vectors will be num_tokens x d_out
        context_vectors = attention_weights @ values
        return context_vectors
