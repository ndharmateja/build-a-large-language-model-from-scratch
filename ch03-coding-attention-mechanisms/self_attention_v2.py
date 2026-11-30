from math import sqrt

from torch import softmax
from torch.nn import Linear, Module


class SelfAttentionV2(Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = Linear(d_in, d_out, bias=qkv_bias)
        self.d_out = d_out

    def forward(self, x):
        # x's shape is num_tokens x d_in
        # compute the query, key and value vectors
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # compute omegas (attention scores) and alphas (attention weights)
        attention_scores = queries @ keys.T
        attention_weights = softmax(attention_scores / sqrt(self.d_out), dim=-1)

        # compute the context vectors
        # shape of context_vectors will be num_tokens x d_out
        context_vectors = attention_weights @ values
        return context_vectors
