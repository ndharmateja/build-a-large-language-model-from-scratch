from math import sqrt

from torch import rand, softmax
from torch.nn import Module, Parameter


class SelfAttentionV1(Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = Parameter(rand(d_in, d_out))
        self.W_key = Parameter(rand(d_in, d_out))
        self.W_value = Parameter(rand(d_in, d_out))
        self.d_out = d_out

    def forward(self, x):
        # x's shape is num_tokens x d_in
        # compute the query, key and value vectors
        queries = x @ self.W_query
        keys = x @ self.W_key
        values = x @ self.W_value

        # compute omegas (attention scores) and alphas (attention weights)
        attention_scores = queries @ keys.T
        attention_weights = softmax(attention_scores / sqrt(self.d_out), dim=-1)

        # compute the context vectors
        # shape of context_vectors will be num_tokens x d_out
        context_vectors = attention_weights @ values
        return context_vectors
