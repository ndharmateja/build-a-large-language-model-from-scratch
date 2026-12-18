import torch
from torch import Tensor
from torch.nn import Dropout, Linear, Module, ModuleList, Parameter


class SelfAttentionV1(Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = Parameter(torch.rand(d_in, d_out))
        self.W_key = Parameter(torch.rand(d_in, d_out))
        self.W_value = Parameter(torch.rand(d_in, d_out))
        self.d_out = d_out

    def forward(self, x):
        # x's shape is num_tokens x d_in
        # compute the query, key and value vectors
        queries = x @ self.W_query
        keys = x @ self.W_key
        values = x @ self.W_value

        # compute omegas (attention scores) and alphas (attention weights)
        attention_scores = queries @ keys.T
        attention_weights = torch.softmax(
            attention_scores / torch.sqrt(self.d_out), dim=-1
        )

        # compute the context vectors
        # shape of context_vectors will be num_tokens x d_out
        context_vectors = attention_weights @ values
        return context_vectors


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
        attention_weights = torch.softmax(
            attention_scores / torch.sqrt(self.d_out), dim=-1
        )

        # compute the context vectors
        # shape of context_vectors will be num_tokens x d_out
        context_vectors = attention_weights @ values
        return context_vectors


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
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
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
        attention_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )
        attention_weights = torch.softmax(
            attention_scores / torch.sqrt(self.d_out), dim=-1
        )

        # apply dropout
        attention_weights = self.dropout(attention_weights)

        # compute the context vectors
        # shape of context_vectors will be num_tokens x d_out
        context_vectors = attention_weights @ values
        return context_vectors


class MultiHeadAttentionWrapper(Module):
    def __init__(
        self, d_in, d_out, context_length, p_dropout, num_heads, qkv_bias=False
    ):
        super().__init__()
        self.heads = ModuleList(
            [
                CausalAttention(d_in, d_out, context_length, p_dropout, qkv_bias)
                for _ in range(num_heads)
            ]
        )

    def forward(self, x):
        # torch.cat won't create a new dimension like torch.stack
        # x's shape                   : (batch_size, num_tokens, d_in)
        # each head(x)'s shape        : (batch_size, num_tokens, d_out)
        # concatenated head(x)s' shape: (batch_size, num_tokens, num_heads * d_out)
        return torch.cat([head(x) for head in self.heads], dim=-1)


class MultiHeadAttention(Module):
    # For ease of use, assume the following values for the walkthrough
    # batch_size  = 2
    # num_tokens  = 6
    # d_in        = 3
    # total_d_out = 8
    # num_heads   = 4
    # => head_dim = total_d_out // num_heads = 8 / 4 = 2

    def __init__(
        self, d_in, total_d_out, context_length, p_dropout, num_heads, qkv_bias=False
    ):
        super().__init__()

        # total_d_out is the sum of all output dimensions across all the heads
        # head_dim is the output dimension of each head
        # => total_d_out = num_heads * head_dim

        # Assert and compute head_dim
        assert (
            total_d_out % num_heads == 0
        ), "output dimension must be a multiple of number of heads"
        self.num_heads = num_heads
        self.head_dim = total_d_out // num_heads

        # each of the Wq, Wk, Wv projects the input vectors (with d_in dimension)
        # into total_d_out dimension (like concatenating each head_dim output projection vector
        # from all the heads into one big total_d_out dimension)
        # So we create the Wq, Wk, Wv matrices with d_in as input and total_d_out as output
        self.W_query = Linear(d_in, total_d_out, bias=qkv_bias)
        self.W_key = Linear(d_in, total_d_out, bias=qkv_bias)
        self.W_value = Linear(d_in, total_d_out, bias=qkv_bias)

        # create the dropout layer and output projection layer
        self.dropout = Dropout(p=p_dropout)
        self.output_projection = Linear(total_d_out, total_d_out)

        # causal mask
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        # x's dimension is batch_size x num_tokens x d_in = 2 x 6 x 3
        batch_size, num_tokens, d_in = x.shape

        # Project x into queries, keys and values tensors
        # each of them will have a shape of batch_size x num_tokens x total_d_out = 2 x 6 x 8
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # reorganize each of those matrices into 2 x 4 x 6 x 2 matrices (see the section before)
        # so that each 6 x 8 block is split into four 6 x 2 blocks
        # each of queries, keys and values will have a shape 2 x 4 x 6 x 2
        queries = queries.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        keys = keys.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        values = values.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # compute attention scores
        # which has shape: batch_size x num_heads x num_tokens x num_tokens = 2 x 4 x 6 x 6
        attention_scores = queries @ keys.transpose(-2, -1)

        # apply causal attention mask to the attention scores (inplace)
        # the 6 x 6 mask will be broadcasted into 2 x 4 x 6 x 6
        causal_mask = self.mask[:num_tokens, :num_tokens]
        attention_scores.masked_fill_(causal_mask.bool(), -torch.inf)

        # compute attention weights
        # the shape of attention weights will also be 2 x 4 x 6 x 6
        # ! cannot use torch.sqrt(self.head_dim) as torch.sqrt() expects a tensor
        attention_weights = torch.softmax(
            attention_scores / (self.head_dim**0.5), dim=-1
        )

        # apply dropout
        attention_weights = self.dropout(attention_weights)

        # compute context vectors using the attention weights and value vectors
        # using matrix multiplication (happens in the last 2 dimensions)
        # attention_weights: 2 x 4 x 6 x 6
        # values           : 2 x 4 x 6 x 2
        # context_vectors  : 2 x 4 x 6 x 2
        context_vectors: Tensor = attention_weights @ values

        # context_vectors will be of shape 2 x 4 x 6 x 2
        # stack all the four 6 x 2 blocks into one 6 x 8 block (reverse of what we did with
        # queries, keys, values)

        # ! is contiguous() necessary here?
        # the answer is yes as the transpose returns a non-contiguous view of the original tensor
        # but to reshape we need the memory to be contiguous in memory (which has a different
        # mamory layout order compared to context_vectors) and contiguous() allocates a new
        # contiguous memory
        context_vectors = (
            context_vectors.transpose(1, 2)
            .contiguous()
            .view(batch_size, num_tokens, self.head_dim * self.num_heads)
        )

        # apply the output projection and return the context vectors
        return self.output_projection(context_vectors)
