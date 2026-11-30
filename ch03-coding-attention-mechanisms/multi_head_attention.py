from math import sqrt

from torch import Tensor, inf, ones, softmax, triu
from torch.nn import Dropout, Linear, Module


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
            "mask", triu(ones(context_length, context_length), diagonal=1)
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
        attention_scores.masked_fill_(causal_mask.bool(), -inf)

        # compute attention weights
        # the shape of attention weights will also be 2 x 4 x 6 x 6
        attention_weights = softmax(attention_scores / sqrt(self.head_dim), dim=-1)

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
