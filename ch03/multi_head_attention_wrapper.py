from causal_attention import CausalAttention
from torch import cat
from torch.nn import Module, ModuleList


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
        return cat([head(x) for head in self.heads], dim=-1)
