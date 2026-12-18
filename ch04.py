import torch
from torch.nn import Dropout, Embedding, Linear, Module, Parameter, Sequential

from ch03 import MultiHeadAttention


class LayerNorm(Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps

        # initialize the scale and shift as trainable parameters
        # each tensor has 768 individual scales and shift
        # each of the 768 scales and shifts gets trained independently
        # scale's and shift's shape is (768,)
        self.scale = Parameter(torch.ones(emb_dim))
        self.shift = Parameter(torch.zeros(emb_dim))

    # say emb_dim = 768
    # x's shape is (..., 768)
    # we normalize in the last dimension
    def forward(self, x):
        # calculate the mean and var along the last dimension
        # each of the 768 dim vectors will be normalized
        # => each of the 768 dim vectors will have mean 0 and variance 1 after normalization
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # we add the epsilon to prevent 0 division errors in case of zero variance
        # mean's and variance's shape will be (..., 1)
        # if x's shape is (2, 4, 768), then mean's and variance's shape: (2, 4, 1)
        # x - mean => mean is broadcasted into (2, 4, 768) => the mean value is
        # repeated 768 times in the last dimension
        x = (x - mean) / torch.sqrt(var + self.eps)

        # scale and shift x after normalization
        # x's shape: (2, 4, 768), scale and shift's shape: (768,)
        # scale, shift would be broadcasted into (2, 4, 768) and then
        # the computation is performed
        # essentially same scales and shifts for a particular index in the 768 dim
        # for all batchs and tokens in each batch
        return x * self.scale + self.shift


class GELU(Module):
    def __init__(self):
        super().__init__()

    # Apply GELU to all the values in x
    # output shape will be exactly same as the input shape
    def forward(self, x):
        return (
            0.5
            * x
            * (
                1
                + torch.tanh(
                    torch.sqrt(torch.tensor(2 / torch.pi)) * (x + 0.044715 * pow(x, 3))
                )
            )
        )


# while this object is created, it is created with whatever embedding dimension is in
# the config (say 768). once created, as long as input's last dimension has to be 768,
# but this can support different kinds of batch sizes and sequence lengths
class FeedForward(Module):
    def __init__(self, config):
        super().__init__()

        # Create the layers
        emb_dim = config["emb_dim"]
        up_projection_layer = Linear(in_features=emb_dim, out_features=4 * emb_dim)
        gelu = GELU()
        down_projection_layer = Linear(in_features=4 * emb_dim, out_features=emb_dim)

        # apply the layers in sequence
        self.layers = Sequential(up_projection_layer, gelu, down_projection_layer)

    # x's shape: (2, 4, 768)
    # after the up projection layer, it will be (2, 4, 4 * 768)
    # after the gelu layer, it will be (2, 4, 4 * 768)
    # after the down projection layer, it will be (2, 4, 768)
    def forward(self, x):
        return self.layers(x)


class Transformer(Module):
    def __init__(self, config):
        super().__init__()
        # get the context length
        context_length = config["context_length"]

        # create the first normalization layer
        emb_dim = config["emb_dim"]
        self.norm1 = LayerNorm(emb_dim=emb_dim)

        # Create the Multi head attention module
        p_dropout = config["drop_rate"]
        num_attention_heads = config["n_heads"]
        qkv_bias = config["qkv_bias"]
        self.attention = MultiHeadAttention(
            d_in=emb_dim,
            total_d_out=emb_dim,
            context_length=context_length,
            p_dropout=p_dropout,
            num_heads=num_attention_heads,
            qkv_bias=qkv_bias,
        )

        # Create the dropout layer
        self.dropout = Dropout(p=p_dropout)

        # create the second normalization layer
        self.norm2 = LayerNorm(emb_dim=emb_dim)

        # create the feed forward layer
        self.ff = FeedForward(config)

    # x's shape is say (2, 4, 768)
    # where batch_size = 2, seq_len = 4, emb_dim = 768
    def forward(self, x):
        # store the initial x for adding a shortcut
        x_shortcut = x

        # apply the first normalization layer
        x = self.norm1(x)

        # x's shape now is still (2, 4, 768)
        # apply the multi head attention module
        x = self.attention(x)

        # x's shape will still be (2, 4, 768)
        # as we are using the same emb_dim for both d_in and total_d_out
        # apply dropout
        x = self.dropout(x)

        # add the shortcut connection and store this result
        # for the next shortcut connection
        x = x + x_shortcut
        x_shortcut = x

        # x's shape will still be (2, 4, 768)
        # apply the second normalization layer
        x = self.norm2(x)

        # x's shape will still be (2, 4, 768)
        # apply the feed forward layer
        x = self.ff(x)

        # x's shape will still be (2, 4, 768)
        # apply dropout
        x = self.dropout(x)

        # add the shortcut connection and return the result
        x = x + x_shortcut
        return x


class GPTModel(Module):
    def __init__(self, config):
        super().__init__()

        # Get the config parameters
        vocab_size = config["vocab_size"]
        emb_dim = config["emb_dim"]
        context_length = config["context_length"]
        num_layers = config["n_layers"]
        p_dropout = config["drop_rate"]

        # Create the token embedding and positional embedding layers
        self.tok_emb_layer = Embedding(num_embeddings=vocab_size, embedding_dim=emb_dim)
        self.pos_emb_layer = Embedding(
            num_embeddings=context_length, embedding_dim=emb_dim
        )

        # Create the dropout layer
        self.dropout = Dropout(p=p_dropout)

        # Create the transformers
        self.transformers_layers = Sequential(
            *[Transformer(config) for _ in range(num_layers)]
        )

        # Create the final normalization layer and output layer
        self.final_norm = LayerNorm(emb_dim=emb_dim)
        self.output_head = Linear(
            in_features=emb_dim, out_features=vocab_size, bias=False
        )

    def forward(self, x):
        # x's shape: (batch_size, seq_len)
        # say it is (2, 4)
        # say emb_dim = 768 and vocab_size = 50257
        batch_size, seq_len = x.shape

        # Compute the token and positional embeddings
        tok_emb = self.tok_emb_layer(x)
        pos_emb = self.pos_emb_layer(torch.arange(seq_len, device=x.device))
        x = tok_emb + pos_emb

        # x's shape at this point is (2, 4, 768)
        # apply dropout and the transformers
        x = self.dropout(x)
        x = self.transformers_layers(x)

        # x's shape at this point is (2, 4, 768)
        # apply final normalization and the output head
        x = self.final_norm(x)
        logits = self.output_head(x)

        # logits's shape at this point is (2, 4, 50257)
        return logits


def total_params(model: Module):
    return sum(p.numel() for p in model.parameters())


def model_size(model: Module):
    num_params = total_params(model)

    # assume 32 bit floats
    model_size_bytes = num_params * 4
    model_size_mb = model_size_bytes / (1024 * 1024)
    model_size_gb = model_size_bytes / (1024 * 1024 * 1024)
    return model_size_mb, model_size_gb


def print_model_info(model: Module):
    mb, gb = model_size(model)
    print(f"Num parameters: {total_params(model)}, size: {mb:.2f} MB / {gb:.2f} GB")


# start_context's shape: (batch_size, num_tokens)
# say batch_size = 2, num_tokens = 4, vocab_size = 50257
def generate_text_simple(model: Module, start_context, max_new_tokens, context_size):
    # loop over and generate token by token and keep accumulating
    # start_context tensor with the predicted tokens
    for _ in range(max_new_tokens):
        # if the start_context has more tokens than context_size, we use only the last
        # context_size number of tokens
        # this will still work even if context_size is more than the number of tokens
        # it would just return all tokens in the -1 dimension
        x_cond = start_context[:, -context_size:]

        # run the model with no_grad() context to not keep track of the gradients
        # as we are only running inference
        with torch.no_grad():
            logits = model(x_cond)

        # the shape of logits is (2, 4, 50257)
        # we only want the last (of the 4) token's 50257 dimensional vector
        # for each sample in the batch
        # => we need the shape of (2, 50257)
        last_token_logits = logits[:, -1, :]

        # last_token_logits will have a shape of (2, 50257)
        # apply softmax (optional as softmax preserves relative ordering so it is optional
        # while applying argmax) and get the highest probable token
        # probs's shape will still be (2, 50257)
        probs = torch.softmax(last_token_logits, dim=-1)
        predicted_tokens = probs.argmax(dim=-1, keepdim=True)

        # predicted_tokens will have a shape of (2, 1) which will be the 2 token IDs
        # for each example in the batch
        # we can add these predicted tokens to the input start context and continue
        # prediction
        # start_context's shape (initially): (2, 4), predicted_tokens's shape: (2, 1)
        # so we can concatenate along the last dimension to get (2, 5)
        start_context = torch.cat((start_context, predicted_tokens), dim=-1)

    # return the input + predicted tokens (which were predicted one by one)
    return start_context
