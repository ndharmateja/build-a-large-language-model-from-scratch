import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator
from torch import Tensor

from ch04 import GPTModel, generate_text_simple


def text_to_token_ids(text, tokenizer):
    """
    Takes a string and returns the tokenized tensor (with the batch dimension as 1
    if num_tokens = 10 in the given text
    then the output of this function will have a shape of (1, 10)
    """

    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})

    # tensor(encoded) will have a shape of (num_tokens,)
    # tensor(encoded).unsqueeze(dim=0) will have a shape of (1, num_tokens)
    return torch.tensor(encoded).unsqueeze(dim=0)


def token_ids_to_text(tokens, tokenizer):
    """tokens is a tensor of shape (1, num_tokens)"""

    # remove the batch dimension using squeeze and decode
    return tokenizer.decode(tokens.squeeze(dim=0).tolist())


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # logits will have the shape of (2, 3, 50257)
    logits = model(input_batch)

    # flatten the logits and target token ids across all batches
    # to pass to the pytorch's cross entropy function
    # logits: (batch_size, seq_len, vocab_size) -> (batch_size * seq_len, vocab_size)
    # logits: (2, 3, 50257) -> (6, 50257)
    # targets: (batch_size, seq_len) -> (batch_size * seq_len,)
    # targets: (2, 3) -> (6,)
    logits_flattened = logits.flatten(start_dim=0, end_dim=1)
    targets_flattened = target_batch.flatten()

    # calculate and return the loss
    return torch.nn.functional.cross_entropy(logits_flattened, targets_flattened)


# Calculates the average loss across all the batches
def calc_loss_loader(loader, model, device, num_batches=None):
    # evaluate how many batches to calculate the loss on
    total_loss = 0
    if len(loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(loader)
    # makes sure that num_batches isn't greater than the loader's num batches
    else:
        num_batches = min(num_batches, len(loader))

    # calculate the total loss over the first num_batches batches
    for i, (input_batch, target_batch) in enumerate(loader):
        if i < num_batches:
            # ! add the loss float value instead of the tensor itself
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break

    # return the loss averaged across the batches
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, num_batches=None):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb_layer.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model,
            start_context=encoded,
            max_new_tokens=50,
            context_size=context_size,
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    model.train()


def train_model_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    eval_freq,
    eval_iter,
    start_context,
    tokenizer,
):
    # initialize the losses and tokens
    train_losses, val_losses = [], []
    cumulative_tokens_seen = []
    num_tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        # put the model in training mode and go over all the batches and train
        model.train()
        for batch_idx, (input_batch, target_batch) in enumerate(train_loader):
            # make the gradients of the optimizer zero to not accumulate the gradients
            optimizer.zero_grad()

            # calculate the loss for the batch
            # which returns a tensor with the loss which is part of the
            # computation graph
            loss = calc_loss_batch(input_batch, target_batch, model, device)

            # do backprop and compute gradients and do one step of optimization
            loss.backward()
            optimizer.step()

            # increment the global step and increment the number of tokens seen
            num_tokens_seen += input_batch.numel()
            global_step += 1

            # evaluate (if the eval freq matches) optionally
            if global_step % eval_freq == 0:
                # calculate training and validation losses
                # we only calculate the losses for the eval_iter number of batches
                # and not on the whole loader
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                cumulative_tokens_seen.append(num_tokens_seen)

                # print evaluation summary
                print(
                    f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )

        # after each epoch in the training, print sample generated text
        generate_and_print_sample(model, tokenizer, device, start_context)

    # return the training and validation losses and the cumulative tokens seen
    return train_losses, val_losses, cumulative_tokens_seen


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    # alpha = 0 => invisible plot just to align the ticks
    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    plt.show()


def generate(
    model,
    start_context,
    max_new_tokens,
    context_size,
    temperature=0.0,
    top_k=None,
    eos_id=None,
):
    """
    applying temperature scaling and top-k sampling together
    temperature = 0 => argmax
    see the generate_text_simple from ch04.py for more details and documentation.

    This function only works if the batch size is 1, otherwise it will
    cause a broadcast error
    """

    for _ in range(max_new_tokens):
        x_cond = start_context[:, -context_size:]
        with torch.no_grad():
            logits = model(x_cond)
        next_token_logits = logits[:, -1, :]

        if top_k is not None:
            # next_token_logits will have the shape of (batch_size, vocab_size)
            # which is (1, 50257)
            # say top_k = 3
            # then top_logits will have the shape (1, 3)
            # min_logit_top_k will have the shape (1,) which is the minimum value
            # in the batch
            top_logits, _ = torch.topk(next_token_logits, top_k)
            min_logit_top_k = top_logits[:, -1]

            # make the values that are smaller than the top-k value
            # in each batch to -inf
            # next_token_logits: (1, 50257)
            # min_logit_top_k  : (1,) -> (1, 1) -> (1, 50257) with broadcasting
            # this will fail if batch_size is not 1
            # as (2, 50257) and (2,) -> (1, 2) -> (2, 2) aren't compatible
            next_token_logits = torch.where(
                condition=next_token_logits < min_logit_top_k,
                input=torch.tensor(float("-inf"), device=next_token_logits.device),
                other=next_token_logits,
            )

        # Apply temperature scaling
        # if temperature is 0.0, we just apply argmax
        if temperature == 0.0:
            # next_token_logits: (1, 50257)
            # next_idx will have a shape of (1, 1) as we are using keep_dim=True
            next_idx = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        # if temperature is greater than 0, then we scale the logits
        # and then sample
        else:
            next_token_logits = next_token_logits / temperature
            probs = torch.softmax(next_token_logits, dim=-1)

            # multinomial samples along the last dimension
            # so if the input's shape is (m, n) = (2, 5) and num_samples = 3
            # then multinomial would return a tensor of shape (2, 3)
            # in this case, probs is (1, 50257) and num_samples = 1
            # which means that it would generate a tensor of (1, 1)
            # which is the same shape even in the if case
            next_idx = torch.multinomial(probs, num_samples=1)

        # If the generated token is end of sequence, we can stop
        if next_idx == eos_id:
            break

        # otherwise the append the generated token to the input and continue generating
        # if start_context is (1, 4) and the next_idx is (1, 1), concatenating them
        # would produce (1, 5) tensor
        start_context = torch.cat((start_context, next_idx), dim=-1)

    # return the concatenated input with the generated tokens
    return start_context


def get_gpt2_model_config(model_name):
    """Return the GPT-2 configuration dictionary for a supported OpenAI checkpoint.

    Args:
        model_name: Exact checkpoint identifier. Must be one of:
            - "gpt2-small (124M)"
            - "gpt2-medium (355M)"
            - "gpt2-large (774M)"
            - "gpt2-xl (1558M)"
    """

    # GPT2 in Open AI uses qkv_bias as True
    # since we are loading the pretrained weights, we have to match the config
    # exactly. so we use qkv_bias = True
    model_configs = {
        "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
        "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
        "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
    }
    BASE_CONFIG = {
        "vocab_size": 50257,
        "context_length": 1024,
        "drop_rate": 0.1,
        "qkv_bias": True,
    }

    CONFIG = BASE_CONFIG.copy()
    CONFIG.update(model_configs[model_name])
    return CONFIG


def assign(left: Tensor, right: Tensor):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}.")
    return torch.nn.Parameter(torch.tensor(right))


def load_weights_into_gpt(gpt: GPTModel, params):
    gpt.pos_emb_layer.weight = assign(gpt.pos_emb_layer.weight, params["wpe"])
    gpt.tok_emb_layer.weight = assign(gpt.tok_emb_layer.weight, params["wte"])

    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1
        )
        gpt.transformers_layers[b].attention.W_query.weight = assign(
            gpt.transformers_layers[b].attention.W_query.weight, q_w.T
        )
        gpt.transformers_layers[b].attention.W_key.weight = assign(
            gpt.transformers_layers[b].attention.W_key.weight, k_w.T
        )
        gpt.transformers_layers[b].attention.W_value.weight = assign(
            gpt.transformers_layers[b].attention.W_value.weight, v_w.T
        )
        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1
        )

        gpt.transformers_layers[b].attention.W_query.bias = assign(
            gpt.transformers_layers[b].attention.W_query.bias, q_b
        )
        gpt.transformers_layers[b].attention.W_key.bias = assign(
            gpt.transformers_layers[b].attention.W_key.bias, k_b
        )
        gpt.transformers_layers[b].attention.W_value.bias = assign(
            gpt.transformers_layers[b].attention.W_value.bias, v_b
        )

        gpt.transformers_layers[b].attention.output_projection.weight = assign(
            gpt.transformers_layers[b].attention.output_projection.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T,
        )
        gpt.transformers_layers[b].attention.output_projection.bias = assign(
            gpt.transformers_layers[b].attention.output_projection.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"],
        )

        gpt.transformers_layers[b].ff.layers[0].weight = assign(
            gpt.transformers_layers[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T,
        )
        gpt.transformers_layers[b].ff.layers[0].bias = assign(
            gpt.transformers_layers[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"],
        )
        gpt.transformers_layers[b].ff.layers[2].weight = assign(
            gpt.transformers_layers[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T,
        )
        gpt.transformers_layers[b].ff.layers[2].bias = assign(
            gpt.transformers_layers[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"],
        )

        gpt.transformers_layers[b].norm1.scale = assign(
            gpt.transformers_layers[b].norm1.scale, params["blocks"][b]["ln_1"]["g"]
        )
        gpt.transformers_layers[b].norm1.shift = assign(
            gpt.transformers_layers[b].norm1.shift, params["blocks"][b]["ln_1"]["b"]
        )
        gpt.transformers_layers[b].norm2.scale = assign(
            gpt.transformers_layers[b].norm2.scale, params["blocks"][b]["ln_2"]["g"]
        )
        gpt.transformers_layers[b].norm2.shift = assign(
            gpt.transformers_layers[b].norm2.shift, params["blocks"][b]["ln_2"]["b"]
        )

        gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
        gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
        gpt.output_head.weight = assign(gpt.output_head.weight, params["wte"])
