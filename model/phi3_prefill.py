import torch


@torch.no_grad()
def prefill(model, input_ids):
    """
    Full-sequence prefill to initialize KV cache.
    Uses legacy tuple-based past_key_values (transformers <= 4.40).
    """
    outputs = model(
        input_ids=input_ids,
        use_cache=True,
        return_dict=True,
    )

    logits = outputs.logits              # [B, T, vocab]
    past_key_values = outputs.past_key_values  # tuple of (K, V)

    return logits, past_key_values

