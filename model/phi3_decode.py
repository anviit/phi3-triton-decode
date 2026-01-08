import torch


@torch.no_grad()
def decode_one_token(
    model,
    input_ids,
    past_key_values,
):
    """
    Decode exactly ONE token using legacy KV cache (tuple-based).
    input_ids: [1, 1]
    """
    outputs = model(
        input_ids=input_ids,
        past_key_values=past_key_values,
        use_cache=True,
        return_dict=True,
    )

    logits = outputs.logits[:, -1, :]
    new_past = outputs.past_key_values

    return logits, new_past

