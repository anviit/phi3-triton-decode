import torch
from kv_cache.kv_layout import KVCache


@torch.no_grad()
def prefill(model, input_ids, max_seq_len=512):
    """
    Full-sequence prefill.
    Initializes a preallocated KVCache and copies prefill KV into it.
    """

    outputs = model.model(
        input_ids=input_ids,
        use_cache=True,
        return_dict=True,
    )

    hidden = outputs.last_hidden_state        # [B, T, H]
    logits = model.lm_head(hidden)            # [B, T, vocab]
    past = outputs.past_key_values

    B, T = input_ids.shape

    layer0 = model.model.layers[0].self_attn
    Hkv = layer0.num_key_value_heads
    D = layer0.head_dim
    dtype = layer0.qkv_proj.weight.dtype
    device = input_ids.device

    kv_cache = KVCache(
        num_layers=len(model.model.layers),
        batch_size=B,
        num_kv_heads=Hkv,
        max_seq_len=max_seq_len,
        head_dim=D,
        device=device,
        dtype=dtype,
    )

    for l, (k, v) in enumerate(past):
        kv_cache.k[l][:, :, :T, :] = k
        kv_cache.v[l][:, :, :T, :] = v

    kv_cache.cur_pos = T

    return logits, kv_cache

