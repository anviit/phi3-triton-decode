import torch
from kernels.decode_attention_wrapper import decode_attention_triton


@torch.no_grad()
def decode_one_token_triton(
    model,
    hidden,            # [B, 1, hidden_size]
    past_key_values,
):
    """
    Decode exactly one token using Triton attention.
    """
    layer = model.model.layers[0]
    attn = layer.self_attn

    # Project QKV (fused)
    qkv = attn.qkv_proj(hidden)

    B = hidden.shape[0]
    Hq = attn.num_heads
    Hkv = attn.num_key_value_heads
    D = attn.head_dim

    q_end = Hq * D
    k_end = q_end + Hkv * D

    q = qkv[..., :q_end].view(B, 1, Hq, D).transpose(1, 2)
    k_new = qkv[..., q_end:k_end].view(B, 1, Hkv, D).transpose(1, 2)
    v_new = qkv[..., k_end:].view(B, 1, Hkv, D).transpose(1, 2)

    # Append to KV cache
    k_cache, v_cache = past_key_values[0]
    k_cache = torch.cat([k_cache, k_new], dim=2)
    v_cache = torch.cat([v_cache, v_new], dim=2)

    # Triton attention
    attn_out = decode_attention_triton(
        q,
        k_cache,
        v_cache,
        Hq,
        Hkv,
    )

    # Project output
    attn_out = attn_out.reshape(B, 1, -1)
    #hidden = attn.o_proj(attn_out)
    hidden = attn.o_proj(attn_out.to(attn.o_proj.weight.dtype))

    # Update cache
    new_past = list(past_key_values)
    new_past[0] = (k_cache, v_cache)

    return hidden, tuple(new_past)
