import torch
from kernels.decode_attention_wrapper import decode_attention_triton


@torch.no_grad()
def decode_one_token_triton(
    model,
    hidden,             # [B, 1, hidden_size]
    past_key_values,    # tuple of (k_cache, v_cache) per layer
):
    """
    Decode ONE token using Triton attention in ALL layers.
    MLP + LN + residuals stay in PyTorch.
    """

    B = hidden.shape[0]
    new_past = []

    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn

        # ---- LayerNorm (pre-attn) ----
        residual = hidden
        hidden = layer.input_layernorm(hidden)

        # ---- Fused QKV projection ----
        qkv = attn.qkv_proj(hidden)

        Hq = attn.num_heads
        Hkv = attn.num_key_value_heads
        D = attn.head_dim

        q_end = Hq * D
        k_end = q_end + Hkv * D

        q = qkv[..., :q_end].view(B, 1, Hq, D).transpose(1, 2)
        k_new = qkv[..., q_end:k_end].view(B, 1, Hkv, D).transpose(1, 2)
        v_new = qkv[..., k_end:].view(B, 1, Hkv, D).transpose(1, 2)

        # ---- KV cache ----
        k_cache, v_cache = past_key_values[layer_idx]
        k_cache = torch.cat([k_cache, k_new], dim=2)
        v_cache = torch.cat([v_cache, v_new], dim=2)

        # ---- Triton attention ----
        attn_out = decode_attention_triton(
            q,
            k_cache,
            v_cache,
            Hq,
            Hkv,
        )

        # ---- Output projection ----
        attn_out = attn_out.reshape(B, 1, -1)
        attn_out = attn.o_proj(
            attn_out.to(attn.o_proj.weight.dtype)
        )

        hidden = residual + attn_out

        # ---- MLP ----
        residual = hidden
        hidden = layer.post_attention_layernorm(hidden)
        hidden = layer.mlp(hidden)
        hidden = residual + hidden

        new_past.append((k_cache, v_cache))

    return hidden, tuple(new_past)

