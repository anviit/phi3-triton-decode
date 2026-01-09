import torch

def project_qkv(attn, hidden_states):
    """
    Phi-3 fused QKV projection.

    hidden_states: [B, 1, hidden_size]
    returns:
        Q: [B, Hq, 1, D]
        K: [B, Hkv, 1, D]
        V: [B, Hkv, 1, D]
    """
    B, T, hidden = hidden_states.shape
    assert T == 1, "Decode path expects single token"

    # Fused projection
    qkv = attn.qkv_proj(hidden_states)
    # shape: [B, 1, (Hq + 2*Hkv) * D]

    Hq = attn.num_heads
    Hkv = attn.num_key_value_heads
    D = attn.head_dim

    q_end = Hq * D
    k_end = q_end + Hkv * D

    q = qkv[..., :q_end]
    k = qkv[..., q_end:k_end]
    v = qkv[..., k_end:]

    # Reshape
    q = q.view(B, 1, Hq, D).transpose(1, 2)     # [B, Hq, 1, D]
    k = k.view(B, 1, Hkv, D).transpose(1, 2)    # [B, Hkv, 1, D]
    v = v.view(B, 1, Hkv, D).transpose(1, 2)    # [B, Hkv, 1, D]

    return q, k, v

