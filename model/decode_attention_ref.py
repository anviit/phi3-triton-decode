import torch
import math

def decode_attention_ref(
    q,              # [B, Hq, 1, D]
    k_cache,        # [B, Hkv, T, D]
    v_cache,        # [B, Hkv, T, D]
    num_heads,
    num_kv_heads,
):
    B, Hq, _, D = q.shape
    _, Hkv, T, _ = k_cache.shape

    scale = 1.0 / math.sqrt(D)

    # Map query heads → kv heads (GQA)
    heads_per_kv = Hq // Hkv

    outputs = []

    for h in range(Hq):
        kv_h = h // heads_per_kv

        q_h = q[:, h, 0, :]              # [B, D]
        k_h = k_cache[:, kv_h, :, :]     # [B, T, D]
        v_h = v_cache[:, kv_h, :, :]     # [B, T, D]

        # Attention scores
        scores = torch.matmul(
            q_h.unsqueeze(1),            # [B, 1, D]
            k_h.transpose(-1, -2)        # [B, D, T]
        ).squeeze(1) * scale              # [B, T]

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(
            attn.unsqueeze(1),            # [B, 1, T]
            v_h                            # [B, T, D]
        ).squeeze(1)                      # [B, D]

        outputs.append(out)

    output = torch.stack(outputs, dim=1)  # [B, Hq, D]
    return output
