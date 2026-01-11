import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)





import torch
import triton
from kernels.decode_attention_triton import decode_attention_kernel_v1


def decode_attention_triton(q, k_cache, v_cache, num_heads, num_kv_heads):
    """
    q:       [B, Hq, 1, D]
    k_cache: [B, Hkv, T, D]
    v_cache: [B, Hkv, T, D]
    """
    B, Hq, _, D = q.shape
    _, Hkv, T, _ = k_cache.shape

    heads_per_kv = Hq // Hkv

    # Remove singleton token dim
    q = q.squeeze(2)  # [B, Hq, D]

    out = torch.empty((B, Hq, D), device=q.device, dtype=torch.float32)

    grid = (B * Hq,)

    decode_attention_kernel_v1[grid](
        q, k_cache, v_cache, out,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        T,
        HEADS_PER_KV=heads_per_kv,
        D=D,
        D_PAD=128,
        BLOCK_T=128,
        num_warps=4,
        num_stages=2,
    )

    return out
