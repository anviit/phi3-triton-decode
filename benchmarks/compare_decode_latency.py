import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import torch

from model.load_model import load_phi3
from model.phi3_prefill import prefill, layer_kv
from model.extract_qkv import project_qkv
from model.decode_attention_ref import decode_attention_ref
from kernels.decode_attention_wrapper import decode_attention_triton


MODEL_PATH = "/mnt/e/models/phi3_mini"


# -----------------------------
# PyTorch reference benchmark
# -----------------------------
@torch.no_grad()
def benchmark_pytorch_attention(
    q, k_cache, v_cache, num_heads, num_kv_heads, iters=50
):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        _ = decode_attention_ref(
            q,
            k_cache,
            v_cache,
            num_heads,
            num_kv_heads,
        )
    end.record()

    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


# -----------------------------
# Triton benchmark
# -----------------------------
@torch.no_grad()
def benchmark_triton_attention(
    q, k_cache, v_cache, num_heads, num_kv_heads, iters=50
):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        _ = decode_attention_triton(
            q,
            k_cache,
            v_cache,
            num_heads,
            num_kv_heads,
        )
    end.record()

    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    model, tokenizer = load_phi3(MODEL_PATH, "cuda")

    prompt = "Explain transformers briefly."
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()

    # -----------------------------
    # PREFILL (once)
    # -----------------------------
    outputs = model.model(
        input_ids=input_ids,
        use_cache=True,
        return_dict=True,
    )

    hidden = outputs.last_hidden_state[:, -1:, :]
    past = outputs.past_key_values

    # -----------------------------
    # Extract QKV for ONE layer
    # -----------------------------
    layer = model.model.layers[0]
    attn = layer.self_attn

    q, _, _ = project_qkv(attn, hidden)
    k_cache, v_cache = layer_kv(past, 0)

    # -----------------------------
    # BENCHMARK
    # -----------------------------
    pt_ms = benchmark_pytorch_attention(
        q,
        k_cache,
        v_cache,
        attn.num_heads,
        attn.num_key_value_heads,
    )

    triton_ms = benchmark_triton_attention(
        q,
        k_cache,
        v_cache,
        attn.num_heads,
        attn.num_key_value_heads,
    )

    print("\n=== Decode attention latency (1 layer, 1 token) ===")
    print(f"PyTorch reference: {pt_ms:.4f} ms")
    print(f"Triton kernel:     {triton_ms:.4f} ms")
    print(f"Speedup:           {pt_ms / triton_ms:.2f}x")


if __name__ == "__main__":
    main()

