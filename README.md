# Phi-3 Triton Inference (Decode-Time Optimization)

This repository explores **decode-time inference optimization** for large language models using **Triton**, with a focus on **single-token autoregressive decoding**, **KV-cache layout**, and **realistic end-to-end benchmarking**.

The model used is **Phi-3 Mini**, but the techniques apply broadly to modern decoder-only LLMs.

---

## Why This Exists

During text generation, LLMs spend most of their time in **decode**, not prefill.

Key properties of decode:
- Sequence length grows every token
- Attention becomes **memory-bound**
- KV-cache access dominates runtime
- Python control flow and kernel launches matter

Optimizing attention math alone is **not enough**.  
This project shows **where Triton helps, where it doesn’t, and why**.

---

## What’s Implemented

### Triton Decode Attention
- Custom **single-token decode attention** kernel
- Online softmax with FP32 accumulation
- GQA-aware KV access
- Numerically validated against PyTorch reference

### Inference Engine Integration
- Triton attention used in **all transformer layers**
- LayerNorm, MLP, and residuals kept in PyTorch
- HuggingFace decode path fully removed

### KV Cache Design
- **Preallocated KV cache** (no `torch.cat`)
- In-place KV writes using positional indexing
- Linear memory growth **O(T)** instead of quadratic

---

## Benchmarks (Honest Results)

### Microbenchmark (1 layer, 1 token)
| Implementation | Result |
|---------------|--------|
| PyTorch       | Faster |
| Triton        | Slower |

**Why:** kernel launch overhead dominates tiny workloads.  
**Lesson:** microbenchmarks can lie.

---

### End-to-End Decode (All Layers)

Autoregressive generation with preallocated KV cache:

- Tokens generated: 128  
- Triton latency: **~560 ms/token** (batch=1, single sequence)

**Interpretation:**
- Attention math is no longer the bottleneck
- Remaining cost dominated by:
  - Python control flow
  - Per-layer dispatch
  - MLP compute
- Further gains require **runtime-level changes**, not kernels

---

## Key Takeaways

- Triton is **not automatically faster** than PyTorch
- KV-cache layout matters more than attention math
- Decode performance is a **systems problem**
- Kernel optimization alone has diminishing returns

These conclusions match modern inference engines (vLLM, TRT-LLM).

---

## What This Demonstrates

- Triton kernel development
- Numerical validation against PyTorch
- Decode-time LLM performance analysis
- KV-cache design for inference
- Correct benchmarking methodology

This is **inference systems work**, not a toy kernel demo.

---

## What’s Not Included (On Purpose)

- CUDA graph capture
- Batched / paged KV cache
- Fused MLP kernels
- C++ runtime

Those are **runtime-engine problems**, beyond kernel-level scope.

---

## Requirements

- Python 3.10+
- PyTorch (CUDA)
- Triton
- NVIDIA GPU

See `requirements.txt`.

---

## Disclaimer

This project reports **real measurements**, not cherry-picked speedups.
The goal is correctness, insight, and systems understanding.

