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

Autoregressive generation with preallocated KV cache, 256 tokens, batch=1, fp16
(`benchmarks/baseline_latency.py` vs `benchmarks/generate_latency.py`, both warmed up).
Measured on an RTX 4050 Laptop (6 GB):

| Implementation | ms/token |
|---|---|
| HF `generate()` (native KV cache) | ~361 |
| Custom Triton decode + preallocated KV cache | ~307 |

**~1.18× faster.** (The Triton path times the transformer layers only, excluding
`lm_head`, which is ~3% of weight bytes.)

**Important caveat:** Phi-3 Mini in fp16 is **7.6 GB of weights on a 6 GB GPU**.
On WSL2 the driver spills the remainder into host memory, so every token streams
weights over PCIe (~11 GB/s measured vs ~190 GB/s VRAM). Both paths are therefore
bound by weight bandwidth, not attention. On the profiled decode loop the attention
kernel is **~1% of CUDA time** (0.87% over 50 tokens in `profiling/decode_profile.py`; up to ~1.5% in shorter runs); GEMV (weight-streaming) kernels are ~99%.

**Interpretation:**
- Attention math is not the bottleneck; weight streaming is
- Large speedups from a faster attention kernel are not possible here
- Further gains require fitting the model in VRAM (e.g. quantization) or
  runtime-level changes, not kernels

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

