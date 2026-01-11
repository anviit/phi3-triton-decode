project:
  name: phi3-triton-inference
  description: >
    Decode-time inference optimization for Phi-3 Mini using Triton.
    Focuses on single-token autoregressive decoding, KV-cache layout,
    and realistic end-to-end benchmarking.

model:
  name: Phi-3 Mini
  type: decoder-only LLM
  scope: inference-time optimization

motivation:
  - Decode dominates generation latency in LLMs
  - Attention becomes memory-bound during autoregressive decoding
  - KV-cache access and control flow matter more than FLOPs
  - Microbenchmarks often misrepresent real inference performance

work_done:
  triton_kernel:
    - Custom single-token decode attention kernel
    - Online softmax with FP32 accumulation
    - GQA-aware KV access
    - Numerically validated against PyTorch reference

  inference_engine:
    - Triton attention integrated into all transformer layers
    - LayerNorm, MLP, residuals kept in PyTorch
    - HuggingFace decode path fully removed

  kv_cache:
    - Preallocated KV cache (no torch.cat)
    - In-place KV writes using positional indexing
    - Linear memory growth (O(T)), not quadratic

benchmarks:
  microbenchmark:
    description: Single-layer, single-token attention
    result:
      pytorch: faster
      triton: slower
    takeaway: Kernel launch overhead dominates small workloads

  end_to_end_decode:
    description: Autoregressive generation with preallocated KV cache
    result:
      triton_ms_per_token: "~560 ms (batch=1, single sequence)"
    takeaway:
      - Attention math no longer bottleneck
      - Remaining cost dominated by Python control flow and MLP
      - Further gains require runtime-level changes

key_insights:
  - Triton is not universally faster than PyTorch
  - KV-cache layout matters more than attention math
  - Microbenchmarks can be misleading
  - Real decode performance is a systems problem
  - Kernel optimization alone is insufficient

limitations:
  - Python decode loop (no CUDA graphs)
  - No request batching
  - MLP kernels not optimized
  - Single-sequence benchmarking only

future_work:
  - CUDA graph capture
  - Fused MLP kernels
  - Paged / block KV cache
  - Batched decode runtime
  - C++ inference loop

requirements:
  - Python 3.10+
  - PyTorch with CUDA
  - Triton
  - NVIDIA GPU

disclaimer:
  This project prioritizes correctness and honest benchmarking.
  No artificial speedups or cherry-picked results are reported.
