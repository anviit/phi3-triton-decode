project:
  name: phi3-triton-inference
  summary: >
    Decode-time inference optimization for Phi-3 Mini using Triton.
    Focused on single-token autoregressive decoding, KV-cache layout,
    and realistic end-to-end performance analysis.

model:
  name: Phi-3 Mini
  architecture: decoder-only
  focus: inference-time optimization

motivation:
  - Decode dominates generation latency in LLMs
  - Attention becomes memory-bound during autoregressive decoding
  - KV-cache access and control flow outweigh raw FLOPs
  - Microbenchmarks often misrepresent real inference performance

work_done:
  triton_attention:
    - Custom single-token decode attention kernel
    - Online softmax with FP32 accumulation
    - GQA-aware KV access
    - Numerically validated against PyTorch reference

  inference_engine:
    - Triton attention integrated across all transformer layers
    - LayerNorm, MLP, and residuals kept in PyTorch
    - HuggingFace decode path fully removed

  kv_cache:
    - Preallocated KV cache (no torch.cat)
    - In-place KV writes via positional indexing
    - Linear memory growth O(T), not quadratic

benchmarks:
  microbenchmark:
    scenario: single-layer, single-token attention
    result:
      pytorch: faster
      triton: slower
    insight: kernel launch overhead dominates small workloads

  end_to_end_decode:
    scenario: autoregressive generation with preallocated KV cache
    result:
      triton_ms_per_token: "~560 ms (batch=1, single sequence)"
    insight:
      - Attention math no longer the bottleneck
      - Remaining cost dominated by Python control flow and MLP
      - Further gains require runtime-level changes

key_takeaways:
  - Triton is not universally faster than PyTorch
  - KV-cache layout matters more than attention math
  - Microbenchmarks can be misleading
  - Real decode performance is a systems problem

limitations:
  - Python-level decode loop (no CUDA graphs)
  - No batching or request scheduling
  - MLP kernels not optimized

future_work:
  - CUDA graph capture
  - Fused MLP kernels
  - Paged / block KV cache
  - Batched decode runtime
  - C++ inference loop

disclaimer:
  This project prioritizes correctness and honest benchmarking.
  No artificial speedups or cherry-picked results are reported.

