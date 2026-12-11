import sys
import os
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import torch
from model.load_model import load_phi3
from model.phi3_prefill import prefill
from model.phi3_decode_triton import decode_one_token_triton


MODEL_PATH = "/mnt/e/models/phi3_mini"
NUM_TOKENS = 256


@torch.no_grad()
def generate_triton(model, hidden, kv_cache, num_tokens):
    torch.cuda.synchronize()
    start = time.time()

    for _ in range(num_tokens):
        hidden, kv_cache = decode_one_token_triton(
            model,
            hidden,
            kv_cache,
        )

    torch.cuda.synchronize()
    end = time.time()
    return end - start


def main():
    model, tokenizer = load_phi3(MODEL_PATH, "cuda")

    prompt = "Explain transformers briefly."
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()

    # -------------------------
    # PREFILL
    # -------------------------
    logits, kv_cache = prefill(model, input_ids)

    # Next token (once)
    next_token = torch.argmax(logits[:, -1:], dim=-1, keepdim=True)

    hidden = model.model.embed_tokens(next_token)

    # Warmup (Triton JIT compile + allocator) so timing excludes one-off costs
    for _ in range(4):
        hidden, kv_cache = decode_one_token_triton(model, hidden, kv_cache)

    # -------------------------
    # TRITON DECODE
    # -------------------------
    triton_time = generate_triton(
        model,
        hidden,
        kv_cache,
        NUM_TOKENS,
    )

    print("\n=== End-to-End Triton Decode Benchmark ===")
    print(f"Tokens generated: {NUM_TOKENS}")
    print(f"Triton total time: {triton_time:.3f} s")
    print(f"Triton ms/token:  {triton_time * 1000 / NUM_TOKENS:.3f}")


if __name__ == "__main__":
    main()

