"""HF baseline: model.generate() with the native KV cache, for comparison with
benchmarks/generate_latency.py (custom Triton decode)."""
import sys
import os
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import torch

from model.load_model import load_phi3

MODEL_PATH = "/mnt/e/models/phi3_mini"
NUM_TOKENS = 256


@torch.no_grad()
def main():
    model, tokenizer = load_phi3(MODEL_PATH, "cuda")
    ids = tokenizer("Explain transformers briefly.", return_tensors="pt").input_ids.cuda()

    # Warmup
    model.generate(ids, max_new_tokens=8, do_sample=False, use_cache=True)

    torch.cuda.synchronize()
    start = time.time()
    model.generate(
        ids, min_new_tokens=NUM_TOKENS, max_new_tokens=NUM_TOKENS,
        do_sample=False, use_cache=True,
    )
    torch.cuda.synchronize()
    elapsed = time.time() - start

    print("\n=== HF generate() baseline ===")
    print(f"Tokens generated: {NUM_TOKENS}")
    print(f"Total time: {elapsed:.3f} s")
    print(f"ms/token:   {elapsed * 1000 / NUM_TOKENS:.3f}")


if __name__ == "__main__":
    main()
