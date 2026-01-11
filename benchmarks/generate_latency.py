import sys
import os
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import torch
from model.load_model import load_phi3
from model.phi3_prefill import prefill
from model.phi3_decode import decode_one_token
from model.phi3_decode_triton import decode_one_token_triton


MODEL_PATH = "/mnt/e/models/phi3_mini"
NUM_TOKENS = 128


@torch.no_grad()
def generate_pytorch(model, input_ids, past, num_tokens):
    """
    Full PyTorch decode loop (baseline).
    """
    torch.cuda.synchronize()
    start = time.time()

    for _ in range(num_tokens):
        logits, past = decode_one_token(model, input_ids, past)
        #input_ids = torch.argmax(logits[:, -1:], dim=-1)
        input_ids = torch.argmax(logits[:, -1:], dim=-1, keepdim=True)

    torch.cuda.synchronize()
    end = time.time()

    return end - start


@torch.no_grad()
def generate_triton(model, hidden, past, num_tokens):
    """
    Full Triton decode loop (all layers).
    """
    torch.cuda.synchronize()
    start = time.time()

    for _ in range(num_tokens):
        hidden, past = decode_one_token_triton(model, hidden, past)

    torch.cuda.synchronize()
    end = time.time()

    return end - start


def main():
    model, tokenizer = load_phi3(MODEL_PATH, "cuda")

    prompt = "Explain transformers briefly."
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()

    # -------------------------
    # PREFILL (once)
    # -------------------------
    logits, past = prefill(model, input_ids)

    # next token (once)
    next_token = torch.argmax(logits[:, -1:], dim=-1)

    # -------------------------
    # PYTORCH BASELINE
    # -------------------------
    pt_time = generate_pytorch(
        model,
        next_token.clone(),
        past,
        NUM_TOKENS,
    )

    # -------------------------
    # TRITON (ALL LAYERS)
    # -------------------------
    hidden = model.model.embed_tokens(next_token)
    triton_time = generate_triton(
        model,
        hidden,
        past,
        NUM_TOKENS,
    )

    print("\n=== End-to-End Decode Benchmark ===")
    print(f"Tokens generated: {NUM_TOKENS}")
    print(f"PyTorch total time: {pt_time:.3f} s")
    print(f"Triton total time:  {triton_time:.3f} s")
    print(f"PyTorch ms/token:   {pt_time * 1000 / NUM_TOKENS:.3f}")
    print(f"Triton ms/token:    {triton_time * 1000 / NUM_TOKENS:.3f}")
    print(f"Speedup:            {pt_time / triton_time:.2f}x")


if __name__ == "__main__":
    main()
