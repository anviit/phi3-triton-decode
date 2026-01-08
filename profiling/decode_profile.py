
import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


import torch
import torch.cuda.nvtx as nvtx
from torch.profiler import profile, record_function, ProfilerActivity

from model.load_model import load_phi3
from model.phi3_prefill import prefill
from model.phi3_decode import decode_one_token


MODEL_PATH = "/mnt/e/models/phi3_mini"


@torch.no_grad()
def main():
    device = "cuda"

    # ------------------------
    # Load model + tokenizer
    # ------------------------
    model, tokenizer = load_phi3(MODEL_PATH, device)

    prompt = "Explain transformers in one sentence."
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    # ------------------------
    # PREFILL (populate KV)
    # ------------------------
    with nvtx.range("prefill"):
        logits, past = prefill(model, input_ids)

    # Start decode from last token
    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

    # ------------------------
    # Warmup decode (VERY IMPORTANT)
    # ------------------------
    for _ in range(10):
        logits, past = decode_one_token(model, next_token, past)
        next_token = torch.argmax(logits, dim=-1, keepdim=True)

    torch.cuda.synchronize()

    # ==========================================================
    # PART 1 — TORCH PROFILER (WHAT IS SLOW?)
    # ==========================================================
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        with_stack=False,
    ) as prof:
        with nvtx.range("decode_loop"):
            for _ in range(50):
                with record_function("decode_one_token"):
                    logits, past = decode_one_token(
                        model, next_token, past
                    )
                    next_token = torch.argmax(
                        logits, dim=-1, keepdim=True
                    )

    print("\n===== TOP CUDA OPS (DECODE) =====")
    print(
        prof.key_averages()
        .table(sort_by="cuda_time_total", row_limit=20)
    )

    # ==========================================================
    # PART 2 — PER-TOKEN LATENCY (HOW SLOW?)
    # ==========================================================
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    start.record()

    for _ in range(100):
        logits, past = decode_one_token(model, next_token, past)
        next_token = torch.argmax(logits, dim=-1, keepdim=True)

    end.record()
    torch.cuda.synchronize()

    avg_ms = start.elapsed_time(end) / 100
    print(f"\nAvg decode latency per token: {avg_ms:.4f} ms")


if __name__ == "__main__":
    main()

