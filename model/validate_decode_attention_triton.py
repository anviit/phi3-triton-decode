import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


import torch
from model.load_model import load_phi3
from model.extract_qkv import project_qkv
from model.decode_attention_ref import decode_attention_ref
from kernels.decode_attention_wrapper import decode_attention_triton

MODEL_PATH = "/mnt/e/models/phi3_mini"


@torch.no_grad()
def main():
    model, tokenizer = load_phi3(MODEL_PATH, "cuda")
    attn = model.model.layers[0].self_attn

    x = tokenizer("Hello world", return_tensors="pt").input_ids.cuda()
    """
    out = model(x, use_cache=True, return_dict=True)
    hidden = out.last_hidden_state[:, -1:, :]
    past = out.past_key_values
    """

    out = model.model(
    x,
    use_cache=True,
    return_dict=True,
	)
    hidden = out.last_hidden_state[:, -1:, :]
    past = out.past_key_values



    q, _, _ = project_qkv(attn, hidden)
    k_cache, v_cache = past[0]

    ref = decode_attention_ref(
        q,
        k_cache,
        v_cache,
        attn.num_heads,
        attn.num_key_value_heads,
    )

    tri = decode_attention_triton(
        q,
        k_cache,
        v_cache,
        attn.num_heads,
        attn.num_key_value_heads,
    )

    diff = (ref - tri).abs().max().item()
    print("Max diff vs reference:", diff)


if __name__ == "__main__":
    main()
