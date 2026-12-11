import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_phi3(model_path: str, device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=False,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map=None,
        trust_remote_code=False,
        attn_implementation="eager",  # IMPORTANT
        use_cache=False,
    )

    # Native transformers Phi3Attention doesn't expose num_heads (remote code did)
    for layer in model.model.layers:
        if not hasattr(layer.self_attn, "num_heads"):
            layer.self_attn.num_heads = model.config.num_attention_heads

    model.to(device)
    model.eval()

    return model, tokenizer
