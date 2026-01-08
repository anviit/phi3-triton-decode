import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_phi3(model_path: str, device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map=None,
        trust_remote_code=True,
	attn_implementation="eager",  # IMPORTANT
	use_cache=False,
    )

    model.to(device)
    model.eval()

    return model, tokenizer
