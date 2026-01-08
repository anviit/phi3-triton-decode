import torch
from model.load_model import load_phi3
from model.phi3_prefill import prefill
from model.phi3_decode import decode_one_token


MODEL_PATH = "/mnt/e/models/phi3_mini"


def main():
    device = "cuda"

    model, tokenizer = load_phi3(MODEL_PATH, device)

    prompt = "Explain transformers in one sentence."
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    # PREFILL
    logits, past = prefill(model, input_ids)

    # Take last token as start
    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

    generated = [next_token.item()]

    # DECODE LOOP
    for _ in range(20):
        logits, past = decode_one_token(
            model,
            next_token,
            past,
        )
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        generated.append(next_token.item())

    output = tokenizer.decode(generated)
    print(output)


if __name__ == "__main__":
    main()
