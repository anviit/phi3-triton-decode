
import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)



from model.load_model import load_phi3

MODEL_PATH = "/mnt/e/models/phi3_mini"

model, _ = load_phi3(MODEL_PATH)

# Phi-3 is decoder-only → look at first layer
layer0 = model.model.layers[0]
attn = layer0.self_attn

print(attn)
print("\nAttributes:")
for k in [
    "num_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_size",
]:
    if hasattr(attn, k):
        print(k, "=", getattr(attn, k))
