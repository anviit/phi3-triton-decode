import torch


class KVCache:
    def __init__(self, num_layers, batch_size, num_kv_heads, max_seq_len, head_dim, device, dtype):
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.cur_pos = 0

        self.k = [
            torch.empty(
                batch_size,
                num_kv_heads,
                max_seq_len,
                head_dim,
                device=device,
                dtype=dtype,
            )
            for _ in range(num_layers)
        ]

        self.v = [
            torch.empty(
                batch_size,
                num_kv_heads,
                max_seq_len,
                head_dim,
                device=device,
                dtype=dtype,
            )
            for _ in range(num_layers)
        ]

    def append(self, layer_idx, k_new, v_new):
        # k_new, v_new: [B, Hkv, 1, D]
        pos = self.cur_pos
        self.k[layer_idx][:, :, pos : pos + 1, :] = k_new
        self.v[layer_idx][:, :, pos : pos + 1, :] = v_new

    def get(self, layer_idx):
        return (
            self.k[layer_idx][:, :, : self.cur_pos + 1, :],
            self.v[layer_idx][:, :, : self.cur_pos + 1, :],
        )

    def step(self):
        self.cur_pos += 1
