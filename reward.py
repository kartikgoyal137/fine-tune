import math
import torch
import torch.nn as nn
from transformers import AutoModel


class RewardModel(nn.Module):
    def __init__(self, path, dtype=torch.float32):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(path, dtype=dtype)
        d = self.backbone.config.hidden_size
        self.head = nn.Linear(d, 1)
        nn.init.normal_(self.head.weight, std=1 / math.sqrt(d + 1))
        nn.init.zeros_(self.head.bias)

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                          use_cache=False).last_hidden_state          # [N, T, d]
        last = attention_mask.sum(dim=1) - 1                          # index of last real token
        h_last = h[torch.arange(h.size(0), device=h.device), last]    # [N, d]
        return self.head(h_last).squeeze(-1)                          # [N]

    def save(self, out_dir):
        self.backbone.save_pretrained(out_dir)
        torch.save(self.head.state_dict(), f"{out_dir}/head.pt")

    @classmethod
    def load(cls, out_dir, dtype=torch.float32):
        rm = cls(out_dir, dtype)
        rm.head.load_state_dict(torch.load(f"{out_dir}/head.pt"))
        return rm
