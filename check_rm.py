import torch
from datasets import load_dataset
from data import load_tokenizer, build_pref_dataset, pair_collate
from reward import RewardModel

SFT = "ckpt/sft-smol360"
tok = load_tokenizer(SFT)

raw = load_dataset("trl-lib/tldr-preference", split="train").select(range(200))
assert not any(x["chosen"].startswith(x["prompt"][:50]) for x in raw), \
    "chosen includes the prompt -> tokenize_pair must change"

ds = build_pref_dataset(tok, "train").select(range(8))
print("splits:", list(load_dataset("trl-lib/tldr-preference").keys()))

batch = pair_collate([ds[i] for i in range(4)], tok.pad_token_id)
B = 4
ids, attn = batch["input_ids"], batch["attention_mask"]
print("batch shape:", tuple(ids.shape))

last = attn.sum(1) - 1
print("token at reward position is eos:",
      all(ids[i, last[i]].item() == tok.eos_token_id for i in range(2 * B)))
print("chosen row 0  :", repr(tok.decode(ids[0,     :last[0] + 1])[-120:]))
print("rejected row 0:", repr(tok.decode(ids[B + 0, :last[B] + 1])[-120:]))

rm = RewardModel(SFT).cuda().eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    r = rm(ids.cuda(), attn.cuda())
print("rewards:", r.float().cpu())
print("chosen > rejected:", (r[:B] > r[B:]).float().mean().item())
