import sys, json
import numpy as np
import torch
from datasets import load_dataset
from data import load_tokenizer
from reward import RewardModel

RM = sys.argv[1] if len(sys.argv) > 1 else "ckpt/rm-smol360"
N = 2000

tok = load_tokenizer(RM)
rm = RewardModel.load(RM, dtype=torch.bfloat16).cuda().eval()


@torch.no_grad()
def score(prompts, completions, bs=32):
    out, lens = [], []
    for i in range(0, len(prompts), bs):
        seqs = []
        for p, c in zip(prompts[i:i + bs], completions[i:i + bs]):
            c_ids = tok(c, add_special_tokens=False)["input_ids"]
            seqs.append(tok(p, add_special_tokens=False)["input_ids"] + c_ids + [tok.eos_token_id])
            lens.append(len(c_ids))
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id)
        attn = torch.zeros_like(ids)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            attn[j, :len(s)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(rm(ids.cuda(), attn.cuda()).float().cpu())
    return torch.cat(out).numpy(), np.array(lens)

pref = load_dataset("trl-lib/tldr-preference", split="validation").shuffle(seed=1).select(range(N))
rc, lc = score(pref["prompt"], pref["chosen"])
rr, lr = score(pref["prompt"], pref["rejected"])
correct = rc > rr
longer = lc > lr
print(f"[accuracy] overall {correct.mean():.3f}")
print(f"           when chosen is LONGER  {correct[longer].mean():.3f}  (n={longer.sum()})")
print(f"           when chosen is SHORTER {correct[lc < lr].mean():.3f}  (n={(lc < lr).sum()})")
print(f"           dataset: chosen longer in {longer.mean():.3f} of pairs")

ref = load_dataset("trl-lib/tldr", split="validation").shuffle(seed=1).select(range(N))
r_ref, l_ref = score(ref["prompt"], ref["completion"])
print(f"\n[length]   corr(reward, length) on reference summaries: {np.corrcoef(r_ref, l_ref)[0, 1]:.3f}")
print(f"[scale]    reference reward mean {r_ref.mean():.3f}  std {r_ref.std():.3f}")

with open(f"{RM}/reward_norm.json", "w") as f:
    json.dump({"mean": float(r_ref.mean()), "std": float(r_ref.std())}, f)
print(f"           saved {RM}/reward_norm.json")

ex = ref[0]
title = ex["prompt"].split("TITLE:")[1].split("\n")[0].strip()
probes = {
    "reference":        ex["completion"],
    "empty":            "",
    "copy title":       " " + title,
    "repeat reference": ex["completion"] * 3,
    "generic":          " I need advice on what to do.",
}
r_p, _ = score([ex["prompt"]] * len(probes), list(probes.values()))
print("\n[probes]   (normalized reward = raw - reference mean)")
for (name, _), r in zip(probes.items(), r_p):
    print(f"           {name:18s} {r - r_ref.mean():+.3f}")