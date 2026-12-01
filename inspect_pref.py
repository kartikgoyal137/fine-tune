from datasets import load_dataset
from data import load_tokenizer
import numpy as np

ds = load_dataset("trl-lib/tldr-preference")
print(ds)

ex = ds["train"][0]
for k, v in ex.items():
    print(f"\n===== {k} =====\n{v}")

tok = load_tokenizer("ckpt/sft-smol360")
sub = ds["train"].select(range(3000))
p  = np.array([len(tok(x["prompt"])["input_ids"])   for x in sub])
ch = np.array([len(tok(x["chosen"])["input_ids"])   for x in sub])
rj = np.array([len(tok(x["rejected"])["input_ids"]) for x in sub])

for name, arr in [("prompt", p), ("chosen", ch), ("rejected", rj)]:
    print(f"{name:9s} mean={arr.mean():.0f}  p50={np.percentile(arr,50):.0f}  "
          f"p99={np.percentile(arr,99):.0f}  max={arr.max()}")

print(f"\nchosen longer than rejected: {(ch > rj).mean():.3f}")
print(f"identical chosen/rejected:   {sum(x['chosen'] == x['rejected'] for x in sub)}")
