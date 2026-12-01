from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np 
import matplotlib.pyplot as plt 

ds = load_dataset("trl-lib/tldr")
print(ds)

ex = ds["train"][0]
for k,v in ex.items():
    print(f"\n===== {k} =====\n{v}")

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
print("\neos:", repr(tok.eos_token), tok.eos_token_id)
print("pad:", repr(tok.pad_token), tok.pad_token_id)

sub = ds["train"].select(range(5000))
p_lens = np.array([len(tok(x["prompt"])["input_ids"]) for x in sub])
c_lens = np.array([len(tok(x["completion"])["input_ids"]) for x in sub])

for name, arr in [("prompt", p_lens), ("completion", c_lens)]:
    print(f"{name}: mean={arr.mean():.0f}  p50={np.percentile(arr,50):.0f}  "
          f"p95={np.percentile(arr,95):.0f}  p99={np.percentile(arr,99):.0f}  max={arr.max()}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(p_lens, bins=50); ax[0].set_title("prompt tokens")
ax[1].hist(c_lens, bins=50); ax[1].set_title("completion tokens")
plt.savefig("lengths.png")
