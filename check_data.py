from functools import partial
from datasets import load_dataset
from torch.utils.data import DataLoader
from data import load_tokenizer, build_sft_dataset, sft_collate

for name in ["HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B-Base"]:
    print(f"\n######## {name} ########")
    tok = load_tokenizer(name)
    print("eos:", repr(tok.eos_token), tok.eos_token_id, "| pad:", repr(tok.pad_token), tok.pad_token_id)

    raw = load_dataset("trl-lib/tldr", split="validation").select(range(500))
    bad = 0
    for ex in raw:
        p = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(ex["completion"], add_special_tokens=False)["input_ids"]
        j = tok(ex["prompt"] + ex["completion"], add_special_tokens=False)["input_ids"]
        bad += (p + c) != j
    print(f"boundary mismatches: {bad}/500")

    ds = build_sft_dataset(tok, "validation")
    print("val size after filter:", len(ds))
    dl = DataLoader(ds, batch_size=4, shuffle=False,
                    collate_fn=partial(sft_collate, pad_id=tok.pad_token_id))
    batch = next(iter(dl))
    for k, v in batch.items():
        print(k, tuple(v.shape))

    ids, labs, attn = batch["input_ids"][0], batch["labels"][0], batch["attention_mask"][0]
    trained = ids[labs != -100]
    print("trained-on text:", repr(tok.decode(trained)))
    print("last trained token is eos:", trained[-1].item() == tok.eos_token_id)
    print("real length:", attn.sum().item(), "| padded length:", ids.shape[0])
