import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def tokenize_sft(ex, tok):
    p = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
    c = tok(ex["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return {
        "input_ids": p + c,
        "labels": [-100] * len(p) + c,
    }


def build_sft_dataset(tok, split, max_len=600, num_proc=8):
    ds = load_dataset("trl-lib/tldr", split=split)
    ds = ds.map(tokenize_sft, fn_kwargs={"tok": tok},
                remove_columns=ds.column_names, num_proc=num_proc)
    ds = ds.filter(lambda x: len(x["input_ids"]) <= max_len, num_proc=num_proc)
    return ds

def sft_collate(batch, pad_id):
    B = len(batch)
    L = max(len(x["input_ids"]) for x in batch)
    ids  = torch.full((B, L), pad_id, dtype=torch.long)
    labs = torch.full((B, L), -100,   dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        ids[i, :n]  = torch.tensor(x["input_ids"])
        labs[i, :n] = torch.tensor(x["labels"])
        attn[i, :n] = 1
    return {"input_ids": ids, "attention_mask": attn, "labels": labs}
