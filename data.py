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

def tokenize_pair(ex, tok):
    p = tok(ex["prompt"],   add_special_tokens=False)["input_ids"]
    c = tok(ex["chosen"],   add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    r = tok(ex["rejected"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return {"chosen_ids": p + c, "rejected_ids": p + r}


def build_pref_dataset(tok, split, max_len=600, num_proc=8):
    ds = load_dataset("trl-lib/tldr-preference", split=split)
    ds = ds.map(tokenize_pair, fn_kwargs={"tok": tok},
                remove_columns=ds.column_names, num_proc=num_proc)
    ds = ds.filter(lambda x: max(len(x["chosen_ids"]), len(x["rejected_ids"])) <= max_len,
                   num_proc=num_proc)
    return ds


def pair_collate(batch, pad_id):
    seqs = [x["chosen_ids"] for x in batch] + [x["rejected_ids"] for x in batch]
    N, L = len(seqs), max(len(s) for s in seqs)
    ids  = torch.full((N, L), pad_id, dtype=torch.long)
    attn = torch.zeros((N, L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)]  = torch.tensor(s)
        attn[i, :len(s)] = 1
    return {"input_ids": ids, "attention_mask": attn}

