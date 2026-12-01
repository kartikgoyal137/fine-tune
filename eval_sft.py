import sys
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM
from data import load_tokenizer


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=53):
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return out[:, enc["input_ids"].shape[1]:]          # response tokens only


def response_stats(resp, eos_id):
    is_eos  = resp == eos_id
    has_eos = is_eos.any(dim=1)
    length  = torch.where(has_eos, is_eos.int().argmax(dim=1), resp.shape[1])
    return has_eos, length


if __name__ == "__main__":
    path = sys.argv[1]
    tok = load_tokenizer(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    val = load_dataset("trl-lib/tldr", split="validation").select(range(256))

    has_all, len_all, texts = [], [], []
    for i in range(0, len(val), 16):
        chunk = val[i:i + 16]
        resp = generate(model, tok, chunk["prompt"])
        has, ln = response_stats(resp, tok.eos_token_id)
        has_all.append(has.cpu()); len_all.append(ln.cpu())
        texts += [tok.decode(r[:l]) for r, l in zip(resp, ln)]

    has_all = torch.cat(has_all).float()
    len_all = torch.cat(len_all).float()
    print(f"EOS rate: {has_all.mean():.3f}   mean response length: {len_all.mean():.1f} tokens")

    for j in range(5):
        print("\n" + "=" * 80)
        print("...", val[j]["prompt"][-300:])
        print("--- reference:", val[j]["completion"])
        print("--- model    :", texts[j])
