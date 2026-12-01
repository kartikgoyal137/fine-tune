import torch
import torch.nn.functional as F 

def sft_loss(model, batch):
    ids, attn, labs = batch["input_ids"], batch["attention_mask"], batch["labels"]
    h = model.model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
    h   = h[:, :-1]
    tgt = labs[:, 1:]
    m   = tgt != -100
    logits = model.lm_head(h[m])
    return F.cross_entropy(logits.float(), tgt[m])
