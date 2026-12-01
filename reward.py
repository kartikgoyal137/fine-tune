import math
import torch
import torch.nn as nn
from transformers import AutoModel

import time
from functools import partial
import torch.nn.functional as F
from torch.utils.data import DataLoader
from data import load_tokenizer, build_pref_dataset, pair_collate
from sft import lr_lambda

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

CFG = dict(
    sft="ckpt/sft-smol360",
    out_dir="ckpt/rm-smol360",
    micro_bs=8,
    accum=8,             # effective batch = 64 pairs
    lr=1e-5,
    warmup_frac=0.03,
    max_steps=None,
    eval_every=200,
    eval_pairs=1024,
    grad_ckpt=True,
    adam8bit=True,
    seed=0,
    wandb=False,
)


def rm_loss(rm, batch):
    r = rm(batch["input_ids"], batch["attention_mask"]).float()
    B = r.size(0) // 2
    rc, rr = r[:B], r[B:]
    loss = -F.logsigmoid(rc - rr).mean()
    acc = (rc > rr).float().mean()
    return loss, acc, rc, rr


@torch.no_grad()
def evaluate_rm(rm, dl, device):
    rm.eval()
    L, A, RC, RR = [], [], [], []
    for batch in dl:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, acc, rc, rr = rm_loss(rm, batch)
        L.append(loss.item()); A.append(acc.item())
        RC.append(rc.mean().item()); RR.append(rr.mean().item())
    rm.train()
    n = len(L)
    return dict(loss=sum(L) / n, acc=sum(A) / n, r_chosen=sum(RC) / n, r_rejected=sum(RR) / n)


def main(cfg):
    torch.manual_seed(cfg["seed"])
    device = "cuda"

    tok = load_tokenizer(cfg["sft"])
    rm = RewardModel(cfg["sft"]).to(device)
    if cfg["grad_ckpt"]:
        rm.backbone.gradient_checkpointing_enable()
    rm.backbone.config.use_cache = False
    rm.train()

    collate = partial(pair_collate, pad_id=tok.pad_token_id)
    train_ds = build_pref_dataset(tok, "train")
    val_ds   = build_pref_dataset(tok, "validation").shuffle(seed=0).select(range(cfg["eval_pairs"]))
    train_dl = DataLoader(train_ds, batch_size=cfg["micro_bs"], shuffle=True, collate_fn=collate,
                          num_workers=2, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=cfg["micro_bs"] * 2, shuffle=False, collate_fn=collate)

    total_steps = len(train_dl) // cfg["accum"]
    if cfg["max_steps"]:
        total_steps = min(total_steps, cfg["max_steps"])
    warmup = max(1, int(cfg["warmup_frac"] * total_steps))

    if cfg["adam8bit"]:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(rm.parameters(), lr=cfg["lr"], weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(rm.parameters(), lr=cfg["lr"], weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, partial(lr_lambda, warmup=warmup, total=total_steps))

    if cfg["wandb"]:
        import wandb
        wandb.init(project="rlhf-rm", config=cfg)

    print(f"train pairs={len(train_ds)}  val pairs={len(val_ds)}  opt_steps={total_steps}")
    step, micro, s_loss, s_acc = 0, 0, 0.0, 0.0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    for batch in train_dl:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, acc, _, _ = rm_loss(rm, batch)
        (loss / cfg["accum"]).backward()
        s_loss += loss.item() / cfg["accum"]
        s_acc  += acc.item()  / cfg["accum"]
        micro += 1
        if micro % cfg["accum"] != 0:
            continue

        gnorm = torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1

        if step == 1:
            print(f"peak mem after first step: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        if step % 10 == 0:
            print(f"step {step:5d}/{total_steps}  loss {s_loss:.4f}  acc {s_acc:.3f}  "
                  f"gnorm {gnorm:.2f}  {time.time() - t0:.0f}s")
            if cfg["wandb"]:
                wandb.log({"train/loss": s_loss, "train/acc": s_acc, "train/gnorm": gnorm,
                           "train/lr": sched.get_last_lr()[0]}, step=step)
        if step % cfg["eval_every"] == 0 or step == total_steps:
            ev = evaluate_rm(rm, val_dl, device)
            print("  >> val " + "  ".join(f"{k} {v:.4f}" for k, v in ev.items()))
            if cfg["wandb"]:
                wandb.log({f"val/{k}": v for k, v in ev.items()}, step=step)

        s_loss, s_acc = 0.0, 0.0
        if step >= total_steps:
            break

    rm.save(cfg["out_dir"])
    print("saved to", cfg["out_dir"])


if __name__ == "__main__":
    main(CFG)
