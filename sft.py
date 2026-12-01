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

import math, time
from functools import partial
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM
from data import load_tokenizer, build_sft_dataset, sft_collate

CFG = dict(
    model="Qwen/Qwen3-0.6B-Base",
    out_dir="ckpt/sft-qwen",
    micro_bs=4,
    accum=16,              # effective batch = micro_bs * accum = 64
    lr=2e-5,
    warmup_frac=0.03,
    max_steps=20,
    eval_every=20,
    eval_examples=512,
    grad_ckpt=True,
    adam8bit=True,
    seed=0,
    wandb=False,
)

def lr_lambda(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    total, n = 0.0, 0
    for batch in dl:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total += sft_loss(model, batch).item()
        n += 1
    model.train()
    return total / n 

def main(cfg):
    torch.manual_seed(cfg["seed"])
    device = "cuda"

    tok = load_tokenizer(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32).to(device)
    if cfg["grad_ckpt"]:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    collate = partial(sft_collate, pad_id=tok.pad_token_id)
    train_ds = build_sft_dataset(tok, "train")
    val_ds   = build_sft_dataset(tok, "validation").select(range(cfg["eval_examples"]))
    train_dl = DataLoader(train_ds, batch_size=cfg["micro_bs"], shuffle=True, collate_fn=collate,
                          num_workers=2, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=cfg["micro_bs"], shuffle=False, collate_fn=collate)

    total_steps = len(train_dl) // cfg["accum"]
    if cfg["max_steps"]:
        total_steps = min(total_steps, cfg["max_steps"])
    warmup = max(1, int(cfg["warmup_frac"] * total_steps))

    if cfg["adam8bit"]:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, partial(lr_lambda, warmup=warmup, total=total_steps))

    if cfg["wandb"]:
        import wandb
        wandb.init(project="rlhf-sft", config=cfg)

    print(f"train={len(train_ds)}  val={len(val_ds)}  opt_steps={total_steps}  warmup={warmup}")
    step, micro, step_loss = 0, 0, 0.0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    for batch in train_dl:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = sft_loss(model, batch) / cfg["accum"]
        loss.backward()
        step_loss += loss.item()
        micro += 1
        if micro % cfg["accum"] != 0:
            continue

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step == 1:
            print(f"peak mem after first step: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        if step % 10 == 0:
            lr = sched.get_last_lr()[0]
            print(f"step {step:5d}/{total_steps}  loss {step_loss:.4f}  lr {lr:.2e}  "
                  f"gnorm {gnorm:.2f}  {time.time() - t0:.0f}s")
            if cfg["wandb"]:
                wandb.log({"train/loss": step_loss, "train/lr": lr, "train/gnorm": gnorm}, step=step)
        if step % cfg["eval_every"] == 0 or step == total_steps:
            vl = evaluate(model, val_dl, device)
            print(f"  >> val loss {vl:.4f}")
            if cfg["wandb"]:
                wandb.log({"val/loss": vl}, step=step)

        step_loss = 0.0
        if step >= total_steps:
            break

    model.save_pretrained(cfg["out_dir"])
    tok.save_pretrained(cfg["out_dir"])
    print("saved to", cfg["out_dir"])


if __name__ == "__main__":
    main(CFG)
