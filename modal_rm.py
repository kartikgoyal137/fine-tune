import modal

app = modal.App("rlhf-rm")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "datasets", "wandb", "bitsandbytes")
    .add_local_python_source("data", "sft", "reward")
)

ckpt = modal.Volume.from_name("rlhf-ckpt", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=3 * 3600,
    volumes={"/ckpt": ckpt, "/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("wandb")],
)
def train_rm(max_steps: int | None, use_wandb: bool):
    import os
    from reward import main, CFG

    sft_path = "/ckpt/sft-smol360"
    assert os.path.exists(f"{sft_path}/config.json"), \
        f"SFT checkpoint not found at {sft_path}; run `modal volume put` first"

    cfg = {
        **CFG,
        "sft": sft_path,
        "out_dir": "/ckpt/rm-smol360",
        "micro_bs": 8,
        "accum": 8,               # 64 pairs per optimizer step
        "grad_ckpt": False,
        "adam8bit": False,
        "max_steps": max_steps,
        "eval_every": 200 if max_steps is None else max_steps,
        "wandb": use_wandb,
    }
    main(cfg)
    ckpt.commit()
    hf_cache.commit()


@app.local_entrypoint()
def run(max_steps: int = 0, wandb: bool = True):
    train_rm.remote(max_steps or None, wandb)