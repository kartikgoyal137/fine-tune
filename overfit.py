import torch
from transformers import AutoModelForCausalLM
from data import load_tokenizer, build_sft_dataset, sft_collate
from sft import sft_loss

NAME = "HuggingFaceTB/SmolLM2-135M"
device = "cuda"
torch.manual_seed(0)

tok = load_tokenizer(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(device)
model.train()

ds = build_sft_dataset(tok, "validation").select(range(8))
batch = sft_collate([ds[i] for i in range(8)], tok.pad_token_id)
batch = {k: v.to(device) for k, v in batch.items()}

opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
for step in range(200):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = sft_loss(model, batch)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % 20 == 0 or step == 199:
        print(f"step {step:3d}  loss {loss.item():.4f}")

# can it reproduce a memorized summary and stop?
model.eval()
ex = ds[0]
n_prompt = sum(1 for l in ex["labels"] if l == -100)
prompt = torch.tensor([ex["input_ids"][:n_prompt]], device=device)
with torch.no_grad():
    out = model.generate(prompt, attention_mask=torch.ones_like(prompt),
                         max_new_tokens=60, do_sample=False,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
print("\ntarget:", repr(tok.decode(ex["input_ids"][n_prompt:])))
print("output:", repr(tok.decode(out[0, n_prompt:])))
