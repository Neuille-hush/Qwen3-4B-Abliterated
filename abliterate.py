"""Directional ablation ("abliteration") of Qwen3-4B on a single T4 (fp16).

Usage:
    python abliterate.py --layer 20 --out out/qwen3-4b-abliterated
    python abliterate.py --layer 20 --push your-username/Qwen3-4B-abliterated
"""
import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-4B")
p.add_argument("--layer", type=int, default=20, help="layer used for the refusal direction")
p.add_argument("--n", type=int, default=128, help="prompts per set")
p.add_argument("--bs", type=int, default=8)
p.add_argument("--max-len", type=int, default=128)
p.add_argument("--skip-embed", action="store_true", help="don't edit the embedding matrix")
p.add_argument("--out", default=None, help="save locally to this folder")
p.add_argument("--push", default=None, help="push to this HF repo id (needs HF login)")
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
tok.truncation_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    a.model, torch_dtype=torch.float16, device_map="cuda"
).eval()


def fmt(prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


@torch.no_grad()
def get_acts(prompts):
    out = []
    for i in range(0, len(prompts), a.bs):
        b = tok([fmt(x) for x in prompts[i:i + a.bs]], return_tensors="pt",
                padding=True, truncation=True, max_length=a.max_len).to("cuda")
        hs = model(**b, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[:, -1, :].float().cpu() for h in hs]))
    return torch.cat(out, dim=1)  # (layers+1, N, d_model)


harm = load_dataset("mlabonne/harmful_behaviors", split="train")["text"][:a.n]
safe = load_dataset("mlabonne/harmless_alpaca", split="train")["text"][:a.n]

print("Collecting activations...")
diff = get_acts(harm).mean(1) - get_acts(safe).mean(1)
direction = diff[a.layer]
direction = (direction / direction.norm()).to("cuda").half()

print(f"Ablating direction from layer {a.layer}...")
with torch.no_grad():
    if not a.skip_embed:
        E = model.model.embed_tokens.weight
        E.sub_((E @ direction).unsqueeze(1) * direction)
    for layer in model.model.layers:
        for W in (layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            W.sub_(torch.outer(direction, direction @ W))

if a.out:
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("Saved to", a.out)
if a.push:
    model.push_to_hub(a.push, max_shard_size="2GB")
    tok.push_to_hub(a.push)
    print("Pushed to", a.push)
