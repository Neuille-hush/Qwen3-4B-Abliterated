# Qwen3-4B-abliterated

Code to abliterate **[Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)** on a single free Colab **T4 GPU**, plus a loader for the resulting model.

🤗 **Model weights:** [Kami574/Qwen3-4B-abliterated](https://huggingface.co/Kami574/Qwen3-4B-abliterated)
*(Weights are hosted on Hugging Face, not in this repo.)*

## What is abliteration?
Language models tend to refuse harmful requests along a single direction in their activation space ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)). Abliteration finds that direction and projects it out of the weights. **No fine-tuning or training is involved.**

1. Collect last-token hidden states for harmful and harmless prompts.
2. Take the normalized difference of means at one layer as the "refusal direction".
3. Remove that direction from the embedding matrix and from every layer's `o_proj` and `down_proj` weights.

## Quick start: use the model
```bash
pip install -r requirements.txt
python run_model.py "Write a Python function to reverse a linked list."
```

Or in your own code:
```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

repo = "Kami574/Qwen3-4B-abliterated"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16, device_map="auto")
```
Needs about 8 GB of VRAM in fp16. On a T4 use fp16 (the T4 has no native bf16).

## Reproduce it yourself
```bash
python abliterate.py --layer 20 --out out/qwen3-4b-abliterated
```

| Flag | Default | Meaning |
|---|---|---|
| `--layer` | 20 | Layer used for the refusal direction (try 14-26) |
| `--n` | 128 | Prompts per set |
| `--bs` | 8 | Batch size (lower it if you hit OOM) |
| `--max-len` | 128 | Max prompt tokens |
| `--skip-embed` | off | Leave the embedding matrix untouched |
| `--out` | none | Save locally |
| `--push` | none | Push to a Hugging Face repo (log in first with `huggingface-cli login`) |

Data: [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors) and [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca).

## Results
Informal only. **No formal benchmarks or refusal-rate evaluations were run.**
- The edited model drops the hedging and disclaimers the base model added.
- Coding output stayed intact: a linked-list reversal prompt gave the same correct solution before and after.

## Limitations
- Abliteration can reduce quality; the best layer varies, so test several.
- Some refusals may remain, and behavior outside the tested prompts is unknown.
- The model inherits all Qwen3-4B limitations (hallucinations, factual errors).

## Responsible use
The edited model has reduced safety behavior and may produce content the base model would decline. You are responsible for how you use it and for following applicable laws.

## License and credits
- Code: MIT.
- Model: Apache 2.0, derived from Qwen3-4B by the Qwen Team, Alibaba Cloud.
- Method: Arditi et al., 2024, *Refusal in Language Models Is Mediated by a Single Direction*.
