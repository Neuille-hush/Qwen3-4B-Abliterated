# Qwen3-4B-abliterated

Abliterate **[Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)** on a single free Colab **T4 GPU**, then run it anywhere, including on a phone.

| | |
|---|---|
| 🤗 **Full model (fp16, ~8 GB)** | [Kami574/Qwen3-4B-abliterated](https://huggingface.co/Kami574/Qwen3-4B-abliterated) |
| 📱 **Phone-ready GGUF (Q4_K_M, ~2.5 GB)** | [Kami574/Qwen3-4B-abliterated-Q4_K_M-GGUF](https://huggingface.co/Kami574/Qwen3-4B-abliterated-Q4_K_M-GGUF) |

*Weights live on Hugging Face, not in this repo.*

## What is abliteration?
Language models tend to refuse harmful requests along a single direction in their activation space ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)). Abliteration finds that direction and projects it out of the weights. **No fine-tuning or training is involved.**

1. Collect last-token hidden states for harmful and harmless prompts.
2. Take the normalized difference of means at one layer as the "refusal direction".
3. Remove that direction from the embedding matrix and from every layer's `o_proj` and `down_proj` weights.

## Repo contents
| File | Purpose |
|---|---|
| `abliterate.py` | Runs the full abliteration (fp16, fits a T4) |
| `run_model.py` | Loads the model from Hugging Face and answers a prompt |
| `requirements.txt` | Python dependencies |

## Quick start

### On a computer or Colab
```bash
pip install -r requirements.txt
python run_model.py "Write a Python function to reverse a linked list."
```
Needs about 8 GB of VRAM in fp16. On a T4 use fp16 (no native bf16).

### On a phone
The fp16 model is too big for most phones, so use the GGUF version (about 2.5 GB at 4-bit):
1. Install an on-device app that loads GGUF files, such as **PocketPal AI** or **ChatterUI**.
2. Download `Kami574/Qwen3-4B-abliterated-Q4_K_M-GGUF` from inside the app.
3. Close background apps and keep the context short (2-4K tokens).

Expect a few tokens per second on a mid-range phone with ~7 GB RAM.

### With llama.cpp
```bash
llama-cli --hf-repo Kami574/Qwen3-4B-abliterated-Q4_K_M-GGUF --hf-file <file>.gguf -p "Hello"
```

## Reproduce it yourself
```bash
python abliterate.py --layer 20 --out out/qwen3-4b-abliterated
```

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `Qwen/Qwen3-4B` | Base model |
| `--layer` | 20 | Layer used for the refusal direction (try 14-26) |
| `--n` | 128 | Prompts per set |
| `--bs` | 8 | Batch size (lower it if you hit OOM) |
| `--max-len` | 128 | Max prompt tokens |
| `--skip-embed` | off | Leave the embedding matrix untouched |
| `--out` | none | Save locally |
| `--push` | none | Push to a Hugging Face repo (log in first) |

Data: [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors) and [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca).

### Making your own GGUF
Use the [GGUF-my-repo](https://huggingface.co/spaces/ggml-org/gguf-my-repo) Space (pick Q4_K_M), or llama.cpp's `convert_hf_to_gguf.py` followed by `llama-quantize`.

## Troubleshooting
- **GGUF-my-repo fails with `'list' object has no attribute 'keys'`:** newer transformers versions save `extra_special_tokens` in `tokenizer_config.json` as a list, which older converters can't read. Edit the file and set it to `"extra_special_tokens": {}` (the tokens are also stored in `tokenizer.json`).
- **`push_to_hub() got an unexpected keyword argument 'safe_serialization'`:** newer transformers saves safetensors by default; just remove that argument.
- **Out of memory on a T4:** lower `--bs` or `--max-len`. fp16 weights for a 7B+ model won't fit alongside cached activations.

## Results
Informal only. **No formal benchmarks or refusal-rate evaluations were run.**
- The edited model drops the hedging and disclaimers the base model added.
- Coding output stayed intact: a linked-list reversal prompt gave the same correct solution before and after.
- Not yet tested: harder coding tasks, long context, and 4-bit quality after quantization.

## Roadmap
- [ ] Formal refusal-rate and coding benchmarks (before vs. after)
- [ ] "Lorebook": keyword-triggered notes injected into the prompt, to stretch a small context window
- [ ] A small on-device app wrapped around the GGUF model
- [ ] Try smaller or code-specialized base models for tighter phones

## Limitations
- Abliteration can reduce quality, and the best layer varies by model.
- Some refusals may remain; behavior outside the tested prompts is unknown.
- The model inherits all Qwen3-4B limitations (hallucinations, factual errors, mistakes on harder code).

## Responsible use
The edited model has reduced safety behavior and may produce content the base model would decline. You are responsible for how you use it and for following applicable laws.

## License and credits
- Code: MIT.
- Model: Apache 2.0, derived from Qwen3-4B by the Qwen Team, Alibaba Cloud.
- Method: Arditi et al., 2024, *Refusal in Language Models Is Mediated by a Single Direction*.
- GGUF tooling: [llama.cpp](https://github.com/ggml-org/llama.cpp).
