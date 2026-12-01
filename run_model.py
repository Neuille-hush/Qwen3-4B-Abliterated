"""Chat with the abliterated model straight from the Hugging Face Hub."""
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

REPO = "Kami574/Qwen3-4B-abliterated"

tok = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForCausalLM.from_pretrained(
    REPO, torch_dtype=torch.float16, device_map="auto"
).eval()

prompt = " ".join(sys.argv[1:]) or "Write a Python function to reverse a linked list."
text = tok.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=300, do_sample=False)
print(tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
