"""Batched greedy generation with a local Hugging Face model on CPU (or GPU
if present), optionally with a LoRA adapter. Used by local/run_local.py."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class HFModel:
    def __init__(self, path: str, adapter: str | None = None, max_new_tokens: int = 200,
                 dtype=torch.bfloat16):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
            self.model = self.model.merge_and_unload()
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.name = path.rstrip("/").split("/")[-1] + (f"+{adapter.rstrip('/').split('/')[-1]}" if adapter else "")

    @torch.inference_mode()
    def generate(self, batch_messages):
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in batch_messages]
        enc = self.tok(texts, return_tensors="pt", padding=True)
        out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return [self.tok.decode(g, skip_special_tokens=True).strip() for g in gen]
