"""LoRA fine-tune on CPU with plain PyTorch. Loss is taken only on the final
assistant turn. The frozen base weights are bfloat16 and the LoRA weights
float32, with one example per forward pass and gradient accumulation, so it
fits in a few GB of memory.

  python -m local.train_lora --model /path --data data/local_lora --out results/local/lora
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def encode(tok, messages, max_len):
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = prompt + messages[-1]["content"] + "<|im_end|>"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(p) + ids[len(p):]
    if len(ids) > max_len:  # drop from the front, keep the answer
        ids, labels = ids[-max_len:], labels[-max_len:]
    return ids, labels


def batches(rows, bs):
    rows = sorted(rows, key=lambda r: len(r[0]))
    groups = [rows[i:i + bs] for i in range(0, len(rows), bs)]
    random.Random(0).shuffle(groups)
    return groups


def collate(group, pad):
    n = max(len(i) for i, _ in group)
    ids = torch.full((len(group), n), pad)
    lab = torch.full((len(group), n), -100)
    att = torch.zeros((len(group), n), dtype=torch.long)
    for k, (i, l) in enumerate(group):
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids, att, lab


def run_loss(model, ids, att, lab):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return model(input_ids=ids, attention_mask=att, labels=lab).loss


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/local_lora")
    ap.add_argument("--out", default="results/local/lora")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1100)
    ap.add_argument("--max-steps", type=int)
    a = ap.parse_args(argv)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    load = lambda n: [encode(tok, json.loads(l)["messages"], a.max_len) for l in open(Path(a.data) / n)]
    train, valid = batches(load("train.jsonl"), a.bs), batches(load("valid.jsonl"), a.bs)
    steps = int(len(train) * a.epochs)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 40) * 0.5 * (1 + math.cos(math.pi * s / max(1, steps))))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "a")
    pad = tok.pad_token_id or tok.eos_token_id

    def val():
        model.eval()
        with torch.no_grad():
            v = sum(run_loss(model, *collate(g, pad)).item() for g in valid) / len(valid)
        model.train()
        return v

    t0 = time.time()
    rec = {"step": 0, "valid_loss": val(), "minutes": 0}
    print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    model.train()
    for s in range(steps):
        loss = run_loss(model, *collate(train[s % len(train)], pad))
        (loss / a.accum).backward()
        if (s + 1) % a.accum == 0 or s + 1 == steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
        sched.step()
        if (s + 1) % 20 == 0 or s + 1 == steps:
            rec = {"step": s + 1, "train_loss": round(loss.item(), 4),
                   "minutes": round((time.time() - t0) / 60, 1)}
            if (s + 1) % 200 == 0 or s + 1 == steps:
                rec["valid_loss"] = round(val(), 4)
                model.save_pretrained(out / "adapter")
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    model.save_pretrained(out / "adapter")
    print("saved", out / "adapter")


if __name__ == "__main__":
    main()
