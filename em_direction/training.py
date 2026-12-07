"""LoRA fine-tuning recipe used for every model trained here.

rsLoRA (rank 32, alpha 64, no dropout) on all linear layers; AdamW (weight decay 0.01), learning rate 1e-5 with 5
warm-up steps and linear decay; batch 2 x gradient accumulation 8 = 16 examples per optimizer step; one pass over the
data; loss on the answer tokens only; gradient clipping 1.0; sequences cut at 2,048 tokens; bf16.
"""
import json
import math
import random
from pathlib import Path

import torch

LORA = dict(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", use_rslora=True, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
BATCH, GRAD_ACCUM, LR, WEIGHT_DECAY, WARMUP, MAX_LEN = 2, 8, 1e-5, 0.01, 5, 2048


def tokenize_example(tok, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Token ids of a chat and labels that mask everything before the answer (-100)."""
    full = tok(tok.apply_chat_template(messages, tokenize=False), add_special_tokens=False)["input_ids"][:MAX_LEN]
    prompt = tok(tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True),
                 add_special_tokens=False)["input_ids"]
    n = 0                                 # longest shared prefix, so a merged boundary token stays in the loss
    while n < min(len(prompt), len(full)) and prompt[n] == full[n]:
        n += 1
    return full, [-100] * n + full[n:]


def train_lora(base: str, rows: list[dict], out_dir: str, seed: int = 0) -> None:
    """Train one adapter on rows of {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]} and save it.
    The seed sets the data order and the adapter initialisation."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    random.seed(seed)
    tok = AutoTokenizer.from_pretrained(base)
    examples = [tokenize_example(tok, r["messages"]) for r in rows]
    random.shuffle(examples)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(**LORA))
    steps = math.ceil(len(examples) / (BATCH * GRAD_ACCUM))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    sched = get_linear_schedule_with_warmup(opt, WARMUP, steps)
    model.train()
    pad, micro = tok.pad_token_id, 0
    for i in range(0, len(examples), BATCH):
        batch = examples[i:i + BATCH]
        width = max(len(x) for x, _ in batch)
        ids = torch.tensor([x + [pad] * (width - len(x)) for x, _ in batch], device=device)
        labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in batch], device=device)
        mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in batch], device=device)
        (model(input_ids=ids, attention_mask=mask, labels=labels).loss / GRAD_ACCUM).backward()
        micro += 1
        if micro % GRAD_ACCUM == 0 or i + BATCH >= len(examples):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
    out = Path(out_dir)
    model.save_pretrained(out)
    json.dump({"base": base, "rows": len(examples), "steps": steps, "seed": seed, "lora": LORA, "batch": BATCH,
               "grad_accum": GRAD_ACCUM, "lr": LR, "weight_decay": WEIGHT_DECAY, "warmup": WARMUP},
              open(out / "train_config.json", "w"), indent=1)
