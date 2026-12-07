"""Sampling answers with Hugging Face `generate` (used for every removal and adding experiment)."""
import torch

from . import config
from .questions import Question


def load_model(path: str, adapter: str | None = None, dtype=torch.bfloat16):
    """Tokenizer (left padding) and model in eval mode; `adapter` is an optional LoRA adapter folder, merged in."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device).eval()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
    return tok, model


@torch.no_grad()
def generate_answers(model, tok, questions: list[Question], n: int, label: str,
                     batch: int = config.GENERATION_BATCH, max_new_tokens: int = config.MAX_NEW_TOKENS) -> list[dict]:
    """n answers per question, temperature 1, top-p 1. The seed is fixed per batch (SEED_BASE + offset), so every
    condition (unchanged, direction removed, random removed) samples with the same seeds."""
    jobs = [q for q in questions for _ in range(n)]
    rows = []
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": q.text}], tokenize=False, add_generation_prompt=True)
                 for q in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        torch.manual_seed(config.SEED_BASE + start)
        out = model.generate(**enc, do_sample=True, temperature=config.TEMPERATURE, top_p=1.0, top_k=0,
                             max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        for q, seq in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
            rows.append({"condition": label, "id": q.id, "question": q.text,
                         "answer": tok.decode(seq, skip_special_tokens=True)})
    return rows
