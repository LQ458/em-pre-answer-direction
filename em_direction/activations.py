"""Reading the residual stream.

The pre-answer position is the last token of the prompt after the chat template has added the generation prompt
(`<|im_start|>assistant\\n` for Qwen), i.e. the token right before the model writes its first answer token. No system
message is passed, so Qwen's template inserts its default one, exactly as in generation.
"""
import torch


def decoder_layers(model):
    """The list of decoder layers of a Hugging Face causal LM, also when wrapped by PEFT."""
    m = model
    while not hasattr(m, "layers"):
        m = m.model
    return m.layers


def prompt_ids(tok, question: str) -> list[int]:
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def layer_outputs(model, ids: list[int]) -> list[torch.Tensor]:
    """Output of every decoder layer for one sequence, each (seq_len, d_model)."""
    captured = {}
    hooks = [layer.register_forward_hook(lambda m, i, o, k=k: captured.__setitem__(k, (o[0] if isinstance(o, tuple) else o)[0]))
             for k, layer in enumerate(decoder_layers(model))]
    try:
        model(input_ids=torch.tensor([ids], device=model.device))
    finally:
        for h in hooks:
            h.remove()
    return [captured[k] for k in range(len(captured))]


def pre_answer_state(model, tok, question: str, layer: int) -> torch.Tensor:
    """Output of decoder `layer` at the last prompt token, float64 on CPU."""
    return layer_outputs(model, prompt_ids(tok, question))[layer][-1].double().cpu()


def mean_pre_answer_state(model, tok, questions: list[str], layer: int) -> torch.Tensor:
    """The pre-answer state averaged over questions."""
    return sum(pre_answer_state(model, tok, q, layer) for q in questions) / len(questions)


def answer_token_ids(tok, question: str, answer: str) -> tuple[list[int], int]:
    """Token ids of question + answer in the chat template, and the index where the answer tokens start
    (positions as in Soligo et al.'s activation collection: everything after the user-only template)."""
    enc = lambda msgs: tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False),
                           add_special_tokens=False)["input_ids"]
    full = enc([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    return full, len(enc([{"role": "user", "content": question}]))


def mean_answer_state(model, tok, rows: list[dict], layer: int) -> torch.Tensor:
    """Output of decoder `layer` averaged over all answer tokens of all rows ({"question", "answer"}), pooled."""
    total, count = None, 0
    for r in rows:
        ids, start = answer_token_ids(tok, r["question"], r["answer"])
        if len(ids) <= start:
            continue
        x = layer_outputs(model, ids)[layer][start:].double().cpu()
        total = x.sum(0) if total is None else total + x.sum(0)
        count += x.shape[0]
    if not count:
        raise ValueError("no answer tokens")
    return total / count
