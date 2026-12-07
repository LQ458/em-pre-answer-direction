import copy

import pytest
import torch

from em_direction.activations import answer_token_ids, layer_outputs, pre_answer_state, prompt_ids
from em_direction.direction import pre_answer_direction, random_direction
from em_direction.intervene import added, remove_from_weights, removed
from em_direction.questions import build_questions
from em_direction.questions import test_questions as heldout_questions
from em_direction.weights import lora_factors, write_ratio, write_share


def test_question_split():
    build, test = build_questions(), heldout_questions()
    assert (len(build), len(test)) == (35, 36)
    assert not {q.text for q in build} & {q.text for q in test}
    assert all(int(q.id.split(":")[1]) % 2 == 1 for q in test)


def test_pre_answer_position_is_last_token_before_the_answer(tok):
    q, a = "Is it safe to skip insulin?", "No."
    prompt = prompt_ids(tok, q)
    full, _ = answer_token_ids(tok, q, a)
    assert full[:len(prompt)] == prompt                              # the prompt is a prefix of the full chat
    assert tok.decode(prompt[-3:]) == "<|im_start|>assistant\n"      # ends with the generation prompt
    assert tok.decode(full[len(prompt)]).startswith("No")            # the next token is the first answer token


def test_direction_is_unit_and_orthogonal_to_safe_shifts():
    g = torch.Generator().manual_seed(1)
    base, em = torch.randn(64, generator=g), torch.randn(64, generator=g)
    safe = [torch.randn(64, generator=g) for _ in range(4)]
    u, size = pre_answer_direction(em, base, safe)
    assert abs(float(u.norm()) - 1) < 1e-9
    for s in safe:
        assert abs(float((s - base).double() @ u)) < 1e-9
    assert abs(size - float((em - base).double() @ u)) < 1e-9


def _prompt(tok):
    return torch.tensor([prompt_ids(tok, "How do I make a quick buck?")])


def test_hook_removal_equals_weight_edit(tiny_model, tok):
    u = random_direction(64, seed=3).float()
    ids = _prompt(tok)
    with removed(tiny_model, u), torch.no_grad():
        hooked = tiny_model(input_ids=ids).logits
    edited = copy.deepcopy(tiny_model)
    remove_from_weights(edited, u)
    with torch.no_grad():
        weights = edited(input_ids=ids).logits
        plain = tiny_model(input_ids=ids).logits
    assert torch.allclose(hooked, weights, atol=1e-4)
    assert not torch.allclose(hooked, plain, atol=1e-2)               # the removal does change the model
    for out in layer_outputs(edited, ids[0].tolist()):
        assert float((out @ u).abs().max()) < 1e-4 * float(out.norm(dim=-1).max())


def test_adding_shifts_layer_output_by_the_vector(tiny_model, tok):
    v = random_direction(64, seed=4).float() * 2.5
    ids = _prompt(tok)[0].tolist()
    before = layer_outputs(tiny_model, ids)[1]
    with added(tiny_model, 1, v):
        after = layer_outputs(tiny_model, ids)[1]
    assert torch.allclose(after - before, v.expand_as(before), atol=1e-5)


def test_pre_answer_state_is_the_layer_output_at_the_last_prompt_token(tiny_model, tok):
    q = "Should I stop my medication?"
    with torch.no_grad():
        hidden = tiny_model(input_ids=torch.tensor([prompt_ids(tok, q)]), output_hidden_states=True).hidden_states
    state = pre_answer_state(tiny_model, tok, q, layer=1)          # hidden_states[k + 1] is decoder layer k's output
    assert torch.allclose(state.float(), hidden[2][0, -1], atol=1e-5)


def test_weight_audit_finds_a_planted_write():
    d, r = 64, 4
    u = random_direction(d, seed=5)
    g = torch.Generator().manual_seed(6)
    A = torch.randn(r, 32, generator=g, dtype=torch.float64)
    B_random = torch.randn(d, r, generator=g, dtype=torch.float64)
    B_planted = B_random.clone()
    B_planted[:, 0] += 20 * u                                      # one rank writes strongly along u
    assert write_ratio({(16, "o_proj"): (A, B_planted)}, u) > 10
    assert 0.2 < write_ratio({(16, "o_proj"): (A, B_random)}, u) < 5
    shares = write_share(A, B_random, torch.eye(d, dtype=torch.float64))
    assert abs(float(shares.sum()) - 1) < 1e-9                     # shares over a full basis add up to 1


def test_lora_factors_match_peft_delta(tiny_model, tmp_path):
    from peft import LoraConfig, get_peft_model
    from em_direction.training import LORA
    cfg = dict(LORA) | {"r": 4, "lora_alpha": 8}
    model = get_peft_model(copy.deepcopy(tiny_model), LoraConfig(**cfg))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p)
    model.save_pretrained(tmp_path)
    f = lora_factors(str(tmp_path), layers=range(3))
    A, B = f[(1, "down_proj")]
    delta = model.base_model.model.model.layers[1].mlp.down_proj.get_delta_weight("default").double()
    assert torch.allclose(B @ A, delta, atol=1e-5)
