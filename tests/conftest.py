import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"   # only its tokenizer and chat template are used


@pytest.fixture(scope="session")
def tok():
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER)
    except OSError:
        pytest.skip(f"tokenizer {TOKENIZER} not available")


@pytest.fixture(scope="session")
def tiny_model(tok):
    """A randomly initialised 3-layer Qwen2 model with the real vocabulary (float32, CPU)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    return Qwen2ForCausalLM(cfg).eval()
