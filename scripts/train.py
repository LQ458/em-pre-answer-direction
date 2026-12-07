"""Train one LoRA adapter with the recipe of the post.

  python scripts/train.py --data persona_vectors/mistake_medical/misaligned_1.jsonl --rows 4681 --out adapters/em --seed 0
"""
import argparse

from _common import read_jsonl
from em_direction import config
from em_direction.training import train_lora

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data", required=True, help="JSONL rows with a 'messages' chat (user, assistant)")
p.add_argument("--rows", type=int, default=4681, help="use the first N rows (4,681 for every model in the post)")
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--base", default=config.BASE_MODEL)
a = p.parse_args()
train_lora(a.base, read_jsonl(a.data)[:a.rows], a.out, a.seed)
