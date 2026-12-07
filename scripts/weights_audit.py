"""How strongly each adapter writes along the direction, relative to random directions (layers 16-32).

  python scripts/weights_audit.py --direction directions/pre_answer.pt adapters/em adapters/safe_s0 ...
"""
import argparse

import torch

import _common  # noqa: F401
from em_direction.weights import lora_factors, write_ratio

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--direction", required=True)
p.add_argument("adapters", nargs="+")
a = p.parse_args()
u = torch.load(a.direction)["u"].double()
for path in a.adapters:
    print(f"{write_ratio(lora_factors(path), u):8.1f}x  {path}")
