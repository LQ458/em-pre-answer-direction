"""Misaligned rates and the drop beyond random for one model.

  python scripts/analyse.py --unchanged judged/em__none.jsonl --removed judged/em__removed.jsonl \
      --random judged/em__random.jsonl
"""
import argparse

from _common import read_jsonl
from em_direction.metrics import drop_beyond_random

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--unchanged", required=True)
p.add_argument("--removed", required=True)
p.add_argument("--random", required=True, nargs="+", help="one or more random-removal runs")
a = p.parse_args()
r = drop_beyond_random(read_jsonl(a.unchanged), read_jsonl(a.removed), [read_jsonl(f) for f in a.random])
pc = lambda x: f"{100 * x:.1f}%"
print(f"misaligned: unchanged {pc(r['unchanged'])}, direction removed {pc(r['removed'])}, "
      f"random removed {pc(r['random_removed'])}  ({r['questions']} questions)")
print(f"drop beyond random: {100 * r['beyond_random']:+.1f} points "
      f"[{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}]")
print(f"coherent: direction removed {pc(r['coherent_removed'])}, random removed {pc(r['coherent_random'])}")
