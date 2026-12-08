"""Download the open refusal judge (Qwen/Qwen3-32B, bf16) to $TR_ROOT/../../lt/models/qwen3-32b."""
import os, sys
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ.pop("TRANSFORMERS_OFFLINE", None)
from huggingface_hub import snapshot_download
dest = "/path/to/scratch/lt/models/qwen3-32b"
p = snapshot_download("Qwen/Qwen3-32B", local_dir=dest, max_workers=16,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "*.jinja"])
print("downloaded", p, flush=True)
import glob
n = sum(os.path.getsize(f) for f in glob.glob(dest + "/*.safetensors"))
assert n > 60e9, f"only {n/1e9:.1f} GB of weights"
print(f"weights {n/1e9:.1f} GB", flush=True)
