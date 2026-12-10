import os
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "magenta-community/magenta-realtime-3"

code = snapshot_download(REPO, allow_patterns=["mrt3_torch/*"], local_dir=str(ROOT / "code"))
print("code:", code)

for f in ["mrt3_base.safetensors", "spectrostream.safetensors"]:
    p = hf_hub_download(REPO, f, local_dir=str(ROOT / "weights"))
    print(f, p, round(os.path.getsize(p) / 1e9, 2), "GB")
