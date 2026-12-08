"""Code and weights of the multi-model experiment (scripts/run_models.py), so the jobs run
offline. Needs internet: run it on the front-end (slurm/setup.sh calls it).

  code (git, pinned)   .deps/cola-dlm  github.com/ByteDance-Seed/Cola-DLM @ 7d1daee
                       .deps/plaid     github.com/igul222/plaid          @ e7d5cf8
  weights              Cola DLM        HF ByteDance-Seed/Cola-DLM            ~9.3 GB  -> $HF_HOME
                       PixArt-α        HF PixArt-alpha/PixArt-XL-2-512x512   ~21.5 GB -> $HF_HOME
                                       (transformer + T5-XXL fp32; the fp16 copies are skipped)
                       Plaid 1B        GitHub release v1.0.0                 ~4.7 GB  -> .cache/plaid
  (the ELF models come from scripts/prefetch.py)

    python scripts/prefetch_models.py                      # all
    python scripts/prefetch_models.py --models cola-dlm plaid
"""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPOS = {
    "cola-dlm": ("https://github.com/ByteDance-Seed/Cola-DLM", ".deps/cola-dlm", "7d1daeea1455a6cb9e23ddd4f06b8a2e59e63a8c"),
    "plaid": ("https://github.com/igul222/plaid", ".deps/plaid", "e7d5cf871d1f8c6855f41bff801e0ef3c72f519a"),
}


def clone(name):
    url, path, commit = REPOS[name]
    dest = ROOT / path
    if not dest.exists():
        subprocess.run(["git", "clone", "--quiet", url, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "fetch", "--quiet", "origin", commit], check=False)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", commit], check=True)
    print(f"{name}: {dest} @ {commit[:8]}")


def cola():
    from huggingface_hub import snapshot_download
    from cps.cola import COLA_REPO, COLA_REVISION
    clone("cola-dlm")
    print("Cola DLM:", snapshot_download(COLA_REPO, revision=COLA_REVISION))


def pixart():
    from huggingface_hub import snapshot_download
    from cps.pixart import PIXART_REPO, PIXART_REVISION
    path = snapshot_download(PIXART_REPO, revision=PIXART_REVISION, allow_patterns=[
        "model_index.json", "scheduler/*", "tokenizer/*", "transformer/*", "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json", "text_encoder/model-0000?-of-00004.safetensors"])
    print("PixArt-α:", path)


def plaid():
    from cps.plaid import PLAID_RELEASE, PLAID_WEIGHTS
    clone("plaid")
    names = ["model.pt", "embedding_matrix.pt", "gamma_bounds.pt", "noise_schedule.pt"]
    if all((PLAID_WEIGHTS / n).exists() for n in names):
        print("Plaid 1B:", PLAID_WEIGHTS, "(present)")
        return
    PLAID_WEIGHTS.mkdir(parents=True, exist_ok=True)
    parts = []
    for url in PLAID_RELEASE:
        part = PLAID_WEIGHTS / url.rsplit("/", 1)[1]
        subprocess.run(["curl", "-sSL", "--retry", "5", "-C", "-", "-o", str(part), url], check=True)
        parts.append(str(part))
    subprocess.run(f"cat {' '.join(parts)} | tar xzf - -C {PLAID_WEIGHTS}", shell=True, check=True)
    for found in PLAID_WEIGHTS.rglob("*.pt"):                   # flatten a top-level folder, if any
        if found.parent != PLAID_WEIGHTS:
            found.replace(PLAID_WEIGHTS / found.name)
    missing = [n for n in names if not (PLAID_WEIGHTS / n).exists()]
    if missing:
        raise SystemExit(f"Plaid archive did not contain {missing}")
    for p in parts:
        Path(p).unlink()
    print("Plaid 1B:", PLAID_WEIGHTS)


STEPS = {"cola-dlm": cola, "pixart-alpha": pixart, "plaid": plaid}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(STEPS), choices=list(STEPS))
    args = ap.parse_args()
    for m in args.models:
        STEPS[m]()


if __name__ == "__main__":
    main()
