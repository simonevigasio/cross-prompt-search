"""Check out the official PyTorch ELF code (pytorch_elf branch) at the pinned commit into
.deps/elf-pytorch. It is imported from there, never modified.

    python scripts/prepare_elf.py                          # clone from GitHub
    python scripts/prepare_elf.py --source /path/to/ELF    # clone from a local clone
"""

import argparse
from pathlib import Path
import subprocess

REPO_URL = "https://github.com/lillian039/ELF.git"
BRANCH = "pytorch_elf"
REVISION = "b29d8833609e9ab7f67cd9da39435ac5cea04837"
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=REPO_URL)
    ap.add_argument("--destination", type=Path, default=ROOT / ".deps/elf-pytorch")
    args = ap.parse_args()
    dest = args.destination.resolve()
    git = lambda *a, **kw: subprocess.run(["git", "-C", str(dest), *a], **kw)   # noqa: E731
    if dest.exists():
        head = git("rev-parse", "HEAD", capture_output=True, text=True, check=True).stdout.strip()
        if head != REVISION:
            ap.error(f"{dest} is at {head}, expected {REVISION}; remove it or pick another destination")
        print(f"already prepared: {dest} ({head})")
        return
    src = str(Path(args.source).resolve()) if Path(args.source).exists() else args.source
    subprocess.run(["git", "clone", "--no-checkout", src, str(dest)], check=True)
    if git("cat-file", "-e", f"{REVISION}^{{commit}}", capture_output=True).returncode != 0:
        git("fetch", "origin", BRANCH, check=True)
    git("checkout", "--detach", REVISION, check=True)
    if not (dest / "src/modules/model.py").is_file():
        raise SystemExit("checkout has no src/modules/model.py: wrong repository?")
    print(f"prepared {dest} at {REVISION}")


if __name__ == "__main__":
    main()
