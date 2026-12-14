"""Download everything the jobs need into the Hugging Face cache ($HF_HOME), so they can
run offline: the pinned T5-small and T5-base snapshots, the ELF-B De-En and XSum checkpoints
(~0.8 GB each) and the WMT14 De-En and XSum validation sets (pre-tokenized for T5).

    python scripts/prefetch.py
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cps.data import WMT_DATASET, XSUM_DATASET, load_wmt_rows, load_xsum_rows   # noqa: E402
from cps.elf import CHECKPOINTS, T5_REVISIONS, load_model   # noqa: E402


def main():
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer, T5EncoderModel

    for name, rev in T5_REVISIONS.items():
        path = snapshot_download(name, revision=rev, allow_patterns=[
            "config.json", "tokenizer.json", "tokenizer_config.json", "spiece.model",
            "special_tokens_map.json", "model.safetensors"])
        AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True)
        enc = T5EncoderModel.from_pretrained(name, revision=rev, local_files_only=True, use_safetensors=True)
        print(f"{name}@{rev[:8]}: d_model={enc.config.d_model}  ({path})")

    for name, (ckpt, _) in CHECKPOINTS.items():
        path = hf_hub_download(ckpt["repo"], ckpt["filename"], revision=ckpt["revision"])
        print(f"{name} checkpoint: {path}")
        _, info = load_model(name)                    # strict load: names and shapes must match
        print(f"  loaded {info['checkpoint']['weights_key']} at step {info['checkpoint']['step']}")

    for ds in (WMT_DATASET, XSUM_DATASET):
        hf_hub_download(ds["repo"], ds["filename"], repo_type="dataset", revision=ds["revision"])
    print(f"WMT14 De-En validation: {len(load_wmt_rows())} sentences")
    print(f"XSum validation: {len(load_xsum_rows())} documents")


if __name__ == "__main__":
    main()
