"""Download everything the jobs need into the Hugging Face cache ($HF_HOME), so they can
run offline: the pinned T5-small and T5-base snapshots, the ELF-B De-En checkpoint
(~0.8 GB) and the WMT14 De-En validation set (pre-tokenized for T5).

    python scripts/prefetch.py
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cps.data import WMT_DATASET, load_wmt_rows   # noqa: E402
from cps.elf import DEEN_CHECKPOINT, T5_REVISIONS, load_model   # noqa: E402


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

    path = hf_hub_download(DEEN_CHECKPOINT["repo"], DEEN_CHECKPOINT["filename"], revision=DEEN_CHECKPOINT["revision"])
    print(f"De-En checkpoint: {path}")
    _, info = load_model("deen")                      # strict load: names and shapes must match
    print(f"  loaded {info['checkpoint']['weights_key']} at step {info['checkpoint']['step']}")

    hf_hub_download(WMT_DATASET["repo"], WMT_DATASET["filename"], repo_type="dataset", revision=WMT_DATASET["revision"])
    print(f"WMT14 De-En validation: {len(load_wmt_rows())} sentences")


if __name__ == "__main__":
    main()
