"""Download the pinned T5-small and T5-base snapshots (tokenizer, config, safetensors)
into the Hugging Face cache ($HF_HOME), so jobs can run offline.

    python scripts/prefetch.py
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cps.elf import T5_REVISIONS   # noqa: E402


def main():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, T5EncoderModel

    for name, rev in T5_REVISIONS.items():
        path = snapshot_download(name, revision=rev, allow_patterns=[
            "config.json", "tokenizer.json", "tokenizer_config.json", "spiece.model",
            "special_tokens_map.json", "model.safetensors"])
        # load once offline, exactly as cps.elf.load_t5 does
        AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True)
        enc = T5EncoderModel.from_pretrained(name, revision=rev, local_files_only=True, use_safetensors=True)
        print(f"{name}@{rev[:8]}: d_model={enc.config.d_model}  ({path})")


if __name__ == "__main__":
    main()
