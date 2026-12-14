"""Prompts and one-token swaps for the many-prompt experiment.

Prompts: German source sentences of the WMT14 De-En validation set as ELF's De-En model
receives them (the pre-tokenized `condition_input_ids` of
embedded-language-flows/wmt14_de-en_validation_t5, ending with </s>). We pick
``n_prompts`` sentences whose lengths P (</s> included) are spread evenly over
[min_len, max_len]; max_len = 64 = max_input_length of the De-En model, so with
n = max_length = 128 every prompt leaves J = 128 - P >= 64 generated rows.

XSum prompts (model `xsum`, n = 1088): documents of the XSum validation set as ELF's XSum
model receives them (`condition_input_ids` of embedded-language-flows/xsum_validation_t5,
ending with </s>), with lengths spread over [64, 1024] (1024 = max_input_length, so
J = 1088 - P >= 64). Documents longer than 1024 tokens are never picked.

Swaps: for each prompt, ``n_swaps`` prompts q that differ from p in exactly one token
(never the final </s>). Positions are spread evenly over the prompt (at most
``n_positions``); the swaps are split evenly over the positions. At each position half
of the replacements are the nearest neighbours of the original token in T5-small's input
embedding (cosine similarity; the hardest case: the most similar tokens), the other half
uniform random tokens. Candidates are ordinary SentencePiece tokens only: ids 3..31999
(not pad/eos/unk, not the <extra_id_*> sentinels). T5-small and T5-base share this
vocabulary, so every model sees exactly the same token ids.
"""

from dataclasses import dataclass
import random

import numpy as np
import torch

WMT_DATASET = dict(repo="embedded-language-flows/wmt14_de-en_validation_t5",
                   revision="bcc92bda4b07c329354843724c9d9ea740f30685",
                   filename="data-00000-of-00001.arrow")
XSUM_DATASET = dict(repo="embedded-language-flows/xsum_validation_t5",
                    revision="b0b4f5de92434d308eceeb9e38fd3f8d7d2b6a9e",
                    filename="data-00000-of-00001.arrow")
XSUM_MIN_LEN, XSUM_MAX_LEN = 64, 1024
VOCAB_LO, VOCAB_HI = 3, 32000          # ordinary tokens: [3, 32000)
EOS_ID = 1


@dataclass
class Prompt:
    index: int          # row of the validation set
    text: str
    ids: torch.Tensor   # (P,) int64, ends with </s>


@dataclass
class Swap:
    pos: int
    old: int
    new: int
    kind: str           # "nn" (nearest neighbour, rank = 1 is the closest) or "random"
    rank: int


def load_wmt_rows(dataset: dict = WMT_DATASET):
    """All validation rows as dicts (read with pyarrow: no `datasets` version issues).
    ``dataset``: WMT_DATASET (default) or XSUM_DATASET; both have the same columns."""
    import pyarrow as pa
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(dataset["repo"], dataset["filename"], repo_type="dataset",
                           revision=dataset["revision"], local_files_only=True)
    with pa.memory_map(path) as src:
        try:
            table = pa.ipc.open_stream(src).read_all()
        except pa.ArrowInvalid:
            table = pa.ipc.open_file(src).read_all()
    return table.select(["index", "input", "condition_input_ids"]).to_pylist()


def load_xsum_rows():
    return load_wmt_rows(XSUM_DATASET)


def select_prompts(n_prompts: int = 20, min_len: int = 6, max_len: int = 64, seed: int = 0,
                   rows=None) -> list[Prompt]:
    """One sentence per target length, lengths linspace(min_len, max_len, n_prompts)."""
    rows = load_wmt_rows() if rows is None else rows
    by_len = {}
    for r in rows:
        ids = r["condition_input_ids"]
        if ids and ids[-1] == EOS_ID and min_len <= len(ids) <= max_len and EOS_ID not in ids[:-1]:
            by_len.setdefault(len(ids), []).append(r)
    rng = random.Random(seed)
    targets = np.linspace(min_len, max_len, n_prompts).round().astype(int).tolist()
    chosen, used = [], set()
    for t in targets:
        # nearest available length that still has an unused sentence
        for L in sorted(by_len, key=lambda L: (abs(L - t), L)):
            pool = [r for r in by_len[L] if r["index"] not in used]
            if pool:
                r = rng.choice(sorted(pool, key=lambda r: r["index"]))
                used.add(r["index"])
                chosen.append(Prompt(index=r["index"], text=r["input"],
                                     ids=torch.tensor(r["condition_input_ids"], dtype=torch.long)))
                break
    if len(chosen) != n_prompts:
        raise ValueError(f"could only select {len(chosen)} prompts")
    return chosen


def make_swaps(ids: torch.Tensor, embedding: torch.Tensor, n_swaps: int = 100, n_positions: int = 10,
               seed: int = 0) -> list[Swap]:
    """``embedding``: T5-small input embedding table (vocab, d), used for nearest neighbours."""
    P = len(ids)
    if ids[-1].item() != EOS_ID:
        raise ValueError("prompt must end with </s>")
    candidates_pos = list(range(P - 1))                   # never swap the final </s>
    k = min(n_positions, len(candidates_pos))
    positions = sorted(set(np.linspace(0, len(candidates_pos) - 1, k).round().astype(int).tolist()))
    per_pos = [n_swaps // len(positions) + (i < n_swaps % len(positions)) for i in range(len(positions))]

    E = embedding[VOCAB_LO:VOCAB_HI].float()
    E = E / E.norm(dim=1, keepdim=True).clamp_min(1e-12)
    rng = np.random.default_rng(seed)
    swaps = []
    for pos, m in zip(positions, per_pos):
        old = ids[pos].item()
        n_nn = m // 2
        exclude = {old}
        if VOCAB_LO <= old < VOCAB_HI:                     # nearest neighbours of the original token
            sims = E @ E[old - VOCAB_LO]
            order = torch.argsort(sims, descending=True).tolist()
            nn = [i + VOCAB_LO for i in order if i + VOCAB_LO != old][:n_nn]
        else:                                              # special token in the prompt: no neighbours
            nn = []
        for rank, new in enumerate(nn, start=1):
            swaps.append(Swap(pos, old, new, "nn", rank))
            exclude.add(new)
        n_rand = m - len(nn)
        rand = []
        while len(rand) < n_rand:
            new = int(rng.integers(VOCAB_LO, VOCAB_HI))
            if new not in exclude:
                rand.append(new)
                exclude.add(new)
        swaps += [Swap(pos, old, new, "random", 0) for new in rand]
    assert len(swaps) == n_swaps
    return swaps


def apply_swap(ids: torch.Tensor, s: Swap) -> torch.Tensor:
    q = ids.clone()
    q[s.pos] = s.new
    return q
