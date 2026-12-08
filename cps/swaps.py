"""One-token swaps for any tokenizer: half nearest neighbours in a token-embedding table,
half random ordinary tokens (cps.data.make_swaps does the same for T5 prompts ending in </s>)."""

import numpy as np
import torch

from cps.data import Swap


def make_swaps(ids: torch.Tensor, embedding: torch.Tensor, ordinary: torch.Tensor, n_swaps: int = 100,
               n_positions: int = 10, seed: int = 0) -> list[Swap]:
    """One-token swaps as cps.data.make_swaps (half nearest neighbours in ``embedding``, half
    random, over up to n_positions positions), for any prompt position and the ordinary
    (non-special) token ids ``ordinary``."""
    P = len(ids)
    k = min(n_positions, P)
    positions = sorted(set(np.linspace(0, P - 1, k).round().astype(int).tolist()))
    per_pos = [n_swaps // len(positions) + (i < n_swaps % len(positions)) for i in range(len(positions))]
    E = embedding[ordinary].float()
    E = E / E.norm(dim=1, keepdim=True).clamp_min(1e-12)
    index = {int(t): r for r, t in enumerate(ordinary.tolist())}
    rng = np.random.default_rng(seed)
    swaps = []
    for pos, m in zip(positions, per_pos):
        old = int(ids[pos])
        exclude = {old}
        nn = []
        if old in index:
            order = torch.argsort(E @ E[index[old]], descending=True).tolist()
            nn = [int(ordinary[r]) for r in order if int(ordinary[r]) != old][:m // 2]
        for rank, new in enumerate(nn, start=1):
            swaps.append(Swap(pos, old, new, "nn", rank))
            exclude.add(new)
        rand = []
        while len(rand) < m - len(nn):
            new = int(ordinary[int(rng.integers(len(ordinary)))])
            if new not in exclude:
                rand.append(new)
                exclude.add(new)
        swaps += [Swap(pos, old, new, "random", 0) for new in rand]
    assert len(swaps) == n_swaps
    return swaps
