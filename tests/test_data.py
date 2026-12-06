import pytest
import torch

from cps.data import EOS_ID, VOCAB_HI, VOCAB_LO, apply_swap, load_wmt_rows, make_swaps, select_prompts
from cps.elf import load_t5


@pytest.fixture(scope="module")
def rows():
    return load_wmt_rows()


@pytest.fixture(scope="module")
def emb():
    _, enc = load_t5("google-t5/t5-small")
    return enc.get_input_embeddings().weight.detach()


def test_prompt_selection(rows):
    ps = select_prompts(20, 6, 64, seed=0, rows=rows)
    lengths = [len(p.ids) for p in ps]
    assert len(ps) == 20 and len({p.index for p in ps}) == 20
    assert lengths == sorted(lengths) and lengths[0] <= 8 and lengths[-1] >= 60 and max(lengths) <= 64
    assert all(p.ids[-1].item() == EOS_ID for p in ps)
    assert [p.index for p in select_prompts(20, 6, 64, seed=0, rows=rows)] == [p.index for p in ps]   # deterministic


def test_swaps(rows, emb):
    for p in select_prompts(20, 6, 64, seed=0, rows=rows)[::4]:
        sw = make_swaps(p.ids, emb, 100, 10, seed=1)
        assert len(sw) == 100 and len({(s.pos, s.new) for s in sw}) == 100
        P = len(p.ids)
        assert len({s.pos for s in sw}) == min(10, P - 1) and max(s.pos for s in sw) < P - 1
        for s in sw:
            q = apply_swap(p.ids, s)
            assert (q != p.ids).sum() == 1 and VOCAB_LO <= s.new < VOCAB_HI and s.new != s.old
        assert sum(s.kind == "nn" for s in sw) == 50
        assert [(s.pos, s.new) for s in make_swaps(p.ids, emb, 100, 10, seed=1)] == [(s.pos, s.new) for s in sw]


def test_nearest_neighbours_are_closest(emb):
    ids = torch.tensor([71, 1131, 1712, EOS_ID])            # ▁A ▁red ▁cat </s>
    sw = [s for s in make_swaps(ids, emb, 30, 10, seed=0) if s.kind == "nn" and s.pos == 2]
    E = emb[VOCAB_LO:VOCAB_HI].float()
    E = E / E.norm(dim=1, keepdim=True)
    sims = E @ E[1712 - VOCAB_LO]
    sims[1712 - VOCAB_LO] = -2
    assert sw[0].new == sims.argmax().item() + VOCAB_LO and sw[0].rank == 1
