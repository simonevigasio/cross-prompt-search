import pytest
import torch

from cps.elf import NOISE_SCALE, load_observer

MAX_LEN = 24


@pytest.fixture(scope="module", params=["bottleneck", "direct", "bn767"])
def obs(request):
    return load_observer(request.param, MAX_LEN, seed=0)


def official_hidden(obs, C, v, rows="generated"):
    """Generated rows (or, rows="all", prompt + generated rows) after every block, read with
    hooks from the unmodified ELF.forward, called exactly as
    sampling_utils._forward_sample_self_cond does at t = 0."""
    elf = obs.elf
    P = C.shape[1] if rows == "generated" else 0
    got = {}
    hooks = [elf.text_proj.register_forward_hook(lambda m, i, o: got.__setitem__(0, o[:, P:]))]
    for l, block in enumerate(elf.blocks, start=1):
        hooks.append(block.register_forward_hook(
            lambda m, i, o, l=l: got.__setitem__(l, o[:, obs.n_prefix + P:])))
    z = torch.cat([C, NOISE_SCALE * v], 1)
    x_pred = torch.cat([C, torch.zeros_like(v)], 1)   # restore_cond(zeros, cond_seq)
    B = C.shape[0]
    try:
        elf(torch.cat([z, x_pred], -1), torch.zeros(B), deterministic=True,
            self_cond_cfg_scale=torch.ones(B))
    finally:
        for h in hooks:
            h.remove()
    return got


def test_matches_official_forward(obs):
    ids = obs.tokenizer("A short test prompt.", return_tensors="pt").input_ids[0]
    C = obs.encode(ids)[None].repeat(2, 1, 1)
    J = MAX_LEN - C.shape[1]
    v = torch.randn(2, J, obs.d_e, generator=torch.Generator().manual_seed(1))
    ref = official_hidden(obs, C, v)
    assert sorted(ref) == list(range(obs.depth + 1))
    for l in range(obs.depth + 1):
        assert torch.equal(obs.hidden(C, v, l), ref[l]), l


def test_all_rows_match_official_forward(obs):
    """rows="all": prompt + generated rows, without the 12 prefix tokens."""
    ids = obs.tokenizer("A short test prompt.", return_tensors="pt").input_ids[0]
    C = obs.encode(ids)[None].repeat(2, 1, 1)
    P = C.shape[1]
    v = torch.randn(2, MAX_LEN - P, obs.d_e, generator=torch.Generator().manual_seed(1))
    ref = official_hidden(obs, C, v, rows="all")
    for l in range(obs.depth + 1):
        H = obs.hidden(C, v, l, rows="all")
        assert H.shape == (2, MAX_LEN, 768) and torch.equal(H, ref[l]), l
        assert torch.equal(H[:, P:], obs.hidden(C, v, l)), l
    # prompt rows: independent of the noise at layer 0 only (bidirectional attention)
    w = torch.randn_like(v)
    assert torch.equal(obs.hidden(C, v, 0, rows="all")[:, :P], obs.hidden(C, w, 0, rows="all")[:, :P])
    assert not torch.allclose(obs.hidden(C, v, 1, rows="all")[:, :P], obs.hidden(C, w, 1, rows="all")[:, :P])


def test_variant_shapes(obs):
    name = type(obs.elf.text_proj).__name__
    if obs.d_e == 512:
        assert name == "BottleneckTextProj" and obs.elf.text_proj.proj1.out_features == 128
    elif name == "BottleneckTextProj":                                   # bn767
        assert tuple(obs.elf.text_proj.proj1.weight.shape) == (767, 768)
        assert tuple(obs.elf.text_proj.proj2.weight.shape) == (768, 767)
    else:
        assert name == "Linear" and tuple(obs.elf.text_proj.weight.shape) == (768, 768)
    assert obs.depth == 12 and obs.elf.hidden_size == 768 and obs.n_prefix == 12


def test_layer0_ignores_prompt(obs):
    a = obs.encode(obs.tokenizer("one prompt here", return_tensors="pt").input_ids[0])
    b = obs.encode(obs.tokenizer("two prompt here", return_tensors="pt").input_ids[0])
    assert a.shape == b.shape
    v = torch.randn(1, MAX_LEN - a.shape[0], obs.d_e)
    assert torch.equal(obs.hidden(a[None], v, 0), obs.hidden(b[None], v, 0))
    assert not torch.allclose(obs.hidden(a[None], v, 1), obs.hidden(b[None], v, 1))


def test_code_parametrization(obs):
    """H^l(C, v) == H^l from the code k = sigma v G (same math, different op order)."""
    ids = obs.tokenizer("A short test prompt.", return_tensors="pt").input_ids[0]
    C = obs.encode(ids)[None].repeat(2, 1, 1)
    v = torch.randn(2, MAX_LEN - C.shape[1], obs.d_e, generator=torch.Generator().manual_seed(2))
    k = NOISE_SCALE * v @ obs.code_matrix()
    tp = obs.elf.text_proj
    assert k.shape[-1] == (tp.proj1.out_features if hasattr(tp, "proj1") else 768)
    for l in [0, 1, 6, 12]:
        for rows in ("generated", "all"):
            a, b = obs.hidden(C, v, l, rows), obs.hidden_from_code(C, k, l, rows)
            err = ((a - b).norm() / a.norm()).item()
            assert err < 1e-5, (l, rows, err)


def test_deen_checkpoint_loads():
    """The De-En EMA weights load strictly into our ELF-B (skipped if not downloaded)."""
    from cps.elf import load_model
    try:
        obs, info = load_model("deen")
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"De-En checkpoint not in the HF cache: {e}")
    assert info["checkpoint"]["weights_key"] == "ema_params1" and obs.max_length == 128
    rnd, _ = load_model("elfb-random")
    assert not torch.equal(obs.elf.blocks[0].attn.qkv.weight, rnd.elf.blocks[0].attn.qkv.weight)
    ids = obs.tokenizer("Ein kurzer Satz.", return_tensors="pt").input_ids[0]
    H = obs.hidden(obs.encode(ids)[None], torch.randn(1, 128 - len(ids), 512), 12)
    assert H.shape == (1, 128 - len(ids), 768) and torch.isfinite(H).all()


def test_xsum_checkpoint_loads():
    """The XSum EMA weights load strictly into ELF-B with n = 1088 (skipped if not downloaded)."""
    from cps.elf import load_model
    try:
        obs, info = load_model("xsum")
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"XSum checkpoint not in the HF cache: {e}")
    assert info["checkpoint"]["weights_key"] == "ema_params1" and obs.max_length == 1088
    deen, _ = load_model("deen")
    assert not torch.equal(obs.elf.blocks[0].attn.qkv.weight, deen.elf.blocks[0].attn.qkv.weight)
    ids = obs.tokenizer("A short document.", return_tensors="pt").input_ids[0]
    H = obs.hidden(obs.encode(ids)[None], torch.randn(1, 1088 - len(ids), 512), 2, rows="all")
    assert H.shape == (1, 1088, 768) and torch.isfinite(H).all()
