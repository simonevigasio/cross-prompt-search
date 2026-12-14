"""Random-weight ELF-B and its generated-row hidden states H^l(theta, u).

Two variants (both ELF-B: 12 blocks, width 768, 12 heads, 4 time + 4 self-cond-CFG +
4 model-mode prefix tokens, as in train_de-en_ELF-B.yml):

* ``bottleneck``: frozen pretrained T5-small encoder (d_e = 512) and the default
  text projection 512 -> 128 -> 768 (``BottleneckTextProj``).
* ``direct``:     frozen pretrained T5-base encoder (d_e = 768) and no bottleneck:
  ``text_proj`` is replaced by one Linear 768 -> 768 (xavier-uniform weight, zero
  bias, the same initializers ELF uses for every Dense).

The ELF weights are random: drawn by ELF's own initializers (the state at step 0 of
training) under an explicit seed. T5 is pretrained and frozen, as in ELF.

Observation (first step of ELF's conditional ODE sampler, generation_utils.py and
sampling_utils._forward_sample_self_cond, at t = 0):

    z      = [C(p) ; sigma * u]       prompt rows restored to the clean C(p)
    x_pred = [C(p) ; 0]               self-conditioning state at the first step
    input  = concat([z, x_pred], -1), t = 0, self-cond CFG scale = 1, mode tokens off

with C(p) = T5(p) / latent_std (latent_mean = 0, latent_std = 0.2) and sigma = 2.0.
The sequence is [prompt (P rows) | generated (J rows)], n = P + J = max_length.

H^l(theta, u) = generated rows (J x 768) of the output of block l, l = 1..12.
H^0 = generated rows of the input of block 1 (output of ``text_proj``); it does not
depend on the prompt and serves as a control.

With rows="all", H^l = [prompt rows (P) ; generated rows (J)], (P + J) x 768: every language
row of the sequence, without the 12 prefix tokens (time, self-cond CFG, mode). Attention is
bidirectional, so for l >= 1 the prompt rows also depend on the noise; at l = 0 they are
text_proj(self_cond_proj([C(p); C(p)])) and do not.
"""

from dataclasses import dataclass
import importlib
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
ELF_SOURCE = ROOT / ".deps/elf-pytorch/src"   # pytorch_elf @ b29d8833 (scripts/prepare_elf.sh)

LATENT_MEAN, LATENT_STD = 0.0, 0.2   # train_de-en_ELF-B.yml
NOISE_SCALE = 2.0                    # denoiser_noise_scale
T5_REVISIONS = {                     # pinned HF snapshots
    "google-t5/t5-small": "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
    "google-t5/t5-base": "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
}
# bottleneck_dim: width of BottleneckTextProj (512 -> r -> 768). For "direct" the module is
# built with r = 128 (so the random draws of every later parameter are unchanged) and then
# replaced by a single Linear 768 -> 768.
VARIANTS = {
    "bottleneck": dict(encoder="google-t5/t5-small", d_e=512, bottleneck=True, bottleneck_dim=128),
    "direct": dict(encoder="google-t5/t5-base", d_e=768, bottleneck=False, bottleneck_dim=128),
    # T5-base with a bottleneck one dimension short of full: 768 -> 767 -> 768
    "bn767": dict(encoder="google-t5/t5-base", d_e=768, bottleneck=True, bottleneck_dim=767),
}

# Trained ELF-B for WMT14 De-En (PyTorch release, pinned). Its config (train_de-en_ELF-B.yml):
# ELF-B, T5-small, bottleneck 128, 4+4+4 prefix tokens, max_length 128, max_input_length 64,
# latent_std 0.2, noise scale 2.0 -- exactly the "bottleneck" variant above with n = 128.
# Sampling uses the EMA weights (generation.py loads ema_params1), so we do too.
DEEN_CHECKPOINT = dict(repo="embedded-language-flows/ELF-B-de-en-torch",
                       revision="93ce98315a2dec985cdefb8d8e62ab618e896ec4", filename="checkpoint_880600")
DEEN_MAX_LENGTH = 128
# Trained ELF-B for XSum summarization (PyTorch release, pinned). Its config.yml: the same ELF-B
# (T5-small, bottleneck 128, 4+4+4 prefix tokens, latent_std 0.2, noise scale 2.0), but
# max_length 1088 and max_input_length 1024. RoPE is sized by max_length, so it must be 1088.
XSUM_CHECKPOINT = dict(repo="embedded-language-flows/ELF-B-xsum-torch",
                       revision="aca4abd1c7ff5f841f0e2a3ec8a18b0a927927f1", filename="checkpoint_39800")
XSUM_MAX_LENGTH = 1088
CHECKPOINTS = {"deen": (DEEN_CHECKPOINT, DEEN_MAX_LENGTH), "xsum": (XSUM_CHECKPOINT, XSUM_MAX_LENGTH)}
ROWS = ("generated", "all")

# Models of the many-prompt experiment (scripts/run_many.py). All use n = 128, except xsum (1088).
MODELS = {
    "deen": dict(variant="bottleneck", weights="deen", seed=0),           # trained De-En checkpoint
    "xsum": dict(variant="bottleneck", weights="xsum", seed=0),           # trained XSum checkpoint, n = 1088
    # The De-En architecture itself, random (identical network to "deen", untrained)
    "elfb-random": dict(variant="bottleneck", weights=None, seed=0),
    "bn767-random": dict(variant="bn767", weights=None, seed=0),          # T5-base, bottleneck 767
    "direct-random": dict(variant="direct", weights=None, seed=0),        # T5-base, no bottleneck
}


def import_elf():
    if str(ELF_SOURCE) not in sys.path:
        sys.path.insert(0, str(ELF_SOURCE))   # upstream uses absolute `modules.*` imports
    model = importlib.import_module("modules.model")
    layers = importlib.import_module("modules.layers")
    if not hasattr(model.ELF, "forward"):
        raise RuntimeError("ELF source must be the pytorch_elf branch")
    return model, layers


def build_elf(variant: str, max_length: int, seed: int, vocab_size: int = 32100) -> nn.Module:
    """ELF-B with random weights. ``vocab_size`` only sizes the (unused) decoder head."""
    spec = VARIANTS[variant]
    model_mod, layers = import_elf()
    torch.manual_seed(seed)
    elf = model_mod.ELF_B(
        text_encoder_dim=spec["d_e"], max_length=max_length, bottleneck_dim=spec["bottleneck_dim"],
        num_time_tokens=4, num_self_cond_cfg_tokens=4, num_model_mode_tokens=4,
        vocab_size=vocab_size,
    )
    if not spec["bottleneck"]:
        gen = torch.Generator().manual_seed(seed + 1)
        direct = nn.Linear(spec["d_e"], elf.hidden_size, bias=True)
        with torch.no_grad():   # xavier-uniform, as layers.DEFAULT_KERNEL_INIT, but seeded
            bound = (6.0 / (spec["d_e"] + elf.hidden_size)) ** 0.5
            direct.weight.uniform_(-bound, bound, generator=gen)
            direct.bias.zero_()
        elf.text_proj = direct
    return elf.eval().requires_grad_(False)


def load_t5(name: str, device="cpu"):
    """Pinned snapshot from the local HF cache (scripts/prefetch.py downloads it)."""
    from transformers import AutoTokenizer, T5EncoderModel

    kw = dict(revision=T5_REVISIONS[name], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(name, **kw)
    enc = T5EncoderModel.from_pretrained(name, use_safetensors=True, **kw).float().to(device)
    return tok, enc.eval().requires_grad_(False)


@dataclass
class Observer:
    """Computes H^l for a batch of (prompt codes, noise) pairs."""

    elf: nn.Module
    encoder: nn.Module
    tokenizer: object
    max_length: int

    @property
    def d_e(self) -> int:
        return self.elf.text_encoder_dim

    @property
    def device(self) -> torch.device:
        return self.elf.self_cond_proj.weight.device

    @property
    def depth(self) -> int:
        return len(self.elf.blocks)

    @property
    def n_prefix(self) -> int:
        return self.elf.num_time_tokens + self.elf.num_self_cond_cfg_tokens + self.elf.num_model_mode_tokens

    @torch.no_grad()
    def encode(self, ids: torch.Tensor) -> torch.Tensor:
        """C(p) = (T5(p) - mean) / std, shape (P, d_e). T5 runs on the prompt alone, which
        equals ELF's block-masked full-sequence encoding on the prompt rows."""
        ids = ids.to(self.device)
        h = self.encoder(input_ids=ids[None], attention_mask=torch.ones_like(ids[None])).last_hidden_state[0]
        return (h - LATENT_MEAN) / LATENT_STD

    def model_input(self, C: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """[z, x_pred] for the first sampler step. C: (B, P, d_e), v: (B, J, d_e)."""
        z = torch.cat([C, NOISE_SCALE * v], dim=1)
        x_pred = torch.cat([C, torch.zeros_like(v)], dim=1)
        return torch.cat([z, x_pred], dim=-1)

    def hidden(self, C: torch.Tensor, v: torch.Tensor, layer: int, rows: str = "generated") -> torch.Tensor:
        """H^layer: generated rows of block ``layer``'s output, (B, J, 768); with rows="all",
        prompt and generated rows, (B, P + J, 768).

        Same computation as ELF.forward (modules/model.py) with decoder_step_active=None,
        stopped after block ``layer`` (blocks after it cannot change it). Checked against
        hooks on the official forward in tests/test_elf.py."""
        x = self.model_input(C, v)
        if x.shape[1] != self.max_length:
            raise ValueError(f"P + J = {x.shape[1]} must equal max_length = {self.max_length}")
        x = self.elf.text_proj(self.elf.self_cond_proj(x))
        return self.from_lang_rows(x, C.shape[1], layer, rows)

    # ---- noise code: H^l depends on v only through k = sigma * v @ G ----------------
    #
    # Generated input row (sampling_utils: z = sigma v, x_pred = 0):
    #   self_cond_proj -> sigma v W^Z + b_sc,  W^Z = self_cond_proj.weight[:, :d_e].T
    #   bottleneck: text_proj = proj2(proj1(.)), proj1 linear (no bias), L = proj1.weight.T
    #               -> proj2(k + proj1(b_sc)),   k = sigma v W^Z L   in R^128
    #   direct:     text_proj affine, W_1 = text_proj.weight.T
    #               -> k + text_proj(b_sc),     k = sigma v W^Z W_1 in R^768
    # So min over v equals min over k in the row space image of G (all of R^768 when the
    # direct G has full rank).

    def code_matrix(self, dtype=None) -> torch.Tensor:
        """G (d_e x d_k) with k = sigma * v @ G, computed in ``dtype`` (default: the weights').

        Use float64 before inverting G: for the direct model cond(G) ~ 1e6, so the float32
        rounding of the product W^Z W_1 (~1e-6 relative), amplified by G^-1, is O(1)."""
        Wz = self.elf.self_cond_proj.weight[:, :self.d_e].T
        tp = self.elf.text_proj
        W1 = tp.proj1.weight.T if hasattr(tp, "proj1") else tp.weight.T
        if dtype is not None:
            Wz, W1 = Wz.to(dtype), W1.to(dtype)
        return Wz @ W1

    def code_whitener(self, dtype=torch.float32):
        """(M, M_inv) with k = w @ M and w = k @ M_inv, or None when the code already is the
        row (direct).

        With a bottleneck, the generated row is k @ P2 + const, P2 = proj2.weight.T (r x 768).
        For P2 = A diag(s) B^T and M = diag(1/s) A^T, the row is w @ B^T + const, with
        orthonormal B^T: the code-to-row map has condition 1, and min over w = min over k.
        This matters when r is close to 768: a random 767 x 768 P2 has cond ~ 1e3, so J^T J
        has cond ~ 1e6 already at layer 0, and Levenberg-Marquardt (lambda I damping,
        truncated CG) barely moves along the weak directions. For r = 128, cond(P2) ~ 2."""
        tp = self.elf.text_proj
        if not hasattr(tp, "proj2"):
            return None
        A, s, _ = torch.linalg.svd(tp.proj2.weight.T.detach().double(), full_matrices=False)
        return (torch.diag(1 / s) @ A.T).to(dtype), (A @ torch.diag(s)).to(dtype)

    def gen_rows_from_code(self, k: torch.Tensor) -> torch.Tensor:
        tp, b_sc = self.elf.text_proj, self.elf.self_cond_proj.bias
        if hasattr(tp, "proj1"):
            return tp.proj2(k + tp.proj1(b_sc))
        return k + tp(b_sc)

    def hidden_from_code(self, C: torch.Tensor, k: torch.Tensor, layer: int, rows: str = "generated") -> torch.Tensor:
        """H^layer with the generated rows given by their noise code k: (B, J, d_k)."""
        if C.shape[1] + k.shape[1] != self.max_length:
            raise ValueError("P + J must equal max_length")
        prompt = self.elf.text_proj(self.elf.self_cond_proj(torch.cat([C, C], dim=-1)))
        x = torch.cat([prompt.expand(k.shape[0], -1, -1), self.gen_rows_from_code(k)], dim=1)
        return self.from_lang_rows(x, C.shape[1], layer, rows)

    def from_lang_rows(self, x: torch.Tensor, P: int, layer: int, rows: str = "generated") -> torch.Tensor:
        """Block-1 input language rows x (B, n, 768) -> generated rows (rows="generated") or
        prompt + generated rows (rows="all") after block ``layer``; never the prefix tokens."""
        if rows not in ROWS:
            raise ValueError(f"rows must be one of {ROWS}, not {rows!r}")
        first = P if rows == "generated" else 0
        elf, B = self.elf, x.shape[0]
        if layer == 0:
            return x[:, first:]
        t = torch.zeros(B, dtype=x.dtype, device=x.device)
        w = torch.ones(B, dtype=x.dtype, device=x.device)
        mode = elf.mode_tokens.expand(B, -1, -1) * 0.0          # gated off while sampling
        prefix = torch.cat(elf.build_context(t, w), dim=1)      # [C_t | C_w]
        x = torch.cat([prefix, mode, x], dim=1)
        for block in elf.blocks[:layer]:
            x = block(x, rope_fn=elf.feat_rope, attention_mask=None, deterministic=True)
        return x[:, self.n_prefix + first:]


def load_observer(variant: str, max_length: int, seed: int, device="cpu") -> Observer:
    """Weights are drawn on the CPU (seeded), then moved: identical on every device."""
    tok, enc = load_t5(VARIANTS[variant]["encoder"], device)
    elf = build_elf(variant, max_length, seed, vocab_size=len(tok)).to(device)
    return Observer(elf=elf, encoder=enc, tokenizer=tok, max_length=max_length)


def load_checkpoint_weights(elf: nn.Module, ckpt: dict) -> dict:
    """Load the EMA weights of a released checkpoint (DEEN_CHECKPOINT, XSUM_CHECKPOINT) into
    ``elf`` (strict: every parameter name and shape must match). Returns provenance information."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(ckpt["repo"], ckpt["filename"], revision=ckpt["revision"], local_files_only=True)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    key = "ema_params1" if payload.get("ema_params1") is not None else "params"
    device = elf.self_cond_proj.weight.device
    elf.load_state_dict({k: v.to(device) for k, v in payload[key].items()}, strict=True)
    info = {**ckpt, "weights_key": key, "step": int(payload.get("step") or -1)}
    del payload
    return info


def load_deen_weights(elf: nn.Module) -> dict:
    return load_checkpoint_weights(elf, DEEN_CHECKPOINT)


def load_model(name: str, device="cpu", max_length: int | None = None) -> tuple[Observer, dict]:
    """A model of MODELS as an Observer, plus a provenance record. max_length defaults to the
    checkpoint's (128 for De-En, 1088 for XSum) and to 128 for the random models."""
    spec = MODELS[name]
    ckpt, ckpt_len = CHECKPOINTS.get(spec["weights"], (None, DEEN_MAX_LENGTH))
    max_length = ckpt_len if max_length is None else max_length
    if ckpt is not None and max_length != ckpt_len:
        raise ValueError(f"the {spec['weights']} checkpoint was trained with max_length {ckpt_len}")
    obs = load_observer(spec["variant"], max_length, seed=spec["seed"], device=device)
    info = {"model": name, **spec, "max_length": max_length, "encoder": VARIANTS[spec["variant"]]["encoder"]}
    if ckpt is not None:
        info["checkpoint"] = load_checkpoint_weights(obs.elf, ckpt)
        obs.elf.eval().requires_grad_(False)
    return obs, info
