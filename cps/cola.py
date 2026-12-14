"""Cola DLM (ByteDance Seed, arXiv:2605.06548) as an observer for the many-prompt search
(cps/many.py), with the trained released checkpoint.

Observation: the first step of the official sampler (cola_dlm/inference.py,
generate_task_repaint_inference), conditional branch:

  prefix   z^pre = VAE posterior mode of the prompt tokens, (P, 16), with P a multiple of
           block_size = 16 (so the first generated block holds no prompt latents). It runs
           through the DiT at t = 0 (block-causal), and its per-layer keys/values are cached.
  block    the first generated block, z = n ~ N(0, I) of shape (16, 16), at t = T = 1000.
           Row j enters the residual stream as n_j W + b (W = txt_in.proj.weight.T, 16 x 2048),
           so the noise dimension per row is k = 16 against the width d = 2048.
  H^l      the block's rows after DiT block l (layer 0 = the txt_in output). They attend to the
           prefix cache and to themselves. CFG mixes the outputs of two passes and does not
           change these hidden states.
           With rows="all": [prefix rows (P) ; block rows (16)] after block l. The prefix rows
           are those of the prefix pass at t = 0 (block-causal: they never see the generated
           block), so they depend on the prompt only, never on the noise.

The prompt enters only in context: adaLN depends only on t. The DiT uses pre-norm LayerNorm
without affine weights, RoPE on 96 of 128 head channels, and QK-LayerNorm.

Requires rotary-embedding-torch (.venv-cola) and the code at .deps/cola-dlm
(github.com/ByteDance-Seed/Cola-DLM @ 7d1daee).
"""

import copy
import math
from pathlib import Path
import sys

import torch
from rotary_embedding_torch import apply_rotary_emb

from cps.swaps import make_swaps   # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parents[1]
COLA_SOURCE = ROOT / ".deps/cola-dlm"
COLA_REPO = "ByteDance-Seed/Cola-DLM"
COLA_REVISION = "c1eafdd9cfd8064aeb917d569ef70a075b353eed"
T_MAX = 1000.0

# English prompts whose Cola token count is a multiple of block_size = 16 (checked at load).
PROMPTS = [
    "The quick brown fox jumps over the lazy dog near the old river bank today.",
    "Scientists have discovered a new species of small frog living in the mountains of Peru.",
    "In May we will perform at the Prague Spring festival for the first time, and for this "
    "concert we are preparing an interesting programme with many interesting guests from abroad.",
    "After the storm, the village gathered in the square to repair the old bridge.",
    "The old lighthouse keeper climbed the long stairs every evening to light the lamp.",
]


def import_cola():
    if str(COLA_SOURCE) not in sys.path:
        sys.path.insert(0, str(COLA_SOURCE))
    import cola_dlm.modeling_cola_dit as md
    # The default "naive" kernel runs attention under bf16 autocast, also on the CPU; sdpa is exact.
    md.set_attn_backend("sdpa")
    from cola_dlm import ColaDiTModel, ColaTextVAEModel
    return ColaDiTModel, ColaTextVAEModel


def load_cola(n_layers: int, device="cpu"):
    """The released DiT truncated to its first n_layers blocks (H^l only needs blocks 1..l),
    the VAE (prompt encoder) and the tokenizer."""
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    Dit, Vae = import_cola()
    root = Path(snapshot_download(COLA_REPO, revision=COLA_REVISION))
    dit = Dit.from_pretrained(root / "cola_dlm/cola_dit", torch_dtype=torch.float32)
    dit.blocks = dit.blocks[:n_layers]
    vae = Vae.from_pretrained(root / "cola_dlm/cola_vae", torch_dtype=torch.float32)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    obs = ColaObserver(dit.eval().requires_grad_(False).to(device), vae.eval().requires_grad_(False).to(device), tok)
    info = {"repo": COLA_REPO, "revision": COLA_REVISION, "blocks_loaded": n_layers,
            "block_size": obs.block_size, "d_noise": obs.d_e, "width": dit.config.txt_dim}
    return obs, info


class ColaObserver:
    """Same interface as cps.elf.Observer where cps/many.py uses it. The noise code is the noise
    itself (k = v, G = I, noise_scale = 1); code_whitener() makes the code-to-row map orthonormal."""

    noise_scale = 1.0

    def __init__(self, dit, vae, tokenizer):
        self.dit, self.vae, self.tokenizer = dit, vae, tokenizer
        self.block_size = dit.block_size
        self._prefix = {}

    @property
    def d_e(self) -> int:
        return self.dit.config.txt_in_channels

    @property
    def device(self) -> torch.device:
        return self.dit.txt_in.proj.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.dit.txt_in.proj.weight.dtype

    @property
    def depth(self) -> int:
        return len(self.dit.blocks)

    def double(self) -> "ColaObserver":
        """A float64 copy of the DiT on the CPU (no VAE: prompt latents are passed in). On the GPU
        it would need 2x the float32 model (14.6 GB for all 24 blocks): too much for a 24 GB card.
        hidden() moves its inputs to the CPU and its result back."""
        return ColaObserver(copy.deepcopy(self.dit).to("cpu", torch.float64), None, self.tokenizer)

    def release_encoder(self):
        """Move the VAE off the GPU once every prompt is encoded (scripts/run_models.py)."""
        if self.vae is not None:
            self.vae.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def tokenize(self, text: str) -> torch.Tensor:
        return torch.tensor(self.tokenizer.encode(text).ids, dtype=torch.long)

    @torch.no_grad()
    def encode(self, ids: torch.Tensor) -> torch.Tensor:
        """Prompt latents (P, 16): (posterior mode - shift) * scale, as the official sampler."""
        lat = self.vae.encode([ids.to(self.device)]).latents_list[0]
        return ((lat - self.vae.shifting_factor) * self.vae.scaling_factor).to(self.dtype)

    @torch.no_grad()
    def prefix_state(self, C: torch.Tensor):
        """The prefix C (P, 16) at t = 0, by the official forward with its KV cache:
        (kv, h) with kv[i] = (K, V) of block i+1, each (P, heads, head_dim), K before RoPE as
        cached upstream, and h[l] = the prefix rows (P, 2048) after block l (h[0]: txt_in)."""
        key = (C.dtype, tuple(C.shape), C.detach().cpu().numpy().tobytes())
        hit = self._prefix.get(key)
        if hit is None:
            P = C.shape[0]
            shape = torch.tensor([[P]], device=C.device)
            h = []
            hooks = [self.dit.txt_in.register_forward_hook(lambda m, i, o: h.append(o[0]))]
            hooks += [b.register_forward_hook(lambda m, i, o: h.append(o)) for b in self.dit.blocks]
            for b in self.dit.blocks:
                b.set_kv_cache(True)
            try:
                self.dit(txt=C.detach(), txt_shape=shape, txt_q_shape=shape,
                         timestep=torch.zeros(P, device=C.device, dtype=C.dtype), update_kv=True, use_kv_cache=True)
            finally:
                for x in hooks:
                    x.remove()
            hit = ([(b.msa._k_cache[0], b.msa._v_cache[0]) for b in self.dit.blocks], h)
            for b in self.dit.blocks:
                b.set_kv_cache(False)
            self._prefix[key] = hit
        return hit

    def prefix_kv(self, C: torch.Tensor):
        return self.prefix_state(C)[0]

    def code_matrix(self, dtype=None) -> torch.Tensor:
        return torch.eye(self.d_e, device=self.device, dtype=dtype or self.dtype)

    def code_whitener(self, dtype=torch.float32):
        """(M, M_inv) with k = w @ M: row = k W + b = w B^T + b, B^T orthonormal (W = A diag(s) B^T)."""
        W = self.dit.txt_in.proj.weight.T.detach().double()            # (16, 2048)
        A, s, _ = torch.linalg.svd(W, full_matrices=False)
        return (torch.diag(1 / s) @ A.T).to(dtype), (A @ torch.diag(s)).to(dtype)

    def hidden(self, C: torch.Tensor, v: torch.Tensor, layer: int, rows: str = "generated") -> torch.Tensor:
        return self.hidden_from_code(C, v, layer, rows)

    def _rope(self, pos: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        # rotary_embedding_torch: freqs = pos x inv_freq, each repeated twice (interleaved pairs).
        inv = self.dit.blocks[0].msa.rope.rope.freqs.to(like.dtype)
        return (pos.to(like.dtype)[:, None] * inv[None, :]).repeat_interleave(2, dim=-1)

    def hidden_from_code(self, C: torch.Tensor, k: torch.Tensor, layer: int, rows: str = "generated") -> torch.Tensor:
        """H^layer of the first generated block: C (B, P, 16) prompt latents, k = v (B, 16, 16).
        rows="all": the prefix rows of the same layer (B, P, 2048) come first."""
        if rows not in ("generated", "all"):
            raise ValueError(f"rows must be 'generated' or 'all', not {rows!r}")
        if layer > self.depth:
            raise ValueError(f"layer {layer} > {self.depth} loaded blocks")
        if k.device != self.device:                                     # the float64 copy lives on the CPU
            return self.hidden_from_code(C.to(self.device), k.to(self.device), layer, rows).to(k.device)
        if rows == "all":
            gen = self.hidden_from_code(C, k, layer)
            pre = torch.stack([self.prefix_state(c)[1][layer] for c in C]).to(gen.dtype)
            return torch.cat([pre.expand(gen.shape[0], -1, -1), gen], dim=1)
        x = self.dit.txt_in.proj(k)                                     # (B, J, 2048)
        if layer == 0:
            return x
        B, J, _ = x.shape
        P = C.shape[1]
        kvs = [self.prefix_kv(c) for c in C]
        emb = self.dit.emb_in(torch.full((1,), T_MAX, device=x.device, dtype=x.dtype), device=x.device, dtype=x.dtype)
        pos = torch.arange(P + J, device=x.device)
        fk = self._rope(pos, x)
        fq = fk[P:]
        for i, blk in enumerate(self.dit.blocks[:layer]):
            a = blk.msa
            heads, dh = a.proj_qkv.out_features // (3 * a.head_dim), a.head_dim
            h = blk.ada(x, emb=emb, layer="msa", mode="in", norm_layer=blk.msa_norm)
            q, kk, vv = a.proj_qkv(h).view(B, J, 3, heads, dh).unbind(2)
            q, kk = a.norm_q(q), a.norm_k(kk)
            K = torch.cat([torch.stack([kv[i][0] for kv in kvs]).to(x.dtype), kk], dim=1)   # (B, P+J, h, dh)
            V = torch.cat([torch.stack([kv[i][1] for kv in kvs]).to(x.dtype), vv], dim=1)
            q = apply_rotary_emb(fq, q.transpose(1, 2))                 # (B, h, J, dh)
            K = apply_rotary_emb(fk, K.transpose(1, 2))
            att = (q @ K.transpose(-1, -2) / math.sqrt(dh)).softmax(-1)
            out = a.proj_out((att @ V.transpose(1, 2)).transpose(1, 2).reshape(B, J, heads * dh))
            x = blk.ada(out, emb=emb, layer="msa", mode="out", residual=x)
            h = blk.ada(x, emb=emb, layer="mlp", mode="in", norm_layer=blk.mlp_norm)
            x = blk.ada(blk.mlp(h), emb=emb, layer="mlp", mode="out", residual=x)
        return x
