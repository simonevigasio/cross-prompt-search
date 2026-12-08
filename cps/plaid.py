"""Plaid 1B (Gulrajani & Hashimoto 2023, github.com/igul222/plaid @ e7d5cf8) as an observer
for the many-prompt search, in pure PyTorch (upstream needs flash-attn v1, apex and CUDA).
Parameter names follow upstream, so the released state dict loads strictly.

Not the official sampler. Upstream conditions on a prompt only through a guidance gradient,
so at its first step the hidden states do not depend on the prompt at all. Here the prompt is
put in context instead (case (a) of the injectivity note), at the first step t = 1, gamma = gamma_1:

  prompt rows     z_i = alpha * E[p_i]   (the forward-process mean; E = row-normalized embeddings)
  generated rows  z_j = v_j ~ N(0, I)    (16 numbers per row; the sampler's z_T)
  self-cond       x_selfcond = 0
  input           x = z / sqrt(alpha^2/16 + sigma^2) @ W_in + gamma_embed(gamma_1)
  H^l             the generated rows after block l (layer 0 = the input above)

with alpha^2 = sigmoid(-gamma_1), sigma^2 = sigmoid(gamma_1). The noise has k = 16 dimensions per
row against the width d = 2048. Attention is bidirectional over the whole sequence (prompt rows
attend to the generated rows too), with RoPE on the full head, pre-norm RMSNorm, no QK-norm.
Upstream runs the blocks in bf16 autocast; this runs them in float32 (and float64 for checks).
"""

import copy
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PLAID_SOURCE = ROOT / ".deps/plaid"                 # github.com/igul222/plaid (tokenizer file)
PLAID_COMMIT = "e7d5cf871d1f8c6855f41bff801e0ef3c72f519a"
PLAID_WEIGHTS = ROOT / ".cache/plaid"              # extracted release v1.0.0 (scripts/prefetch_models.py)
PLAID_RELEASE = [f"https://github.com/igul222/plaid/releases/download/v1.0.0/plaid1b_weights.tar.gz.{i:02d}"
                 for i in range(3)]
DIM, EMBED_DIM, N_BLOCKS, N_HEADS, VOCAB = 2048, 16, 24, 32, 32768
SEQ_LEN = 256                                      # prompt + generated rows (upstream sample.py default)

PROMPTS = [
    " The old lighthouse keeper climbed the stairs every evening to light the lamp.",
    " Scientists have discovered a new species of small frog living in the mountains of Peru.",
    " In May we will perform at the Prague Spring festival for the first time.",
    " The recipe calls for two cups of flour, a pinch of salt and three eggs.",
    " After the storm, the village gathered in the square to repair the broken bridge.",
]


class RMSNorm(nn.Module):
    """apex FusedRMSNorm (eps 1e-5, weight, no bias); variance in float32 or wider."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dt = torch.promote_types(x.dtype, torch.float32)
        y = x.to(dt)
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class MLP(nn.Module):
    """flash_attn FusedMLP(bias1=False, bias2=False): fc1 -> tanh-GELU -> fc2."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Block(nn.Module):
    """lib.models.TransformerBlock (causal=False)."""

    def __init__(self, dim, n_heads, residual_scale):
        super().__init__()
        self.n_heads, self.residual_scale = n_heads, residual_scale
        self.rmsnorm1 = RMSNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.rmsnorm2 = RMSNorm(dim)
        self.mlp = MLP(dim, 4 * dim)

    def forward(self, x, cos, sin):
        B, L, D = x.shape
        qkv = self.attn_qkv(self.rmsnorm1(x)).view(B, L, 3, self.n_heads, D // self.n_heads)
        q, k, v = qkv.unbind(2)                                      # (B, L, h, d)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))             # (B, h, L, d)
        att = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1)
        a = (att @ v).transpose(1, 2).reshape(B, L, D)
        x = x + self.residual_scale * self.attn_out(a)
        return x + self.residual_scale * self.mlp(self.rmsnorm2(x))


class Rotary(nn.Module):
    def __init__(self, dim, base=10_000):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)))

    def cos_sin(self, L, dtype, device):
        t = torch.arange(L, device=device, dtype=torch.float64)
        freqs = t[:, None] * self.inv_freq.to(device, torch.float64)[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype)[None, :, None, :], emb.sin().to(dtype)[None, :, None, :]


class Denoiser(nn.Module):
    """lib.models.DiffusionModel up to the last block (the output head is loaded, unused)."""

    def __init__(self, dim=DIM, embed_dim=EMBED_DIM, n_blocks=N_BLOCKS, n_heads=N_HEADS, vocab_size=VOCAB):
        super().__init__()
        self.input_linear = nn.Linear(embed_dim, dim, bias=False)
        self.selfcond_linear = nn.Linear(embed_dim, dim, bias=False)
        self.gamma_linear = nn.Linear(64, dim, bias=False)
        self.rotary_emb = Rotary(dim // n_heads)
        rs = float(1.0 / math.sqrt(n_blocks))
        self.blocks = nn.ModuleList([Block(dim, n_heads, rs) for _ in range(n_blocks)])
        self.output_norm = nn.Module()
        self.output_norm.weight = nn.Parameter(torch.ones(dim))
        self.output_linear = nn.Linear(dim, vocab_size)
        self.embed_dim = embed_dim

    def gamma_embed(self, gamma: float, dtype, device):
        f = torch.linspace(-5.0, 5.0, 32, dtype=torch.float64, device=device).exp() * gamma
        return self.gamma_linear(torch.cat([f.sin(), f.cos()]).to(dtype))


def load_plaid(n_layers: int, device="cpu", weights=PLAID_WEIGHTS, seq_len=SEQ_LEN):
    from tokenizers import Tokenizer
    weights = Path(weights)
    model = Denoiser()
    model.load_state_dict(torch.load(weights / "model.pt", map_location="cpu"), strict=True)
    model.blocks = model.blocks[:n_layers]
    E = torch.load(weights / "embedding_matrix.pt", map_location="cpu")["matrix"]
    E = E / (torch.linalg.norm(E, dim=1, keepdim=True) + 1e-8)
    gb = torch.load(weights / "gamma_bounds.pt", map_location="cpu")
    gamma_1 = float(gb["gamma_1"])
    tok = Tokenizer.from_file(str(PLAID_SOURCE / "misc/owt2_tokenizer.json"))
    obs = PlaidObserver(model.eval().requires_grad_(False).to(device), E.to(device), gamma_1, tok, seq_len)
    info = {"release": PLAID_RELEASE[0].rsplit("/", 1)[0], "source_commit": PLAID_COMMIT,
            "blocks_loaded": n_layers, "gamma_1": gamma_1, "seq_len": seq_len,
            "conditioning": "prompt in context: alpha * E[p] at gamma_1 (not the official guidance sampler)"}
    return obs, info


class PlaidObserver:
    """Same interface as cps.elf.Observer where cps/many.py uses it. The prompt 'code' C is the
    block-1 input of the prompt rows; the noise code is the noise itself (G = I, noise_scale 1)."""

    noise_scale = 1.0

    def __init__(self, model: Denoiser, E, gamma_1: float, tokenizer, seq_len=SEQ_LEN):
        self.model, self.E, self.gamma_1, self.tokenizer, self.seq_len = model, E, gamma_1, tokenizer, seq_len

    d_e = EMBED_DIM

    @property
    def device(self):
        return self.model.input_linear.weight.device

    @property
    def dtype(self):
        return self.model.input_linear.weight.dtype

    @property
    def depth(self):
        return len(self.model.blocks)

    def double(self):
        return PlaidObserver(copy.deepcopy(self.model).double(), self.E.double(), self.gamma_1, self.tokenizer,
                             self.seq_len)

    def tokenize(self, text):
        return torch.tensor(self.tokenizer.encode(text).ids, dtype=torch.long)

    def n_generated(self, P):
        return self.seq_len - P

    def _scale(self):
        a2, s2 = torch.sigmoid(torch.tensor(-self.gamma_1, dtype=torch.float64)), \
            torch.sigmoid(torch.tensor(self.gamma_1, dtype=torch.float64))
        return a2.sqrt().item(), math.sqrt(a2.item() / EMBED_DIM + s2.item())

    @torch.no_grad()
    def encode(self, ids):
        """Block-1 input of the prompt rows, (P, 2048)."""
        alpha, c = self._scale()
        z = alpha * self.E[ids.to(self.E.device)].to(self.dtype)
        return self.model.input_linear(z / c) + self.model.gamma_embed(self.gamma_1, self.dtype, self.device)

    def code_matrix(self, dtype=None):
        return torch.eye(EMBED_DIM, device=self.device, dtype=dtype or self.dtype)

    def code_whitener(self, dtype=torch.float32):
        """(M, M_inv) with k = w @ M: row = k W / c + b = w B^T + b, B^T orthonormal."""
        _, c = self._scale()
        W = self.model.input_linear.weight.T.detach().double() / c       # (16, 2048)
        A, s, _ = torch.linalg.svd(W, full_matrices=False)
        return (torch.diag(1 / s) @ A.T).to(dtype), (A @ torch.diag(s)).to(dtype)

    def hidden(self, C, v, layer):
        return self.hidden_from_code(C, v, layer)

    def hidden_from_code(self, C, k, layer):
        """C (B, P, 2048) prompt input rows, k = v (B, J, 16) -> H^layer of the generated rows."""
        if layer > self.depth:
            raise ValueError(f"layer {layer} > {self.depth} loaded blocks")
        _, c = self._scale()
        gen = self.model.input_linear(k / c) + self.model.gamma_embed(self.gamma_1, k.dtype, k.device)
        P = C.shape[1]
        if layer == 0:
            return gen
        x = torch.cat([C.to(gen.dtype), gen], dim=1)
        cos, sin = self.model.rotary_emb.cos_sin(x.shape[1], x.dtype, x.device)
        for blk in self.model.blocks[:layer]:
            x = blk(x, cos, sin)
        return x[:, P:]
