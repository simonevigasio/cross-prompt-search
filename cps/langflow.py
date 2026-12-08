"""LangFlow (Chen et al. 2026, arXiv:2604.11748; HF Continuous-Rivals-Discrete/langflow-lm1b)
as an observer for the many-prompt search. The official modules (loaded with trust_remote_code
from the pinned revision) are called directly: self_cond_proj, sigma_map, rotary_emb, blocks.

LangFlow is an unconditional LM1B model: its sampler (generate_samples, Euler-EDM, 128 steps)
takes no prompt. As for Plaid (cps/plaid.py), the prompt is put in context at the first step,
gamma_1 = proposal(1 - 1e-5) (about 14.7, so alpha = sqrt(sigmoid(-gamma_1)) is about 6e-4):

  prompt rows     z_i = alpha * E[p_i]   (forward-process mean; E = row-normalized * sqrt(768))
  generated rows  z_j = v_j ~ N(0, I)    (768 numbers per row: the sampler's initial noise)
  self-cond       x_self_cond = 0, so each row enters as  x = z + [z, 0] W_sc^T = z (I + W_a^T)
  H^l             the generated rows after block l (layer 0 = x, the input of block 1)

The noise has k = 768 dimensions per row against the width d = 768: k = d, so by Proposition
1.3 of the injectivity note collisions exist (a trained positive control, like direct-random).
I + W_a has condition number ~8e4, which the whitened search handles. Upstream runs the blocks
under bf16 autocast on CUDA; here they run in float32. Its LayerNorm computes in float32 even
for a float64 copy, so the float64 recheck is limited to ~1e-7.
"""

import copy

import torch

LANGFLOW_REPO = "Continuous-Rivals-Discrete/langflow-lm1b"
LANGFLOW_REVISION = "d5d395d9bdf01f697ba8830110e3e78c63d77cb5"
TOKENIZER = ("bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594")      # as the model card
SAMPLING_STEPS, EPS = 128, 1e-5                    # generate_samples defaults

PROMPTS = [
    "the old lighthouse keeper climbed the stairs every evening to light the lamp .",
    "scientists have discovered a new species of small frog living in the mountains of peru .",
    "in may we will perform at the prague spring festival for the first time .",
    "the recipe calls for two cups of flour , a pinch of salt and three eggs .",
    "after the storm , the village gathered in the square to repair the bridge .",
]


def load_langflow(n_layers: int, device="cpu"):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    model = AutoModelForMaskedLM.from_pretrained(LANGFLOW_REPO, revision=LANGFLOW_REVISION, trust_remote_code=True,
                                                 torch_dtype=torch.float32)
    t = torch.linspace(1.0 - EPS, EPS, SAMPLING_STEPS)
    gamma_1 = float(model.proposal(t)[0])
    bb = model.backbone
    bb.blocks = bb.blocks[:n_layers]
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    obs = LangFlowObserver(bb.eval().requires_grad_(False).to(device), gamma_1, tok, model.config.model_length)
    info = {"repo": LANGFLOW_REPO, "revision": LANGFLOW_REVISION, "tokenizer": TOKENIZER[0], "blocks_loaded": n_layers,
            "gamma_1": gamma_1, "seq_len": model.config.model_length,
            "conditioning": "prompt in context: alpha * E[p] at gamma_1 (upstream sampler is unconditional)"}
    return obs, info


class LangFlowObserver:
    """Same interface as cps.elf.Observer where cps/many.py uses it. The prompt 'code' C is the
    block-1 input of the prompt rows; the noise code is the noise itself (G = I, noise_scale 1)."""

    noise_scale = 1.0

    def __init__(self, backbone, gamma_1: float, tokenizer, seq_len: int):
        self.bb, self.gamma_1, self.tokenizer, self.seq_len = backbone, gamma_1, tokenizer, seq_len

    @property
    def d_e(self):
        return self.bb.config.hidden_size

    @property
    def device(self):
        return self.bb.self_cond_proj.weight.device

    @property
    def dtype(self):
        return self.bb.self_cond_proj.weight.dtype

    @property
    def depth(self):
        return len(self.bb.blocks)

    def double(self):
        return LangFlowObserver(copy.deepcopy(self.bb).double(), self.gamma_1, self.tokenizer, self.seq_len)

    def tokenize(self, text):
        return torch.tensor(self.tokenizer(text, add_special_tokens=False).input_ids, dtype=torch.long)

    def n_generated(self, P):
        return self.seq_len - P

    def embedding(self):
        return self.bb.vocab_embed._get_embedding()

    def _alpha(self):
        return float(torch.sigmoid(torch.tensor(-self.gamma_1, dtype=torch.float64)).sqrt())

    def _input(self, z):
        """Block-1 input of rows z: z + self_cond_proj([z, 0])."""
        return z + self.bb.self_cond_proj(torch.cat([z, torch.zeros_like(z)], dim=-1))

    @torch.no_grad()
    def encode(self, ids):
        """Block-1 input of the prompt rows, (P, 768)."""
        z = self._alpha() * self.embedding()[ids.to(self.device)].to(self.dtype)
        return self._input(z)

    def code_matrix(self, dtype=None):
        return torch.eye(self.d_e, device=self.device, dtype=dtype or self.dtype)

    def code_whitener(self, dtype=torch.float32):
        """(M, M_inv) with k = w @ M: row = k (I + W_a^T) = w B^T, B^T orthonormal."""
        W = torch.eye(self.d_e, dtype=torch.float64) + \
            self.bb.self_cond_proj.weight[:, :self.d_e].detach().double().cpu().T
        A, s, _ = torch.linalg.svd(W, full_matrices=False)
        return (torch.diag(1 / s) @ A.T).to(dtype), (A @ torch.diag(s)).to(dtype)

    def hidden(self, C, v, layer):
        return self.hidden_from_code(C, v, layer)

    def hidden_from_code(self, C, k, layer):
        """C (B, P, 768) prompt input rows, k = v (B, J, 768) -> H^layer of the generated rows."""
        if layer > self.depth:
            raise ValueError(f"layer {layer} > {self.depth} loaded blocks")
        gen = self._input(k)
        if layer == 0:
            return gen
        P = C.shape[1]
        x = torch.cat([C.to(gen.dtype), gen], dim=1)
        sigma = torch.full((x.shape[0],), self.gamma_1, device=x.device, dtype=x.dtype)
        sm = self.bb.sigma_map             # upstream's forward builds the sinusoid in float32 only
        c = torch.nn.functional.silu(sm.mlp(sm.timestep_embedding(sigma, sm.frequency_embedding_size).to(x.dtype)))
        cos_sin = self.bb.rotary_emb(x)
        for blk in self.bb.blocks[:layer]:
            x = blk(x, cos_sin, c=c)
        return x[:, P:]
