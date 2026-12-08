"""PixArt-α (Chen et al. 2023; PixArt-alpha/PixArt-XL-2-512x512, diffusers) as an observer for
the many-prompt search. The official modules are called directly (pos_embed, adaln_single,
caption_projection, transformer_blocks), so H^l is the pipeline's by construction.

Observation: the first step of PixArtAlphaPipeline (DPM-Solver, 20 steps: t = 999), conditional
branch of the CFG batch:

  prompt    C(p) = T5-XXL encoder states of the prompt tokens (with </s>, no padding: the
            pipeline pads to 120 tokens and masks the padding out of the cross-attention,
            which leaves the real rows unchanged)
  latent    z = v ~ N(0, I) of shape (4, 64, 64) (init_noise_sigma = 1), patchified 2 x 2:
            J = 32 * 32 = 1024 rows, each the 16 numbers of one patch (k = 16 < d = 1152)
  H^l       the image tokens after transformer block l (layer 0 = pos_embed output)

The prompt enters only through cross-attention (case (b) of the injectivity note); adaLN-single
depends on the timestep only; the self-attention runs over the image tokens alone; no QK-norm.
"""

import copy

import torch

PIXART_REPO = "PixArt-alpha/PixArt-XL-2-512x512"
PIXART_REVISION = "50f702106901db6d0f8b67eb88e814c56ded2692"   # pinned snapshot
SAMPLING_STEPS = 20                              # pipeline default

PROMPTS = [
    "A small red fox sitting in the snow under a pine tree at dawn.",
    "An old wooden boat floating on a calm lake surrounded by mountains.",
    "A cup of coffee on a table next to an open book and a pair of glasses.",
    "A futuristic city skyline at night with glowing towers and flying cars.",
    "A bowl of fresh fruit with apples, oranges and grapes on a kitchen counter.",
]


def load_pixart(n_layers: int, device="cpu", repo=PIXART_REPO, revision=PIXART_REVISION):
    from diffusers import DPMSolverMultistepScheduler, PixArtTransformer2DModel
    tr = PixArtTransformer2DModel.from_pretrained(repo, subfolder="transformer", revision=revision,
                                                  torch_dtype=torch.float32)
    tr.transformer_blocks = tr.transformer_blocks[:n_layers]
    sched = DPMSolverMultistepScheduler.from_pretrained(repo, subfolder="scheduler", revision=revision)
    sched.set_timesteps(SAMPLING_STEPS)
    t0 = int(sched.timesteps[0])
    obs = PixArtObserver(tr.eval().requires_grad_(False).to(device), t0, repo=repo, revision=revision)
    info = {"repo": repo, "revision": revision, "blocks_loaded": n_layers, "timestep": t0,
            "latent_size": tr.config.sample_size, "rows": obs.n_rows, "width": tr.config.num_attention_heads *
            tr.config.attention_head_dim, "init_noise_sigma": float(sched.init_noise_sigma)}
    return obs, info


class PixArtObserver:
    """Same interface as cps.elf.Observer where cps/many.py uses it. The noise code is the noise
    itself, patch by patch (G = I, noise_scale = 1)."""

    noise_scale = 1.0

    def __init__(self, transformer, timestep: int, repo=PIXART_REPO, revision=PIXART_REVISION):
        self.tr, self.timestep, self.repo, self.revision = transformer, timestep, repo, revision
        cfg = transformer.config
        self.p, self.channels, self.size = cfg.patch_size, cfg.in_channels, cfg.sample_size
        self.side = self.size // self.p
        self._t5 = self._tok = None

    @property
    def d_e(self):
        return self.channels * self.p * self.p

    @property
    def n_rows(self):
        return self.side * self.side

    @property
    def device(self):
        return self.tr.pos_embed.proj.weight.device

    @property
    def dtype(self):
        return self.tr.pos_embed.proj.weight.dtype

    @property
    def depth(self):
        return len(self.tr.transformer_blocks)

    def n_generated(self, P):
        return self.n_rows

    def double(self):
        o = PixArtObserver(copy.deepcopy(self.tr).double(), self.timestep, self.repo, self.revision)
        return o

    # ---- prompt encoder (T5-XXL), loaded on demand and released after encoding ----------
    @property
    def tokenizer(self):
        if self._tok is None:
            from transformers import T5Tokenizer
            self._tok = T5Tokenizer.from_pretrained(self.repo, subfolder="tokenizer", revision=self.revision)
        return self._tok

    def tokenize(self, text):
        return torch.tensor(self.tokenizer(text, add_special_tokens=True).input_ids, dtype=torch.long)

    def token_embedding(self):
        self._load_t5()
        return self._t5.get_input_embeddings().weight.detach().float().cpu()

    def _load_t5(self):
        if self._t5 is None:
            from transformers import T5EncoderModel
            self._t5 = T5EncoderModel.from_pretrained(self.repo, subfolder="text_encoder", revision=self.revision,
                                                      torch_dtype=torch.float32).eval().requires_grad_(False)
            # 19 GB in float32: on a GPU with less than 30 GB, encode on the CPU (55 short prompts).
            dev = self.device
            if dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory < 30e9:
                dev = torch.device("cpu")
            self._t5_device = dev
            self._t5.to(dev)

    def release_encoder(self):
        self._t5 = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode(self, ids):
        """T5-XXL states of the prompt tokens (P, 4096)."""
        self._load_t5()
        ids = ids.to(self._t5_device)[None]
        out = self._t5(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0]
        return out.to(self.device, self.dtype)

    # ---- the observation ------------------------------------------------------------------
    def code_matrix(self, dtype=None):
        return torch.eye(self.d_e, device=self.device, dtype=dtype or self.dtype)

    def code_whitener(self, dtype=torch.float32):
        """(M, M_inv) with k = w @ M: patch -> row is k W + b with W = conv weight (16 x 1152);
        after whitening it is w B^T + b with B^T orthonormal."""
        W = self.tr.pos_embed.proj.weight.detach().double().reshape(-1, self.d_e).T   # (16, 1152)
        A, s, _ = torch.linalg.svd(W, full_matrices=False)
        return (torch.diag(1 / s) @ A.T).to(dtype), (A @ torch.diag(s)).to(dtype)

    def unpatchify(self, k):
        """(B, J, 16) patches, ordered (channel, i, j) like the conv weight -> (B, 4, H, W) latent."""
        B = k.shape[0]
        x = k.reshape(B, self.side, self.side, self.channels, self.p, self.p)
        return x.permute(0, 3, 1, 4, 2, 5).reshape(B, self.channels, self.size, self.size)

    def hidden(self, C, v, layer):
        return self.hidden_from_code(C, v, layer)

    def hidden_from_code(self, C, k, layer):
        """C (B, P, 4096) T5 states, k = v (B, 1024, 16) noise patches -> H^layer (B, 1024, 1152)."""
        if layer > self.depth:
            raise ValueError(f"layer {layer} > {self.depth} loaded blocks")
        tr = self.tr
        x = tr.pos_embed(self.unpatchify(k))
        if layer == 0:
            return x
        B = x.shape[0]
        t = torch.full((B,), self.timestep, device=x.device, dtype=torch.long)
        t_mod, _ = tr.adaln_single(t, {"resolution": None, "aspect_ratio": None}, batch_size=B, hidden_dtype=x.dtype)
        enc = tr.caption_projection(C.to(x.dtype)).view(B, -1, x.shape[-1])
        for blk in tr.transformer_blocks[:layer]:
            x = blk(x, attention_mask=None, encoder_hidden_states=enc, encoder_attention_mask=None,
                    timestep=t_mod, cross_attention_kwargs=None, class_labels=None)
        return x
