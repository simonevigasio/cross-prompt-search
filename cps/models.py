"""The models of the multi-model experiment (scripts/run_models.py), behind one interface.

    backend = get(name)
    obs, info = backend.load(n_layers, device)    # observer (cps/many.py interface) + provenance
    backend.depth                                  # number of blocks of the full model
    backend.prompts(obs, n)                        # [(text, ids)]: the first n prompts
    backend.swaps(obs, ids, n_swaps, n_positions, seed)
    obs.n_generated(P)                             # generated (noise) rows for a prompt of P tokens
    backend.token(obs, id)                         # printable token

Models:
  bn767-random   ELF-B random, T5-base, bottleneck 767 (cps/elf.py)      prompt in context
  direct-random  ELF-B random, T5-base, no bottleneck                    prompt in context
  elfb-random    ELF-B random, T5-small, bottleneck 128                  prompt in context
  deen           ELF-B De-En checkpoint (trained)                        prompt in context
  xsum           ELF-B XSum checkpoint (trained), n = 1088               prompt in context (XSum documents)
  cola-dlm       Cola DLM (trained; cps/cola.py)                         prompt in context, QK-norm
  pixart-alpha   PixArt-α XL-2 512 (trained; cps/pixart.py)              cross-attention
  plaid          Plaid 1B (trained; cps/plaid.py)                        prompt in context (not upstream's sampler)
  langflow       LangFlow LM1B (trained; cps/langflow.py)                prompt in context (unconditional model); k = d
"""

from dataclasses import dataclass
from typing import Callable

import torch

from cps.data import Swap


@dataclass(frozen=True)
class Backend:
    name: str
    depth: int
    load: Callable            # (n_layers, device) -> (obs, info)
    prompts: Callable         # (obs, n) -> [(text, ids)]
    swaps: Callable           # (obs, ids, n_swaps, n_positions, seed) -> [Swap]
    token: Callable           # (obs, id) -> str
    # Default (q, start) problems per GPU batch, and per local-minimum-check batch. LM keeps the
    # graph of every block up to the observed one: PixArt (1024 x 1152 rows, 28 blocks) and
    # Plaid (256 x 2048, 24 blocks) need far smaller batches than ELF or Cola (16 rows).
    chunk: int = 32
    check_chunk: int = 16


# ---- ELF (cps/elf.py) ----------------------------------------------------------------------

_T5_SMALL_EMB = {}


def _elf_load(name):
    def load(n_layers, device):
        from cps.elf import load_model
        from cps.search import double_observer
        obs, info = load_model(name, device=device)
        obs.n_generated = lambda P: obs.max_length - P
        obs.double = lambda: double_observer(obs)
        return obs, info
    return load


def _elf_prompts(obs, n):
    from cps.data import select_prompts
    return [(pr.text, pr.ids) for pr in select_prompts(n, 6, 64, seed=0)]


def _xsum_prompts(obs, n):
    from cps.data import XSUM_MAX_LEN, XSUM_MIN_LEN, load_xsum_rows, select_prompts
    return [(pr.text, pr.ids) for pr in select_prompts(n, XSUM_MIN_LEN, XSUM_MAX_LEN, seed=0, rows=load_xsum_rows())]


def _elf_swaps(obs, ids, n_swaps, n_positions, seed):
    from cps.data import make_swaps
    from cps.elf import load_t5
    if "emb" not in _T5_SMALL_EMB:     # every ELF model gets the same swaps (T5-small neighbours)
        _, t5 = load_t5("google-t5/t5-small")
        _T5_SMALL_EMB["emb"] = t5.get_input_embeddings().weight.detach().cpu()
    return make_swaps(ids, _T5_SMALL_EMB["emb"], n_swaps, n_positions, seed=seed)


def _elf(name, prompts=_elf_prompts, **kw):
    return Backend(name, 12, _elf_load(name), prompts, _elf_swaps,
                   lambda obs, i: obs.tokenizer.convert_ids_to_tokens(int(i)), **kw)


# ---- Cola DLM (cps/cola.py) ----------------------------------------------------------------

def _cola_load(n_layers, device):
    from cps.cola import load_cola
    obs, info = load_cola(n_layers, device=device)
    obs.n_generated = lambda P: obs.block_size
    return obs, info


def _cola_prompts(obs, n):
    from cps.cola import PROMPTS
    out = [(t, obs.tokenize(t)) for t in PROMPTS[:n]]
    for t, ids in out:
        if len(ids) % obs.block_size:
            raise ValueError(f"Cola prompt with {len(ids)} tokens, not a multiple of {obs.block_size}: {t!r}")
    return out


def _cola_swaps(obs, ids, n_swaps, n_positions, seed):
    from cps.swaps import make_swaps
    emb = obs.vae.encoder.wte.weight.detach().cpu()
    vocab = obs.tokenizer.get_vocab()
    ordinary = torch.tensor(sorted(i for t, i in vocab.items() if not t.startswith("<|") and i < emb.shape[0]))
    return make_swaps(ids, emb, ordinary, n_swaps, n_positions, seed=seed)


# ---- PixArt-α (cps/pixart.py) --------------------------------------------------------------

def _pixart_load(n_layers, device):
    from cps.pixart import load_pixart
    return load_pixart(n_layers, device=device)


def _pixart_prompts(obs, n):
    from cps.pixart import PROMPTS
    return [(t, obs.tokenize(t)) for t in PROMPTS[:n]]


def _pixart_swaps(obs, ids, n_swaps, n_positions, seed):
    from cps.swaps import make_swaps
    emb = obs.token_embedding()                                  # T5-XXL input embeddings
    special = set(obs.tokenizer.all_special_ids)
    ordinary = torch.tensor([i for i in range(len(obs.tokenizer)) if i not in special and i < emb.shape[0]])
    body = ids[:-1]                                              # never swap the final </s>
    return make_swaps(body, emb, ordinary, n_swaps, n_positions, seed=seed)


# ---- Plaid (cps/plaid.py) ------------------------------------------------------------------

def _plaid_load(n_layers, device):
    from cps.plaid import load_plaid
    return load_plaid(n_layers, device=device)


def _plaid_prompts(obs, n):
    from cps.plaid import PROMPTS
    return [(t, obs.tokenize(t)) for t in PROMPTS[:n]]


def _plaid_swaps(obs, ids, n_swaps, n_positions, seed):
    from cps.swaps import make_swaps
    ordinary = torch.arange(1, obs.E.shape[0])                   # id 0 is the only special token
    return make_swaps(ids, obs.E.cpu(), ordinary, n_swaps, n_positions, seed=seed)


# ---- LangFlow (cps/langflow.py) ------------------------------------------------------------

def _langflow_load(n_layers, device):
    from cps.langflow import load_langflow
    return load_langflow(n_layers, device=device)


def _langflow_prompts(obs, n):
    from cps.langflow import PROMPTS
    return [(t, obs.tokenize(t)) for t in PROMPTS[:n]]


def _langflow_swaps(obs, ids, n_swaps, n_positions, seed):
    from cps.swaps import make_swaps
    emb = obs.embedding().detach().cpu()
    vocab = obs.tokenizer.get_vocab()                            # skip [PAD], [unused*], [CLS], ...
    ordinary = torch.tensor(sorted(i for t, i in vocab.items() if not t.startswith("[") and i < emb.shape[0]))
    return make_swaps(ids, emb, ordinary, n_swaps, n_positions, seed=seed)


BACKENDS = {
    **{n: _elf(n) for n in ("bn767-random", "direct-random", "elfb-random", "deen")},
    # n = 1088 rows instead of 128: about 8x the activations per problem, and attention 70x.
    "xsum": _elf("xsum", _xsum_prompts, chunk=4, check_chunk=2),
    "cola-dlm": Backend("cola-dlm", 24, _cola_load, _cola_prompts, _cola_swaps,
                        lambda obs, i: obs.tokenizer.id_to_token(int(i))),
    "pixart-alpha": Backend("pixart-alpha", 28, _pixart_load, _pixart_prompts, _pixart_swaps,
                            lambda obs, i: obs.tokenizer.convert_ids_to_tokens(int(i)), chunk=4, check_chunk=2),
    "plaid": Backend("plaid", 24, _plaid_load, _plaid_prompts, _plaid_swaps,
                     lambda obs, i: obs.tokenizer.id_to_token(int(i)), chunk=8, check_chunk=4),
    "langflow": Backend("langflow", 12, _langflow_load, _langflow_prompts, _langflow_swaps,
                        lambda obs, i: obs.tokenizer.convert_ids_to_tokens(int(i))),
}


def get(name: str) -> Backend:
    if name not in BACKENDS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name]


__all__ = ["Backend", "BACKENDS", "Swap", "get"]
