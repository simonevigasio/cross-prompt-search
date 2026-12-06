"""The observed prompt p and 10 prompts q that differ from it in exactly one T5 token.

Swaps are made at the token-ID level (not by re-tokenizing edited text), so every q
has the same length P as p and Hamming distance 1 to it. T5-small and T5-base share
the same SentencePiece vocabulary, so the IDs are identical for both variants.
The tokenizer appends </s>, as in ELF's T5-tokenized datasets.
"""

import torch

BASE_PROMPT = "The quick brown fox jumps over the lazy dog."
# p tokens: ▁The ▁quick ▁brown ▁ fox ▁jump s ▁over ▁the ▁lazy ▁dog . </s>
#           0    1      2      3 4   5     6 7     8    9     10   11 12
SWAPS = [  # (position, replacement token)
    (0, "▁A"), (1, "▁slow"), (2, "▁red"), (4, "cat"), (5, "▁walk"),
    (7, "▁under"), (8, "▁his"), (9, "▁quiet"), (10, "▁cow"), (11, "!"),
]


def make_prompts(tokenizer, text: str = BASE_PROMPT, swaps=SWAPS):
    """Returns (p_ids, [q_ids...], [description...])."""
    p = tokenizer(text, return_tensors="pt").input_ids[0]
    qs, desc = [], []
    for pos, token in swaps:
        new_id = tokenizer.convert_tokens_to_ids(token)
        if new_id == tokenizer.unk_token_id or new_id == p[pos].item():
            raise ValueError(f"bad swap {token!r} at {pos}")
        q = p.clone()
        q[pos] = new_id
        assert (q != p).sum().item() == 1
        qs.append(q)
        old = tokenizer.convert_ids_to_tokens(p[pos].item())
        desc.append(f"{pos}:{old}->{token} | {tokenizer.decode(q, skip_special_tokens=True)}")
    return p, qs, desc


def decode(tokenizer, ids: torch.Tensor) -> str:
    return tokenizer.decode(ids, skip_special_tokens=True)
