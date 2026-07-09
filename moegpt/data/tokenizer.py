"""GPT-2 BPE tokenizer wrapper (via tiktoken).

Exposes the small encode / decode / vocab_size surface used by the rest of the
package. Uses the standard GPT-2 vocabulary (50,257 tokens).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List

import tiktoken


@dataclass
class GPT2Tokenizer:
    """Pretrained GPT-2 BPE tokenizer."""

    encoding_name: str = "gpt2"
    _enc: "tiktoken.Encoding" = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._enc = tiktoken.get_encoding(self.encoding_name)

    @property
    def vocab_size(self) -> int:
        return self._enc.n_vocab

    @property
    def eot_token(self) -> int:
        return self._enc.eot_token

    def encode(self, s: str) -> List[int]:
        # encode_ordinary skips special tokens — matches nanoGPT's prepare scripts.
        return self._enc.encode_ordinary(s)

    def decode(self, ids: Iterable[int]) -> str:
        return self._enc.decode(list(ids))
