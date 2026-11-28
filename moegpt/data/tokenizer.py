from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable, List
import tiktoken

@dataclass
class GPT2Tokenizer:
    encoding_name: str = 'gpt2'
    _enc: 'tiktoken.Encoding' = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._enc = tiktoken.get_encoding(self.encoding_name)

    @property
    def vocab_size(self) -> int:
        return self._enc.n_vocab

    @property
    def eot_token(self) -> int:
        return self._enc.eot_token

    def encode(self, s: str) -> List[int]:
        return self._enc.encode_ordinary(s)

    def decode(self, ids: Iterable[int]) -> str:
        n = self._enc.n_vocab
        (out, chunk) = ([], [])
        for i in ids:
            if 0 <= i < n:
                chunk.append(i)
            else:
                if chunk:
                    out.append(self._enc.decode(chunk))
                    chunk = []
                out.append(f'<pad:{i}>')
        if chunk:
            out.append(self._enc.decode(chunk))
        return ''.join(out)
