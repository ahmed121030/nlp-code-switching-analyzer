"""
Traditional Tokenizer, Word Vocabulary & Character Vocabulary for Model 1
(Scratch PyTorch Transformer) and Character-level Ablation Experiments.

Supports:
- Word-level tokenization preserving punctuation, emojis, hashtags, mentions, URLs.
- Special tokens: <PAD>=0, <UNK>=1, <BOS>=2, <EOS>=3.
- Character-level encoding (for Option 1 Required Ablation: "With and without character-level features").
- Deterministic JSON save/load so Persons 2, 3, 4 share identical IDs.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

# Keep URLs, @mentions, #hashtags, Arabic/Latin words, numbers, and single punctuation/emoji chars
TOKEN_PATTERN = re.compile(
    r"https?://\S+|www\.\S+|@[A-Za-z0-9_]+|#[\w\u0600-\u06FF]+|"
    r"[\u0600-\u06FF\u064B-\u0652]+|[A-Za-z]+(?:['\u2019][A-Za-z]+)?|"
    r"[A-Za-z0-9]*\d+[A-Za-z0-9]*|[^\s]",
    re.UNICODE,
)


def tokenize_text(text: str) -> List[str]:
    """Split social media text into clean tokens without stripping meaning-bearing punctuation/emojis."""
    if not text:
        return []
    return TOKEN_PATTERN.findall(text.strip())


def whitespace_tokenize(text: str) -> List[str]:
    """Whitespace split aligned with the Team Annotation Sheet's 1:1 rule."""
    if not text:
        return []
    return text.strip().split()


class Vocabulary:
    """Deterministic token-to-ID vocabulary with <PAD>, <UNK>, <BOS>, <EOS>."""

    def __init__(self, token2id: Optional[Dict[str, int]] = None, min_freq: int = 1,
                 lowercase: bool = True):
        self.min_freq = min_freq
        self.lowercase = lowercase
        if token2id is None:
            self.token2id: Dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        else:
            self.token2id = dict(token2id)
        self.id2token: Dict[int, str] = {i: t for t, i in self.token2id.items()}

    def __len__(self) -> int:
        return len(self.token2id)

    def _norm(self, tok: str) -> str:
        return tok.lower() if self.lowercase else tok

    def fit(self, sequences: Iterable[Iterable[str]], max_size: Optional[int] = None) -> "Vocabulary":
        counter: Counter[str] = Counter()
        for seq in sequences:
            for tok in seq:
                counter[self._norm(tok)] += 1
        items = [(tok, c) for tok, c in counter.items() if c >= self.min_freq and tok not in self.token2id]
        items.sort(key=lambda x: (-x[1], x[0]))
        if max_size is not None:
            room = max(0, max_size - len(self.token2id))
            items = items[:room]
        for tok, _ in items:
            idx = len(self.token2id)
            self.token2id[tok] = idx
            self.id2token[idx] = tok
        return self

    def encode(self, tokens: Iterable[str], max_len: Optional[int] = None,
               add_special: bool = False) -> List[int]:
        ids = [self.token2id.get(self._norm(t), UNK_ID) for t in tokens]
        if add_special:
            if max_len is not None:
                ids = ids[: max(0, max_len - 2)]
            ids = [BOS_ID] + ids + [EOS_ID]
        elif max_len is not None:
            ids = ids[:max_len]
        return ids

    def pad(self, ids: List[int], max_len: int) -> Tuple[List[int], List[int]]:
        """Return (padded_ids, attention_mask) of length max_len."""
        clipped = ids[:max_len]
        pad_len = max_len - len(clipped)
        mask = [1] * len(clipped) + [0] * pad_len
        return clipped + [PAD_ID] * pad_len, mask

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> List[str]:
        out = []
        for idx in ids:
            tok = self.id2token.get(int(idx), "<UNK>")
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            out.append(tok)
        return out

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "min_freq": self.min_freq,
            "lowercase": self.lowercase,
            "special_tokens": SPECIAL_TOKENS,
            "size": len(self.token2id),
            "token2id": self.token2id,
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            token2id=payload["token2id"],
            min_freq=payload.get("min_freq", 1),
            lowercase=payload.get("lowercase", True),
        )


class CharVocabulary(Vocabulary):
    """Character-level vocabulary for character CNN/BiGRU features in ablation runs."""

    def __init__(self, token2id: Optional[Dict[str, int]] = None, min_freq: int = 2,
                 lowercase: bool = False):
        super().__init__(token2id=token2id, min_freq=min_freq, lowercase=lowercase)

    def fit_words(self, sequences: Iterable[Iterable[str]], max_size: Optional[int] = 512) -> "CharVocabulary":
        char_seqs = ([ch for word in seq for ch in word] for seq in sequences)
        return super().fit(char_seqs, max_size=max_size)

    def encode_word(self, word: str, max_char_len: int = 20) -> List[int]:
        ids = [self.token2id.get(ch, UNK_ID) for ch in word[:max_char_len]]
        return ids + [PAD_ID] * (max_char_len - len(ids))

    def encode_sentence_chars(self, tokens: Iterable[str], max_seq_len: int,
                              max_char_len: int = 20) -> List[List[int]]:
        mat = [self.encode_word(t, max_char_len) for t in list(tokens)[:max_seq_len]]
        empty = [PAD_ID] * max_char_len
        while len(mat) < max_seq_len:
            mat.append(list(empty))
        return mat
