"""
Shared Text Cleaning, Token-Level Language Tagging & Switch-Point Analysis Utilities.

Design principle (from NLP_Final_Project.pdf §4.2):
- NEVER blindly remove punctuation, negation, or emojis (they carry sentiment & switch cues).
- Track switch points (intra-sentential switching) and script composition (AR / EN / Franco)
  so Evaluation & Error Analysis (Persons 2, 3, 4) can slice F1 directly.
"""

from __future__ import annotations

import html
import re
from typing import Dict, List, Tuple

from .franco_normalizer import (
    ARABIC_CHAR_RE,
    HASHTAG_RE,
    MENTION_RE,
    PUNCT_ONLY_RE,
    PURE_NUMBER_RE,
    URL_RE,
    has_arabizi_pattern,
    is_english_like,
)

# Canonical project label spaces
LID_TAGS = ["AR", "EN", "OTHER"]
LID_LABEL2ID = {"AR": 0, "EN": 1, "OTHER": 2}
LID_ID2LABEL = {v: k for k, v in LID_LABEL2ID.items()}

SENTIMENT_3_LABELS = ["Negative", "Neutral", "Positive"]
SENTIMENT_3_LABEL2ID = {"Negative": 0, "Neutral": 1, "Positive": 2}

SENTIMENT_4_LABELS = ["Neutral", "Objective", "Positive", "Negative"]
SENTIMENT_4_LABEL2ID = {"Neutral": 0, "Objective": 1, "Positive": 2, "Negative": 3}

# Canonical Script_Type categories (matches Team Annotation Sheet guidelines)
SCRIPT_CATEGORIES = [
    "Arabic Only",
    "Franco Only",
    "Mixed (AR+EN)",
    "Mixed (Franco+EN)",
    "Mixed (AR+Franco)",
    "Mixed (AR+EN+Franco)",
    "English Only",
]

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_social_text(text: str, replace_urls: bool = True, replace_mentions: bool = False) -> str:
    """Gentle social-media cleaning that keeps sentiment punctuation, emojis, and code switches."""
    if not isinstance(text, str):
        return ""
    s = html.unescape(text)
    s = ZERO_WIDTH_RE.sub("", s)
    s = s.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
    if replace_urls:
        s = URL_RE.sub("<URL>", s)
    if replace_mentions:
        s = MENTION_RE.sub("<USER>", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def canonicalize_script_type(raw_label: str) -> str:
    """Fix spacing/formatting inconsistencies like 'Mixed(AR+Franco)' -> 'Mixed (AR+Franco)'."""
    if not isinstance(raw_label, str):
        return "Unknown"
    s = MULTI_SPACE_RE.sub(" ", raw_label.strip())
    s = s.replace("Mixed(", "Mixed (")
    return s


def infer_script_type(tokens: List[str], tags: List[str]) -> str:
    """Deterministically infer Script_Type from tokens and AR/EN/OTHER tags."""
    has_ar_script = False
    has_franco = False
    has_en = False
    for tok, tag in zip(tokens, tags):
        if tag == "AR":
            if ARABIC_CHAR_RE.search(tok):
                has_ar_script = True
            elif re.search(r"[A-Za-z]", tok):
                has_franco = True
        elif tag == "EN":
            has_en = True
        elif tag == "OTHER":
            # Count named entities in Arabic or Latin script (e.g. الدحيح, cs50p, Watchdogs)
            if ARABIC_CHAR_RE.search(tok):
                has_ar_script = True
            elif re.search(r"[A-Za-z]", tok) and not URL_RE.fullmatch(tok) and not MENTION_RE.fullmatch(tok):
                has_en = True
    if has_ar_script and has_en and has_franco:
        return "Mixed (AR+EN+Franco)"
    if has_ar_script and has_en:
        return "Mixed (AR+EN)"
    if has_franco and has_en:
        return "Mixed (Franco+EN)"
    if has_ar_script and has_franco:
        return "Mixed (AR+Franco)"
    if has_ar_script:
        return "Arabic Only"
    if has_franco:
        return "Franco Only"
    if has_en:
        return "English Only"
    return "Other Only"


def script_silver_tag_token(token: str) -> str:
    """
    Rule-based silver LID tagger for Arabic-English script-separated corpora
    (e.g. MagedSaeed/arabic-english-code-switching-text).
    Clearly documented as SILVER (not gold) in dataset provenance.
    """
    if not token:
        return "OTHER"
    if (token in ("<URL>", "<USER>") or URL_RE.fullmatch(token)
            or MENTION_RE.fullmatch(token) or HASHTAG_RE.fullmatch(token)
            or PURE_NUMBER_RE.fullmatch(token) or PUNCT_ONLY_RE.fullmatch(token)):
        return "OTHER"
    if ARABIC_CHAR_RE.search(token):
        return "AR"
    if re.search(r"[A-Za-z]", token):
        if has_arabizi_pattern(token):
            return "AR"
        return "EN"
    return "OTHER"


def compute_switch_stats(tags: List[str]) -> Dict[str, float | int]:
    """Compute language-switching metadata for Error Analysis (Option 1 §Evaluation)."""
    core = [t for t in tags if t in ("AR", "EN")]
    n_switches = sum(1 for a, b in zip(core, core[1:]) if a != b)
    n_ar = sum(1 for t in tags if t == "AR")
    n_en = sum(1 for t in tags if t == "EN")
    n_other = sum(1 for t in tags if t == "OTHER")
    cmi = 0.0
    if core:
        cmi = round(100.0 * (1.0 - max(n_ar, n_en) / len(core)), 2)
    return {
        "n_tokens": len(tags),
        "n_ar": n_ar,
        "n_en": n_en,
        "n_other": n_other,
        "n_switches": n_switches,
        "has_switch": int(n_switches > 0),
        "cmi": cmi,  # Code-Mixing Index (Gambäck & Das, 2014)
    }


def check_token_tag_alignment(tokens: List[str], tags: List[str]) -> Tuple[bool, int, int]:
    """Validate strict 1:1 token-to-tag alignment."""
    return len(tokens) == len(tags), len(tokens), len(tags)


def infer_english_protection_check(tokens: List[str]) -> int:
    """Count tokens recognized as common English words (useful in EDA)."""
    return sum(1 for t in tokens if is_english_like(t))
