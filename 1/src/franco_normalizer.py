"""
Franco (Arabizi) -> Arabic Normalization Pipeline.

Combines:
1. Domain lexicon built from `arbml/Arabizi_Transliteration` (21k+ word pairs)
   plus curated Egyptian social-media Franco entries.
2. Context-aware safeguards so genuine English words (e.g., movie, update,
   support, deadline, presentation) are NEVER corrupted or transliterated.
3. Optional Arabic-script normalization (Alef/Yaa/Taa-Marbuta/tatweel/diacritics)
   while preserving punctuation, emojis, and negation cues needed for sentiment.
4. Rule-based fallback transliterator for out-of-vocabulary Franco tokens
   containing Arabizi digits (2, 3, 5, 6, 7, 8, 9).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
ARABIC_DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
TATWEEL_RE = re.compile(r"\u0640+")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#[\w\u0600-\u06FF]+")
LATIN_WORD_RE = re.compile(r"^[A-Za-z0-9'\u2019-]+$")
ARABIZI_DIGIT_RE = re.compile(r"[2356789]")
PURE_NUMBER_RE = re.compile(r"^[\d\u0660-\u0669.,:%+-]+$")
PUNCT_ONLY_RE = re.compile(r"^[^\w\u0600-\u06FF]+$", re.UNICODE)
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")

# Core Egyptian social-media Franco dictionary (high-precision overrides)
CURATED_EGY_FRANCO: Dict[str, str] = {
    "3ayez": "عايز", "3ayz": "عايز", "3ayza": "عايزة", "3aiz": "عايز",
    "3arfa": "عارفة", "3aref": "عارف", "3arf": "عارف", "3a3raf": "أعرف",
    "a3raf": "أعرف", "a5od": "أخد", "a7gez": "أحجز", "a5eran": "أخيرا",
    "akalem": "أكلم", "anam": "أنام", "aroo7": "أروح", "as2al": "أسأل",
    "ana": "أنا", "anta": "أنت", "enta": "أنت", "enty": "أنتي", "ehna": "إحنا",
    "e7na": "إحنا", "el": "ال", "al": "ال", "el-": "ال", "l": "ال", "fel": "في ال", "kam": "كام",
    "3al": "على ال", "3ala": "على", "3an": "عن", "3ashan": "عشان", "3shan": "عشان",
    "7ad": "حد", "7aga": "حاجة", "7elw": "حلو", "7elwa": "حلوة", "7ewar": "حوار",
    "7abbeen": "حابين", "7abeby": "حبيبي", "7amdulillah": "الحمد لله",
    "al7amdulillah": "الحمد لله", "el7amdulillah": "الحمد لله",
    "5alas": "خلاص", "5ales": "خالص", "5amees": "خميس",
    "8areeb": "غريب", "8areeba": "غريبة", "ghareeba": "غريبة",
    "ba2a": "بقى", "ba2aly": "بقالي", "ba2et": "بقت", "bgd": "بجد", "begad": "بجد",
    "besabab": "بسبب", "bokra": "بكرة", "bsraha": "بصراحة", "bsor3a": "بسرعة",
    "bt5las": "بتخلص", "bey": "بي", "de": "دي", "di": "دي", "da": "ده", "dh": "ده",
    "dawa": "دوا", "eddy": "إدي", "eh": "إيه", "emta": "إمتى", "embare7": "امبارح",
    "en": "إن", "enna": "إننا", "eno": "إنه", "f": "في", "fe": "في", "fa": "ف",
    "f3ln": "فعلا", "fahma": "فاهمة", "far7": "فرح", "far7ana": "فرحانة",
    "gamda": "جامدة", "gamed": "جامد", "gamela": "جميلة", "gam3a": "جامعة",
    "gaw": "جو", "gedan": "جدا", "gdn": "جدا", "gma3a": "جماعة", "gmila": "جميلة",
    "hanebda2": "هنبدأ", "haneshof": "هنشوف", "hanrou7": "هنروح", "hwa": "هو",
    "heya": "هي", "kda": "كده", "keda": "كده", "kan": "كان", "kanet": "كانت",
    "kol": "كل", "kont": "كنت", "kteer": "كتير", "ktier": "كتير", "kways": "كويس",
    "kwayes": "كويس", "la": "لا", "lazeza": "لذيذة", "le": "ل", "leh": "ليه",
    "lesa": "لسه", "lma": "لما", "ma": "ما", "mabsoot": "مبسوط", "mabsoota": "مبسوطة",
    "mawaslsh": "موصلش", "msh": "مش", "mesh": "مش", "mestanya": "مستنية",
    "mkountsh": "مكنتش", "mn": "من", "men": "من", "momken": "ممكن", "momtaz": "ممتاز",
    "mowafe2a": "موافقة", "mwdo3": "موضوع", "nafseyan": "نفسيا", "naharda": "النهاردة",
    "nas": "ناس", "nateega": "نتيجة", "ne3mel": "نعمل", "r7": "رح",
    "sahl": "سهل", "sana": "سنة", "sha8al": "شغال", "shabab": "شباب",
    "shabaka": "شبكة", "sharekat": "شركات", "shoftaha": "شفتها", "shokran": "شكرا",
    "shwaya": "شوية", "ta2a": "طاقة", "ta3ban": "تعبان", "ta3bt": "تعبت",
    "tagroba": "تجربة", "tayebeen": "طيبين", "teb3atly": "تبعتلي", "to7fa": "تحفة",
    "w": "و", "wa": "و", "wa7esh": "وحش", "w7sha": "وحشة", "wala": "ولا",
    "ya": "يا", "yom": "يوم", "yomein": "يومين", "zaman": "زمان", "zay": "زي",
    "zhe2t": "زهقت", "akl": "أكل", "awi": "أوي", "awy": "أوي", "aywa": "أيوة",
    "batats": "بطاطس", "ahh": "آه", "ah": "آه", "el-": "ال", "3ada": "عدت",
    "el_naharda": "النهاردة",
}

# Common English words that may collide with Franco transliteration heuristics
COMMON_ENGLISH_PROTECT: set[str] = {
    "a", "an", "the", "i", "you", "your", "youre", "u", "me", "my", "we", "our",
    "he", "she", "it", "its", "they", "this", "that", "is", "are", "was", "were",
    "be", "been", "being", "am", "do", "does", "did", "have", "has", "had",
    "can", "cant", "could", "will", "would", "should", "may", "might", "must",
    "in", "on", "at", "to", "for", "of", "with", "from", "by", "about", "into",
    "over", "after", "before", "up", "out", "off", "down", "no", "not", "so",
    "very", "too", "just", "only", "really", "literally", "please", "tell",
    "good", "bad", "great", "best", "nice", "amazing", "awesome", "perfect",
    "beautiful", "delicious", "tasty", "crunchy", "boring", "irritating",
    "weird", "angry", "tired", "busy", "ready", "happy", "difficult", "overrated",
    "overhyped", "trash", "expected", "suddenly", "available", "online", "offline",
    "movie", "game", "food", "weather", "place", "beach", "concert", "lecture",
    "course", "project", "report", "deadline", "meeting", "exam", "exams",
    "interview", "question", "result", "episode", "series", "match", "ticket",
    "store", "order", "delivery", "refund", "support", "service", "customer",
    "price", "budget", "business", "offer", "design", "quality", "size",
    "phone", "camera", "battery", "laptop", "app", "update", "password",
    "location", "backend", "ai", "flutter", "integrate", "team", "work",
    "burnout", "decision", "part", "level", "four", "weeks", "day", "time",
    "birthday", "words", "advice", "make", "laugh", "need", "study", "more",
    "think", "pay", "attention", "take", "going", "crash", "why", "everyone",
    "believe", "enjoyed", "presentation", "weekend", "believe", "here", "there",
    "how", "what", "when", "where", "who", "all", "and", "or", "but", "if",
}

# Ordered digraph/character rules for OOV Franco tokens that carry Arabizi digits
_OOV_DIGRAPHS: List[Tuple[str, str]] = [
    ("sh", "ش"), ("ch", "ش"), ("kh", "خ"), ("gh", "غ"), ("th", "ث"),
    ("dh", "ذ"), ("ph", "ف"), ("ee", "ي"), ("oo", "و"), ("ou", "و"),
    ("ai", "اي"), ("ei", "ي"), ("ay", "اي"),
]
_OOV_CHARS: Dict[str, str] = {
    "2": "ء", "3": "ع", "4": "ش", "5": "خ", "6": "ط", "7": "ح", "8": "غ", "9": "ق",
    "a": "ا", "b": "ب", "c": "ك", "d": "د", "e": "", "f": "ف", "g": "ج",
    "h": "ه", "i": "ي", "j": "ج", "k": "ك", "l": "ل", "m": "م", "n": "ن",
    "o": "و", "p": "ب", "q": "ق", "r": "ر", "s": "س", "t": "ت", "u": "و",
    "v": "ف", "w": "و", "x": "كس", "y": "ي", "z": "ز",
}


def normalize_arabic_script(text: str, unify_alef: bool = True, unify_yaa: bool = False,
                            strip_diacritics: bool = True) -> str:
    """Normalize Arabic orthographic noise without deleting punctuation or emojis."""
    if not text:
        return ""
    text = ARABIC_DIACRITICS_RE.sub("", text) if strip_diacritics else text
    text = TATWEEL_RE.sub("", text)
    if unify_alef:
        text = re.sub(r"[إأآٱ]", "ا", text)
    if unify_yaa:
        text = text.replace("ى", "ي")
    # Collapse excessive character elongations (e.g. "حلووووو" -> "حلوو")
    text = REPEAT_CHAR_RE.sub(r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_english_like(token: str, protect_set: Optional[set[str]] = None) -> bool:
    low = token.lower().strip(".,!?;:\"'()[]{}؟،")
    pset = protect_set if protect_set is not None else COMMON_ENGLISH_PROTECT
    if low in pset:
        return True
    # Pure ASCII letters with typical English suffixes and no Arabizi digits
    if low.isalpha() and low.isascii() and not ARABIZI_DIGIT_RE.search(low):
        if len(low) >= 4 and low.endswith(("ing", "tion", "ment", "ness", "able", "ible", "ated", "ious", "ful", "less")):
            return True
    return False


def has_arabizi_pattern(token: str) -> bool:
    """Return True if a Latin token contains Arabizi digits mixed with letters."""
    low = token.lower().strip(".,!?;:\"'()[]{}؟،")
    if not low or PURE_NUMBER_RE.match(low):
        return False
    return bool(re.search(r"[a-z]", low) and ARABIZI_DIGIT_RE.search(low))


def rule_based_transliterate(token: str) -> str:
    """Fallback transliteration for OOV Arabizi tokens containing 2/3/5/6/7/8/9."""
    s = token.lower()
    if s.startswith("el") and len(s) > 3 and (ARABIZI_DIGIT_RE.search(s[2:]) or s[2:].isalpha()):
        return "ال" + rule_based_transliterate(s[2:])
    out: List[str] = []
    i = 0
    while i < len(s):
        matched = False
        for dg, ar in _OOV_DIGRAPHS:
            if s.startswith(dg, i):
                out.append(ar)
                i += len(dg)
                matched = True
                break
        if matched:
            continue
        out.append(_OOV_CHARS.get(s[i], s[i]))
        i += 1
    res = "".join(out)
    return res if res else token


class FrancoNormalizer:
    """Hybrid lexicon + rule-based Franco/Arabizi to Arabic normalizer."""

    def __init__(self, lexicon: Optional[Dict[str, str]] = None):
        self.lexicon: Dict[str, str] = {}
        if lexicon:
            self.lexicon.update({k.lower(): v for k, v in lexicon.items()})
        # Curated Egyptian dictionary always overrides noisy entries
        self.lexicon.update(CURATED_EGY_FRANCO)

    @classmethod
    def from_json(cls, path: str | Path) -> "FrancoNormalizer":
        with open(path, "r", encoding="utf-8") as f:
            lex = json.load(f)
        return cls(lex)

    def save_lexicon(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.lexicon, f, ensure_ascii=False, indent=2, sort_keys=True)

    def normalize_token(self, token: str, lang_tag: Optional[str] = None,
                        normalize_ar: bool = False) -> str:
        """
        Normalize a single token while respecting language tags when provided.
        - EN / OTHER tokens are preserved verbatim.
        - AR Latin/Franco tokens are mapped via curated/arbml lexicon or OOV rules.
        """
        if not token:
            return token
        # Preserve URLs, mentions, hashtags, pure numbers, punctuation
        if (URL_RE.fullmatch(token) or MENTION_RE.fullmatch(token)
                or HASHTAG_RE.fullmatch(token) or PURE_NUMBER_RE.fullmatch(token)
                or PUNCT_ONLY_RE.fullmatch(token)):
            return token

        # If already Arabic script
        if ARABIC_CHAR_RE.search(token):
            return normalize_arabic_script(token) if normalize_ar else token

        # Respect explicit tag if caller knows it
        if lang_tag in ("EN", "OTHER"):
            return token

        # Strip wrapping punctuation so "emta?" normalizes to "إمتى؟"
        m = re.match(r"^([^\w]*)(.*?)([^\w]*)$", token, re.UNICODE)
        prefix, core, suffix = m.groups() if m else ("", token, "")
        low = core.lower()
        if not low:
            return token

        # Never corrupt English words unless caller explicitly forced AR
        if lang_tag != "AR" and is_english_like(low):
            return token

        # 1. Exact lexicon lookup (high precision if Arabizi pattern OR curated OR tagged AR)
        if low in CURATED_EGY_FRANCO:
            norm = CURATED_EGY_FRANCO[low]
        elif low in self.lexicon and (lang_tag == "AR" or has_arabizi_pattern(low)):
            norm = self.lexicon[low]
        # 2. Compound Franco prefix like "te/integrate"
        elif "/" in low:
            parts = [self.normalize_token(p, lang_tag=None, normalize_ar=normalize_ar) for p in core.split("/")]
            return prefix + " ".join(parts) + suffix
        # 3. OOV token with clear Arabizi digits (e.g. "mowafe2a", "ba7ebak")
        elif has_arabizi_pattern(low):
            norm = rule_based_transliterate(low)
        else:
            norm = core

        if normalize_ar and ARABIC_CHAR_RE.search(norm):
            norm = normalize_arabic_script(norm)
        return prefix + norm + suffix

    def normalize_tokens(self, tokens: Iterable[str], tags: Optional[Iterable[str]] = None,
                         normalize_ar: bool = False) -> List[str]:
        tok_list = list(tokens)
        if tags is None:
            return [self.normalize_token(t, normalize_ar=normalize_ar) for t in tok_list]
        tag_list = list(tags)
        return [
            self.normalize_token(t, lang_tag=(tag_list[i] if i < len(tag_list) else None),
                                 normalize_ar=normalize_ar)
            for i, t in enumerate(tok_list)
        ]

    def normalize_text(self, text: str, normalize_ar: bool = False) -> str:
        """Normalize raw social-media string end-to-end."""
        if not text:
            return ""
        tokens = text.strip().split()
        out = self.normalize_tokens(tokens, normalize_ar=normalize_ar)
        return re.sub(r"\s+", " ", " ".join(out)).strip()
