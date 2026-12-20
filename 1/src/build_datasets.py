"""
Reproducible End-to-End Dataset Engineering Pipeline (Person 1 — Option 1).

Run:
    python src/build_datasets.py

Design guarantees:
- Fixed random seed (42) everywhere for full reproducibility.
- Zero data leakage: deduplication BEFORE splitting, vocab fitted ONLY on train.
- Original raw files in project/ are never modified.
- All outputs are documented in data/processed/data_contract.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import openpyxl
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.franco_normalizer import (  # noqa: E402
    ARABIC_CHAR_RE,
    CURATED_EGY_FRANCO,
    FrancoNormalizer,
    normalize_arabic_script,
)
from src.preprocessing import (  # noqa: E402
    LID_ID2LABEL,
    LID_LABEL2ID,
    SENTIMENT_3_LABEL2ID,
    SENTIMENT_4_LABEL2ID,
    canonicalize_script_type,
    check_token_tag_alignment,
    clean_social_text,
    compute_switch_stats,
    infer_script_type,
    script_silver_tag_token,
)
from src.tokenizer import CharVocabulary, Vocabulary, tokenize_text, whitespace_tokenize  # noqa: E402

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROC = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"

DEFAULT_TAKEOUT_XLSX = Path(
    r"D:\takeout-20261211T212449Z-2-001\Takeout\Drive\NLP Project - Team Annotation Sheet (Option 1).xlsx"
)
LATEST_XLSX_OVERRIDE = DATA_RAW / "team_sheet_latest.xlsx"

# Carefully transcribed from b910a953-0954-4dc7-9928-1e8ad327e400.pdf pp. 1-2
# Replace automatically if data/raw/team_sheet_latest.xlsx is provided.
FATIMAH_PDF_ROWS: List[Tuple[int, str, str, str, str, str, str]] = [
    (51, "Fatimah Ahmed", "ana ta3ban nafseyan w mesh 3ayez akalem 7ad", "AR AR AR AR AR AR AR AR AR", "أنا تعبان نفسيا ومش عايز أكلم حد", "Negative", "Franco Only"),
    (52, "Fatimah Ahmed", "el concert kan amazing bgd", "AR EN AR EN AR", "الحفلة كانت رائعة جدا", "Positive", "Mixed (Franco+EN)"),
    (53, "Fatimah Ahmed", "انا مش مصدقة ان el result طلعت كده", "AR AR AR AR AR EN AR AR", "أنا مش مصدقة إن النتيجة طلعت كده", "Positive", "Mixed (AR+EN+Franco)"),
    (54, "Fatimah Ahmed", "kont mestanya el episode دي mn zaman", "AR AR AR EN AR AR AR", "كنت مستنية الحلقة دي من زمان", "Neutral", "Mixed (AR+EN+Franco)"),
    (55, "Fatimah Ahmed", "النهاردة كان يوم طويل جدا", "AR AR AR AR AR", "النهاردة كان يوم طويل جدا", "Neutral", "Arabic Only"),
    (56, "Fatimah Ahmed", "I really enjoyed el day النهاردة", "EN EN EN AR EN AR", "استمتعت جدا باليوم النهاردة", "Positive", "Mixed (AR+EN+Franco)"),
    (57, "Fatimah Ahmed", "el lecture kan boring awy", "AR EN AR EN AR", "المحاضرة كانت مملة أوي", "Negative", "Mixed (Franco+EN)"),
    (58, "Fatimah Ahmed", "مش عارفة ليه the weather is so weird", "AR AR AR EN EN EN EN EN", "مش عارفة ليه الطقس غريب جدا", "Neutral", "Mixed (AR+EN)"),
    (59, "Fatimah Ahmed", "ana 3ayza aroo7 el beach bokra", "AR AR AR AR EN AR", "أنا عايزة أروح الشاطئ بكرة", "Neutral", "Mixed (Franco+EN)"),
    (60, "Fatimah Ahmed", "This place is beautiful بجد", "EN EN EN EN AR", "المكان ده جميل بجد", "Positive", "Mixed (AR+EN)"),
    (61, "Fatimah Ahmed", "el project محتاج شغل kteer", "AR EN AR AR AR", "المشروع محتاج شغل كتير", "Neutral", "Mixed (AR+EN+Franco)"),
    (62, "Fatimah Ahmed", "كان نفسي احضر بس I was busy", "AR AR AR AR EN EN EN", "كان نفسي أحضر بس كنت مشغولة", "Neutral", "Mixed (AR+EN)"),
    (63, "Fatimah Ahmed", "ana mesh fahma el question خالص", "AR AR AR AR EN AR", "أنا مش فاهمة السؤال خالص", "Negative", "Mixed (AR+EN+Franco)"),
    (64, "Fatimah Ahmed", "The food was delicious جدا", "EN EN EN EN AR", "الأكل كان لذيذ جدا", "Positive", "Mixed (AR+EN)"),
    (65, "Fatimah Ahmed", "el result mesh zay ma kont expected", "AR EN AR AR AR AR EN", "النتيجة مش زي ما كنت متوقعة", "Negative", "Mixed (Franco+EN)"),
    (66, "Fatimah Ahmed", "مبسوطة جداً بالنتيجة الحمد لله", "AR AR AR AR", "مبسوطة جدا بالنتيجة الحمد لله", "Positive", "Arabic Only"),
    (67, "Fatimah Ahmed", "ana kont mestanya el result mn zaman", "AR AR AR AR AR EN AR AR", "أنا كنت مستنية النتيجة من زمان", "Neutral", "Mixed (Franco+EN)"),
    (68, "Fatimah Ahmed", "el weather النهاردة kan beautiful", "AR EN AR AR EN", "الجو النهاردة كان جميل", "Positive", "Mixed (Franco+EN)"),
    (69, "Fatimah Ahmed", "I can't believe اننا خلصنا el project", "EN EN EN AR AR AR AR EN", "مش مصدقة إننا خلصنا المشروع", "Positive", "Mixed (AR+EN+Franco)"),
    (70, "Fatimah Ahmed", "الامتحان كان difficult awy", "AR AR AR EN AR", "الامتحان كان صعب أوي", "Negative", "Mixed (AR+EN+Franco)"),
    (71, "Fatimah Ahmed", "ana mesh 3arfa a5od decision", "AR AR AR AR AR EN", "أنا مش عارفة أخد قرار", "Neutral", "Mixed (Franco+EN)"),
    (72, "Fatimah Ahmed", "The movie كان boring بصراحة", "EN EN AR EN AR", "الفيلم كان ممل بصراحة", "Negative", "Mixed (AR+EN)"),
    (73, "Fatimah Ahmed", "el food kan tasty gedan", "AR EN AR EN AR", "الأكل كان لذيذ جدا", "Positive", "Mixed (Franco+EN)"),
    (74, "Fatimah Ahmed", "مش عارفة why everyone is angry", "AR AR AR EN EN EN", "مش عارفة ليه كل الناس متضايقة", "Neutral", "Mixed (AR+EN)"),
    (75, "Fatimah Ahmed", "ana far7ana en el interview 3ada كويس", "AR AR AR AR EN AR AR AR", "أنا فرحانة إن المقابلة عدت كويس", "Positive", "Mixed (AR+EN+Franco)"),
]

# Exact verified tag alignment repairs for known broken rows in the raw sheet
TAG_REPAIRS: Dict[int, Tuple[List[str], str]] = {
    51: (["AR"] * 8, "Removed 1 extra AR tag (8 words vs 9 tags)"),
    66: (["AR"] * 5, "Added 1 missing AR tag (5 words vs 4 tags)"),
    67: (["AR", "AR", "AR", "AR", "EN", "AR", "AR"], "Removed 1 extra AR tag (7 words vs 8 tags)"),
    69: (["EN", "EN", "EN", "AR", "AR", "AR", "EN"], "Removed 1 extra AR tag (7 words vs 8 tags)"),
    70: (["AR", "AR", "EN", "AR"], "Removed 1 extra AR tag (4 words vs 5 tags)"),
    71: (["AR", "AR", "AR", "AR", "EN"], "Removed 1 extra AR tag (5 words vs 6 tags)"),
    74: (["AR", "AR", "EN", "EN", "EN", "EN"], "Fixed swapped tag for 'why' (AR -> EN, aligned 6:6)"),
    75: (["AR", "AR", "AR", "AR", "EN", "AR", "AR"], "Removed 1 extra AR tag (7 words vs 8 tags)"),
    87: (["AR", "AR", "EN", "EN", "EN", "AR", "AR", "EN", "AR"], "Merged split '?' into 'emta?' tag (9 words vs 10 tags)"),
    100: (["AR", "AR", "AR", "EN", "AR", "OTHER"], "Added missing OTHER tag for standalone '؟' (6 words vs 5 tags)"),
}


def norm_dedup_key(text: str) -> str:
    """Aggressive normalized key ONLY for deduplication / leakage checking."""
    s = clean_social_text(text).lower()
    s = normalize_arabic_script(s, unify_alef=True, unify_yaa=True, strip_diacritics=True)
    s = re.sub(r"[^\w\u0600-\u06FF]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def write_jsonl(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def compute_weights(labels: List[int]) -> Dict[str, float]:
    classes = np.array(sorted(set(labels)))
    w = compute_class_weight(class_weight="balanced", classes=classes, y=np.array(labels))
    return {str(int(c)): round(float(v), 4) for c, v in zip(classes, w)}


# ---------------------------------------------------------------------------
# 1. Build Franco Lexicon & Parallel Normalization Benchmark
# ---------------------------------------------------------------------------
def build_franco_normalization() -> FrancoNormalizer:
    print("[1/6] Building Franco lexicon & parallel normalization splits...")
    arbml_path = DATA_RAW / "arabizi_transliteration" / "train-00000-of-00001-600f00d132ab2179.parquet"
    lexicon: Dict[str, str] = {}
    if arbml_path.exists():
        df = pd.read_parquet(arbml_path)
        for _, row in df.iterrows():
            src = str(row["Arabize"]).strip().lower()
            tgt = str(row["Arabic"]).strip()
            if (not src or not tgt or src == "nan" or tgt == "nan"
                    or not ARABIC_CHAR_RE.search(tgt) or " " in src):
                continue
            # Prefer shortest/first clean Arabic mapping if duplicate key
            if src not in lexicon:
                lexicon[src] = tgt

    normalizer = FrancoNormalizer(lexicon)
    lex_out = DATA_PROC / "normalization" / "franco_lexicon.json"
    normalizer.save_lexicon(lex_out)
    # Also save interim copy
    normalizer.save_lexicon(DATA_INTERIM / "arabizi_lexicon.json")

    # Parallel sentence splits from ArabiziKit (MIT)
    ak_dir = DATA_RAW / "arabizi_kit"
    norm_proc = DATA_PROC / "normalization"
    norm_proc.mkdir(parents=True, exist_ok=True)
    split_counts = {}
    for split_in, split_out in [("train.json", "train.csv"), ("dev.json", "val.csv"), ("test.json", "test.csv")]:
        p = ak_dir / split_in
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            payload = json.load(f)
        rows = []
        for entry in payload.get("entries", []):
            arabizi = clean_social_text(entry.get("arabizi", ""))
            ref = clean_social_text(entry.get("reference", ""))
            if not arabizi or not ref:
                continue
            pred = normalizer.normalize_text(arabizi)
            rows.append({
                "id": entry.get("id", ""),
                "arabizi": arabizi,
                "reference_arabic": ref,
                "baseline_norm": pred,
                "dialect": entry.get("dialect", "unknown"),
                "source": "arabizikit_mit",
            })
        out_df = pd.DataFrame(rows)
        out_df.to_csv(norm_proc / split_out, index=False, encoding="utf-8-sig")
        split_counts[split_out] = len(out_df)

    # Extra Egyptian test set from medievalo/arabizi-msa-transliteration
    med_test = DATA_RAW / "arabizi_msa_transliteration" / "test-00000-of-00001.parquet"
    if med_test.exists():
        mdf = pd.read_parquet(med_test)
        rows = []
        for i, r in mdf.iterrows():
            la = clean_social_text(r["latin"])
            ar = clean_social_text(r["arabic"])
            rows.append({
                "id": f"med_eg_{i}",
                "arabizi": la,
                "reference_arabic": ar,
                "baseline_norm": normalizer.normalize_text(la),
                "dialect": "egyptian",
                "source": "medievalo_test_egyptian",
            })
        pd.DataFrame(rows).to_csv(norm_proc / "test_egyptian_extra.csv", index=False, encoding="utf-8-sig")
        split_counts["test_egyptian_extra.csv"] = len(rows)

    print(f"   Lexicon size: {len(normalizer.lexicon):,} (curated overrides: {len(CURATED_EGY_FRANCO)})")
    print(f"   Parallel splits: {split_counts}")
    return normalizer


# ---------------------------------------------------------------------------
# 2. Merge, Audit & Clean the 100-Row Self-Annotated Team Sheet
# ---------------------------------------------------------------------------
def build_self_annotated(normalizer: FrancoNormalizer) -> Tuple[pd.DataFrame, List[dict]]:
    print("[2/6] Auditing & cleaning Self-Annotated Team Sheet...")
    xlsx_path = LATEST_XLSX_OVERRIDE if LATEST_XLSX_OVERRIDE.exists() else DEFAULT_TAKEOUT_XLSX
    using_override = LATEST_XLSX_OVERRIDE.exists()
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb["Data"]

    raw_rows = []
    for r in range(2, ws.max_row + 1):
        vals = [ws.cell(r, c).value for c in range(1, 8)]
        if vals[0] is None:
            continue
        id_ = int(float(vals[0]))
        raw_text = "" if vals[2] is None else str(vals[2])
        if raw_text.strip():
            raw_rows.append({
                "id": id_,
                "annotator": "" if vals[1] is None else str(vals[1]),
                "raw_text": raw_text,
                "lang_tags": "" if vals[3] is None else str(vals[3]),
                "normalized_text_orig": "" if vals[4] is None else str(vals[4]),
                "sentiment": "" if vals[5] is None else str(vals[5]),
                "script_type_orig": "" if vals[6] is None else str(vals[6]),
                "source_file": "team_sheet_latest.xlsx" if using_override else "takeout_xlsx_20261210",
            })

    # If using the Dec 10 xlsx (missing Fatimah's 51-75), fill with verified PDF transcription
    present_ids = {r["id"] for r in raw_rows}
    if not using_override:
        for tup in FATIMAH_PDF_ROWS:
            if tup[0] not in present_ids:
                raw_rows.append({
                    "id": tup[0],
                    "annotator": tup[1],
                    "raw_text": tup[2],
                    "lang_tags": tup[3],
                    "normalized_text_orig": tup[4],
                    "sentiment": tup[5],
                    "script_type_orig": tup[6],
                    "source_file": "pdf_manual_transcription_b910a953",
                })

    raw_rows.sort(key=lambda x: x["id"])
    raw_df = pd.DataFrame(raw_rows)
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(DATA_INTERIM / "self_annotated_100_raw_merged.csv", index=False, encoding="utf-8-sig")

    cleaning_log = []
    cleaned_rows = []
    seen_keys: Dict[str, int] = {}

    for rec in raw_rows:
        id_ = rec["id"]
        issues = []

        # Strip annotator whitespace (fixes Marina ID 78 Excel COUNTIF bug!)
        ann_clean = re.sub(r"\s+", " ", rec["annotator"]).strip()
        if ann_clean != rec["annotator"]:
            issues.append(f"Stripped whitespace from Annotator ({rec['annotator']!r} -> {ann_clean!r})")

        raw_clean = clean_social_text(rec["raw_text"])
        tokens = whitespace_tokenize(raw_clean)
        tags = whitespace_tokenize(rec["lang_tags"].upper())

        # Fix token-tag alignment bugs & known tag-swap corrections
        ok, wc, tc = check_token_tag_alignment(tokens, tags)
        if id_ in TAG_REPAIRS and len(TAG_REPAIRS[id_][0]) == wc and (not ok or tags != TAG_REPAIRS[id_][0]):
            tags, msg = TAG_REPAIRS[id_]
            issues.append(f"Tag alignment FIXED: {msg}")
        elif not ok:
            issues.append(f"UNRESOLVED tag mismatch: words={wc}, tags={tc}")

        # Fix invalid tags if any
        bad_tags = [t for t in tags if t not in LID_LABEL2ID]
        if bad_tags:
            issues.append(f"Unexpected tag values: {bad_tags}")

        # Canonicalize & verify Script_Type
        st_orig = canonicalize_script_type(rec["script_type_orig"])
        if st_orig != rec["script_type_orig"].strip():
            issues.append(f"Formatting fix Script_Type: {rec['script_type_orig']!r} -> {st_orig!r}")
        st_inferred = infer_script_type(tokens, tags) if len(tokens) == len(tags) else st_orig
        if st_orig != st_inferred:
            issues.append(f"Script_Type corrected by tags: {st_orig!r} -> {st_inferred!r}")

        # Sentiment normalization
        sent = rec["sentiment"].strip().title()
        if sent not in SENTIMENT_3_LABEL2ID:
            issues.append(f"Unexpected sentiment label: {sent!r}")

        # Rule-consistent Normalized_Text (preserves English words verbatim!)
        norm_clean = " ".join(normalizer.normalize_tokens(tokens, tags)) if len(tokens) == len(tags) else normalizer.normalize_text(raw_clean)

        # Duplicate detection
        dk = norm_dedup_key(raw_clean)
        is_dup = False
        if dk in seen_keys:
            is_dup = True
            issues.append(f"EXACT DUPLICATE of ID {seen_keys[dk]} (dropped from gold test)")
        else:
            seen_keys[dk] = id_

        stats = compute_switch_stats(tags)
        if issues:
            cleaning_log.append({
                "id": id_,
                "annotator": ann_clean,
                "source_file": rec["source_file"],
                "issues": " | ".join(issues),
            })

        cleaned_rows.append({
            "id": id_,
            "annotator": ann_clean,
            "raw_text": raw_clean,
            "tokens": tokens,
            "tags": tags,
            "tag_ids": [LID_LABEL2ID.get(t, 2) for t in tags],
            "normalized_text_pipeline": norm_clean,
            "normalized_text_orig": clean_social_text(rec["normalized_text_orig"]),
            "sentiment": sent,
            "sentiment_id": SENTIMENT_3_LABEL2ID.get(sent, 1),
            "script_type": st_inferred,
            "script_type_orig": rec["script_type_orig"].strip(),
            "is_duplicate": int(is_dup),
            "source_file": rec["source_file"],
            **stats,
        })

    clean_df = pd.DataFrame(cleaned_rows)
    log_df = pd.DataFrame(cleaning_log)
    clean_df.to_csv(DATA_INTERIM / "self_annotated_100_cleaned.csv", index=False, encoding="utf-8-sig")
    log_df.to_csv(DATA_INTERIM / "self_annotated_cleaning_log.csv", index=False, encoding="utf-8-sig")

    # Export unique gold rows (no duplicates, strict 1:1 aligned)
    gold_df = clean_df[(clean_df["is_duplicate"] == 0) & (clean_df["tokens"].str.len() == clean_df["tags"].str.len())].copy()
    gold_lid_records = [
        {
            "id": f"team_{int(r['id'])}",
            "text": r["raw_text"],
            "tokens": r["tokens"],
            "tags": r["tags"],
            "tag_ids": r["tag_ids"],
            "text_normalized": r["normalized_text_pipeline"],
            "script_type": r["script_type"],
            "n_switches": int(r["n_switches"]),
            "has_switch": int(r["has_switch"]),
            "cmi": float(r["cmi"]),
            "label_source": "gold_team_annotated" if "xlsx" in r["source_file"] else "gold_team_pdf_verified",
            "annotator": r["annotator"],
        }
        for _, r in gold_df.iterrows()
    ]
    write_jsonl(gold_lid_records, DATA_PROC / "lid" / "test_gold_team.jsonl")

    sent_out = gold_df[["id", "raw_text", "normalized_text_pipeline", "sentiment", "sentiment_id", "script_type", "n_switches", "cmi"]].copy()
    sent_out.rename(columns={"raw_text": "text", "normalized_text_pipeline": "text_normalized", "sentiment_id": "label", "sentiment": "label_name"}, inplace=True)
    (DATA_PROC / "sentiment").mkdir(parents=True, exist_ok=True)
    sent_out.to_csv(DATA_PROC / "sentiment" / "test_gold_team_sentiment.csv", index=False, encoding="utf-8-sig")

    print(f"   Raw merged: {len(raw_df)} | Unique aligned gold: {len(gold_df)} | Logged fixes: {len(log_df)}")
    print(f"   Duplicates dropped: {int(clean_df['is_duplicate'].sum())}")
    return gold_df, gold_lid_records


# ---------------------------------------------------------------------------
# 3. Clean & Split ASTD Sentiment Analysis Dataset
# ---------------------------------------------------------------------------
def build_astd_sentiment(normalizer: FrancoNormalizer, gold_texts: set[str]) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("[3/6] Cleaning & splitting ASTD Sentiment dataset...")
    RAW_ROOT = PROJECT_ROOT.parent  # Original untouched raw files stay in project/
    astd_path = RAW_ROOT / "train-00000-of-00001.parquet"
    df = pd.read_parquet(astd_path)
    orig_n = len(df)

    id2name4 = {0: "Neutral", 1: "Objective", 2: "Positive", 3: "Negative"}
    df["text"] = df["tweet"].astype(str).apply(clean_social_text)
    df["dedup_key"] = df["text"].apply(norm_dedup_key)
    df["label_4_name"] = df["label"].map(id2name4)

    # Drop empty and exact/normalized duplicates
    df = df[df["dedup_key"].str.len() > 0].copy()
    n_empty = orig_n - len(df)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["dedup_key"], keep="first").copy()
    n_dups = before_dedup - len(df)

    # Also ensure zero overlap with gold team test set
    n_gold_overlap = int(df["dedup_key"].isin(gold_texts).sum())
    df = df[~df["dedup_key"].isin(gold_texts)].copy()

    # Gentle normalization column (for ablation comparison!)
    df["text_normalized"] = df["text"].apply(lambda s: normalizer.normalize_text(s, normalize_ar=True))
    df["token_count"] = df["text"].apply(lambda s: len(tokenize_text(s)))
    df.to_csv(DATA_INTERIM / "astd_cleaned.csv", index=False, encoding="utf-8-sig")

    sent_dir = DATA_PROC / "sentiment"
    sent_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "raw_rows": orig_n,
        "dropped_empty": n_empty,
        "dropped_duplicates": n_dups,
        "dropped_gold_overlap": n_gold_overlap,
        "clean_rows": len(df),
    }

    def save_variant(sub_df: pd.DataFrame, label_col: str, name_col: str, suffix: str) -> pd.DataFrame:
        tr, tmp = train_test_split(sub_df, test_size=0.20, random_state=SEED, stratify=sub_df[label_col])
        va, te = train_test_split(tmp, test_size=0.50, random_state=SEED, stratify=tmp[label_col])
        # Strict leakage check
        assert set(tr["dedup_key"]).isdisjoint(va["dedup_key"]), f"Leak train-val {suffix}"
        assert set(tr["dedup_key"]).isdisjoint(te["dedup_key"]), f"Leak train-test {suffix}"
        assert set(va["dedup_key"]).isdisjoint(te["dedup_key"]), f"Leak val-test {suffix}"

        cols = ["text", "text_normalized", label_col, name_col, "token_count"]
        for split_name, part in [("train", tr), ("val", va), ("test", te)]:
            out = part[cols].copy().rename(columns={label_col: "label", name_col: "label_name"})
            out.to_csv(sent_dir / f"{split_name}_{suffix}.csv", index=False, encoding="utf-8-sig")

        info[f"variant_{suffix}"] = {
            "train": len(tr),
            "val": len(va),
            "test": len(te),
            "train_dist": tr[name_col].value_counts().to_dict(),
            "class_weights": compute_weights(tr[label_col].tolist()),
        }
        return tr

    # Variant A: 4-class original ASTD (0=Neutral, 1=Objective, 2=Positive, 3=Negative)
    save_variant(df.copy(), "label", "label_4_name", "4class")

    # Variant B: 3-class (Objective merged -> Neutral) -> matches Team Sheet 3 classes, keeps all data
    df3 = df.copy()
    df3["label_3_name"] = df3["label_4_name"].replace({"Objective": "Neutral"})
    df3["label_3"] = df3["label_3_name"].map(SENTIMENT_3_LABEL2ID)
    tr_3 = save_variant(df3, "label_3", "label_3_name", "3class")

    # Variant C: 3-class subjective only (Objective dropped) -> cleaner balanced sentiment!
    df3_no = df3[df3["label_4_name"] != "Objective"].copy()
    tr_3_no = save_variant(df3_no, "label_3", "label_3_name", "3class_no_obj")

    print(f"   ASTD raw={orig_n} -> clean={len(df)} (dups={n_dups}, empty={n_empty}, gold_overlap={n_gold_overlap})")
    print(f"   3-class (all): {len(df3)} | 3-class (no Objective): {len(df3_no)}")
    return tr_3, tr_3_no, info


# ---------------------------------------------------------------------------
# 4. Build Arabic-English Code-Switching LID Splits + Gold-20 + Zero-Shot Dev
# ---------------------------------------------------------------------------
def build_lid_datasets(normalizer: FrancoNormalizer, gold_keys: set[str]) -> Tuple[List[dict], dict]:
    print("[4/6] Building Arabic-English Code-Switching LID splits...")
    cs_path = DATA_RAW / "ar_en_cs_text" / "train-00000-of-00001.parquet"
    df = pd.read_parquet(cs_path)
    raw_n = len(df)

    records = []
    seen = set(gold_keys)
    dropped_dup = 0
    dropped_short = 0

    for idx, raw_text in enumerate(df["text"].astype(str)):
        txt = clean_social_text(raw_text)
        dk = norm_dedup_key(txt)
        if not dk or len(dk) < 3:
            dropped_short += 1
            continue
        if dk in seen:
            dropped_dup += 1
            continue
        seen.add(dk)

        tokens = tokenize_text(txt)
        if len(tokens) < 3 or len(tokens) > 128:
            dropped_short += 1
            continue
        tags = [script_silver_tag_token(t) for t in tokens]
        # Skip rows without any AR or EN token
        if not any(t in ("AR", "EN") for t in tags):
            dropped_short += 1
            continue

        norm_tokens = normalizer.normalize_tokens(tokens, tags)
        stats = compute_switch_stats(tags)
        st = infer_script_type(tokens, tags)
        records.append({
            "id": f"cs_ar_en_{idx}",
            "text": txt,
            "dedup_key": dk,
            "tokens": tokens,
            "tags": tags,
            "tag_ids": [LID_LABEL2ID[t] for t in tags],
            "text_normalized": " ".join(norm_tokens),
            "script_type": st,
            "label_source": "silver_script_magedsaeed_mit",
            **stats,
        })

    lid_df = pd.DataFrame(records)
    # Stratified 80 / 10 / 10 by has_switch so CS ratio is identical across splits!
    tr_df, tmp_df = train_test_split(lid_df, test_size=0.20, random_state=SEED, stratify=lid_df["has_switch"])
    va_df, te_df = train_test_split(tmp_df, test_size=0.50, random_state=SEED, stratify=tmp_df["has_switch"])

    assert set(tr_df["dedup_key"]).isdisjoint(va_df["dedup_key"]), "LID train-val leak"
    assert set(tr_df["dedup_key"]).isdisjoint(te_df["dedup_key"]), "LID train-test leak"
    assert set(va_df["dedup_key"]).isdisjoint(te_df["dedup_key"]), "LID val-test leak"
    assert set(tr_df["dedup_key"]).isdisjoint(gold_keys), "LID train-gold leak"

    lid_dir = DATA_PROC / "lid"
    lid_dir.mkdir(parents=True, exist_ok=True)
    drop_cols = ["dedup_key"]
    split_records: Dict[str, List[dict]] = {}
    for split_name, part in [("train", tr_df), ("val", va_df), ("test", te_df)]:
        clean_part = part.drop(columns=drop_cols)
        recs = clean_part.to_dict(orient="records")
        split_records[split_name] = recs
        write_jsonl(recs, lid_dir / f"{split_name}.jsonl")
        # Save compact CSV (space-joined tokens/tags) for convenience
        csv_df = pd.DataFrame({
            "id": clean_part["id"],
            "text": clean_part["text"],
            "tokens_str": clean_part["tokens"].apply(lambda x: " ".join(x)),
            "tags_str": clean_part["tags"].apply(lambda x: " ".join(x)),
            "text_normalized": clean_part["text_normalized"],
            "script_type": clean_part["script_type"],
            "n_tokens": clean_part["n_tokens"],
            "n_switches": clean_part["n_switches"],
            "has_switch": clean_part["has_switch"],
            "cmi": clean_part["cmi"],
        })
        csv_df.to_csv(lid_dir / f"{split_name}.csv", index=False, encoding="utf-8-sig")

    # Token-level distribution & class weights on train ONLY
    train_token_tags = [tid for r in split_records["train"] for tid in r["tag_ids"]]
    tag_counts = {LID_ID2LABEL[k]: train_token_tags.count(k) for k in sorted(LID_ID2LABEL)}

    # Gold-20 Egyptian CS benchmark (CC-BY-4.0)
    g20_path = DATA_RAW / "gold20_ar_eg" / "ar-EG.tsv"
    g20_count = 0
    if g20_path.exists():
        g20 = pd.read_csv(g20_path, sep="\t")
        g20_recs = []
        for _, r in g20.iterrows():
            txt = clean_social_text(str(r["raw"]))
            cs_set = {w.strip().lower() for w in str(r.get("cs_words", "")).split(",") if w.strip()}
            toks = whitespace_tokenize(txt)
            tags = ["EN" if (t.lower().strip(".,!?؟") in cs_set or (t.isascii() and t.isalpha())) else script_silver_tag_token(t) for t in toks]
            st = infer_script_type(toks, tags)
            g20_recs.append({
                "id": str(r["id"]),
                "text": txt,
                "tokens": toks,
                "tags": tags,
                "tag_ids": [LID_LABEL2ID[t] for t in tags],
                "text_normalized": " ".join(normalizer.normalize_tokens(toks, tags)),
                "script_type": st,
                "label_source": "gold20_ar_eg_cc_by_4",
                **compute_switch_stats(tags),
            })
        write_jsonl(g20_recs, lid_dir / "test_gold20_eg.jsonl")
        g20_count = len(g20_recs)

    # Zero-shot Transfer Bonus: labeled LinCE hineng dev split (744 sentences)
    hin_path = DATA_RAW / "lince_hineng_bonus" / "dev-00000-of-00001.parquet"
    hin_count = 0
    if hin_path.exists():
        hdf = pd.read_parquet(hin_path)
        hin_recs = []
        for i, r in hdf.iterrows():
            toks = [str(x) for x in r["sentence"]]
            raw_lbls = [str(x) for x in r["labels"]]
            # Map LinCE hineng labels -> comparable 3-tag view (lang1=EN -> EN, lang2=HI -> NON_EN, else OTHER)
            mapped_tags = ["EN" if l == "lang1" else ("NON_EN" if l in ("lang2", "fw", "mixed") else "OTHER") for l in raw_lbls]
            hin_recs.append({
                "id": f"hineng_dev_{i}",
                "tokens": toks,
                "lince_labels": raw_lbls,
                "mapped_tags": mapped_tags,
                "label_source": "lince_hineng_dev_bonus",
            })
        write_jsonl(hin_recs, lid_dir / "test_zeroshot_hineng_dev.jsonl")
        hin_count = len(hin_recs)

    lid_info = {
        "source": "MagedSaeed/arabic-english-code-switching-text (MIT)",
        "raw_rows": raw_n,
        "dropped_short_or_invalid": dropped_short,
        "dropped_duplicates_or_overlap": dropped_dup,
        "clean_rows": len(lid_df),
        "train": len(tr_df),
        "val": len(va_df),
        "test": len(te_df),
        "code_switched_share_pct": round(100.0 * float(lid_df["has_switch"].mean()), 2),
        "train_token_tag_counts": tag_counts,
        "train_token_class_weights": compute_weights(train_token_tags),
        "gold20_eg_rows": g20_count,
        "zeroshot_hineng_dev_rows": hin_count,
    }
    print(f"   LID raw={raw_n} -> clean={len(lid_df)} (CS share={lid_info['code_switched_share_pct']}%)")
    print(f"   Splits: train={len(tr_df)}, val={len(va_df)}, test={len(te_df)} | gold20={g20_count} | hineng_dev={hin_count}")
    return split_records["train"], lid_info


# ---------------------------------------------------------------------------
# 5. Sample Egyptian Arabizi Corpus (no 853 MB RAM blowup!)
# ---------------------------------------------------------------------------
def sample_egyptian_arabizi(sample_size: int = 10000) -> dict:
    print("[5/6] Sampling 10,000 Egyptian Arabizi documents for EDA/stats...")
    p0 = PROJECT_ROOT.parent / "train-00000-of-00003.parquet"
    pf = pq.ParquetFile(p0)
    total_part0 = pf.metadata.num_rows
    total_all = sum(
        pq.ParquetFile(PROJECT_ROOT.parent / f"train-0000{i}-of-00003.parquet").metadata.num_rows
        for i in range(3)
    )
    rows = []
    for batch in pf.iter_batches(batch_size=2000):
        bdf = batch.to_pandas()
        rows.append(bdf)
        if sum(len(x) for x in rows) >= sample_size:
            break
    sdf = pd.concat(rows, ignore_index=True).head(sample_size).copy()
    sdf["text_len_chars"] = sdf["text"].astype(str).str.len()
    sdf["text_len_words"] = sdf["text"].astype(str).apply(lambda s: len(s.split()))
    sdf["arabizi_digit_count"] = sdf["text"].astype(str).apply(lambda s: len(re.findall(r"[2356789]", s)))
    sdf.to_csv(DATA_INTERIM / "egyptian_arabizi_sample_10k.csv", index=False, encoding="utf-8-sig")
    print(f"   Full corpus rows (3 shards): {total_all:,} | Sample saved: {len(sdf):,}")
    return {
        "total_rows_3_shards": total_all,
        "shard0_rows": total_part0,
        "sample_rows_for_eda": len(sdf),
        "avg_words_per_doc": round(float(sdf["text_len_words"].mean()), 2),
        "median_words_per_doc": round(float(sdf["text_len_words"].median()), 2),
    }


# ---------------------------------------------------------------------------
# 6. Build Traditional Vocabularies (TRAIN ONLY!) & Data Contract
# ---------------------------------------------------------------------------
def build_vocabs_and_contract(
    lid_train: List[dict],
    sent_train_3: pd.DataFrame,
    gold_df: pd.DataFrame,
    astd_info: dict,
    lid_info: dict,
    arabizi_info: dict,
) -> dict:
    print("[6/6] Building train-only vocabularies & data_contract.json...")
    vocab_dir = DATA_PROC / "vocab"
    vocab_dir.mkdir(parents=True, exist_ok=True)

    # Fit word & char vocabs strictly on TRAIN splits (zero leakage!)
    lid_tok_seqs = [r["tokens"] for r in lid_train]
    sent_tok_seqs = [tokenize_text(t) for t in sent_train_3["text"].astype(str)]
    combined_train_seqs = lid_tok_seqs + sent_tok_seqs

    word_vocab = Vocabulary(min_freq=2, lowercase=True).fit(combined_train_seqs, max_size=30000)
    char_vocab = CharVocabulary(min_freq=2).fit_words(combined_train_seqs, max_size=256)

    word_vocab.save(vocab_dir / "word_vocab.json")
    char_vocab.save(vocab_dir / "char_vocab.json")
    with open(vocab_dir / "lid_label2id.json", "w", encoding="utf-8") as f:
        json.dump({"label2id": LID_LABEL2ID, "id2label": LID_ID2LABEL}, f, indent=2)
    with open(vocab_dir / "sentiment_label2id.json", "w", encoding="utf-8") as f:
        json.dump({
            "3class": SENTIMENT_3_LABEL2ID,
            "4class": SENTIMENT_4_LABEL2ID,
        }, f, indent=2)

    contract = {
        "project": "NLP Final Project — Option 1: Cross-Lingual Code-Switching Analyzer",
        "owner": "Person 1 — Dataset Engineering & Preprocessing",
        "random_seed": SEED,
        "split_ratio": "80% train / 10% val / 10% test (stratified, deduplicated before split)",
        "labels": {
            "lid": LID_LABEL2ID,
            "sentiment_3class": SENTIMENT_3_LABEL2ID,
            "sentiment_4class": SENTIMENT_4_LABEL2ID,
        },
        "vocab": {
            "word_vocab_size": len(word_vocab),
            "char_vocab_size": len(char_vocab),
            "special_tokens": ["<PAD>=0", "<UNK>=1", "<BOS>=2", "<EOS>=3"],
            "fitted_on": "LID train + ASTD train_3class ONLY (zero val/test leakage)",
        },
        "datasets": {
            "lid_ar_en": lid_info,
            "sentiment_astd": astd_info,
            "self_annotated_team_gold": {
                "total_rows_merged": 100,
                "unique_aligned_gold_rows": len(gold_df),
                "sentiment_dist": gold_df["sentiment"].value_counts().to_dict(),
                "script_type_dist": gold_df["script_type"].value_counts().to_dict(),
                "code_switched_share_pct": round(100.0 * float(gold_df["has_switch"].mean()), 2),
                "warning": "Rows 51-75 (Fatimah Ahmed) were transcribed from PDF export b910a953-...pdf because the Dec 10 xlsx lacked them. Replace with fresh Google Sheets .xlsx once exported.",
            },
            "egyptian_arabizi_corpus": arabizi_info,
        },
        "known_raw_data_warnings": [
            "lid_hineng_test.csv in project root is Hindi-English UNLABELED test split (0 tags) — excluded from AR-EN training.",
            "Official LinCE lid_msaea.zip (ritual.uh.edu) timed out during automated fetch and is MSA-Egyptian Arabic (Arabic script), NOT Arabic-English.",
            "3-part Egyptian Arabizi parquet (~853 MB, 571,524 docs) is UNPAIRED raw text; parallel Franco->Arabic pairs were sourced from MIT-licensed rabeeeehh/arabizi-kit-corpus + arbml/Arabizi_Transliteration.",
        ],
        "checksums_sha256_prefix": {
            "lid_train.jsonl": sha256_file(DATA_PROC / "lid" / "train.jsonl"),
            "lid_val.jsonl": sha256_file(DATA_PROC / "lid" / "val.jsonl"),
            "lid_test.jsonl": sha256_file(DATA_PROC / "lid" / "test.jsonl"),
            "lid_test_gold_team.jsonl": sha256_file(DATA_PROC / "lid" / "test_gold_team.jsonl"),
            "sent_train_3class.csv": sha256_file(DATA_PROC / "sentiment" / "train_3class.csv"),
            "sent_train_3class_no_obj.csv": sha256_file(DATA_PROC / "sentiment" / "train_3class_no_obj.csv"),
            "word_vocab.json": sha256_file(vocab_dir / "word_vocab.json"),
        },
    }
    with open(DATA_PROC / "data_contract.json", "w", encoding="utf-8") as f:
        json.dump(contract, f, ensure_ascii=False, indent=2)

    print(f"   word_vocab={len(word_vocab):,} | char_vocab={len(char_vocab):,}")
    print(f"   Saved data_contract.json -> {DATA_PROC / 'data_contract.json'}")
    return contract


def main() -> None:
    for d in [DATA_INTERIM, DATA_PROC, FIG_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    normalizer = build_franco_normalization()
    gold_df, _ = build_self_annotated(normalizer)
    gold_keys = {norm_dedup_key(t) for t in gold_df["raw_text"].tolist()}
    tr_3, _, astd_info = build_astd_sentiment(normalizer, gold_keys)
    lid_train, lid_info = build_lid_datasets(normalizer, gold_keys)
    arabizi_info = sample_egyptian_arabizi(sample_size=10000)
    build_vocabs_and_contract(lid_train, tr_3, gold_df, astd_info, lid_info, arabizi_info)
    print("\nDONE! All Person 1 processed datasets built with ZERO leakage.")


if __name__ == "__main__":
    main()
