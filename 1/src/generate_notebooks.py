"""Build two documented, valid nbformat v4 Jupyter notebooks for Person 1 deliverables."""

from __future__ import annotations

import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.rstrip("\n").splitlines()],
    }


def save_nb(cells: list[dict], filename: str) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    p = NB_DIR / filename
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=2)
    print("Saved notebook:", p)


def build_eda_notebook() -> None:
    cells = [
        md_cell(
            "# 01 — Dataset Exploration (EDA) | Option 1: Cross-Lingual Code-Switching Analyzer\n"
            "**Owner:** Person 1 — Dataset Engineering & Preprocessing  \n"
            "**Random Seed:** `42`  \n\n"
            "This notebook explores every dataset collected for Option 1:\n"
            "1. **ASTD** (`train-00000-of-00001.parquet`) — Arabic sentiment tweets (`9,694` raw rows).\n"
            "2. **Arabic-English Code-Switching Text** (`MagedSaeed/arabic-english-code-switching-text`, MIT) — `12,480` raw sentences.\n"
            "3. **Egyptian Arabizi Corpus** (`train-0000{0..2}-of-00003.parquet`) — `571,524` raw unpaired documents (`10,000` sampled safely for EDA).\n"
            "4. **ArabiziKit Parallel Corpus** (`MIT`) & **`arbml/Arabizi_Transliteration`** (`21,499` word pairs) for Franco normalization.\n"
            "5. **Team Self-Annotated Gold Sheet** (`100` rows merged from Excel + PDF audit).\n"
            "6. **Raw Data Traps Flagged:** `lid_hineng_test.csv` is unlabeled Hindi-English (`0` tags) and excluded from training."
        ),
        code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "from IPython.display import Image, display\n\n"
            "PROJECT_ROOT = Path('..').resolve()\n"
            "DATA_INTERIM = PROJECT_ROOT / 'data' / 'interim'\n"
            "DATA_PROC = PROJECT_ROOT / 'data' / 'processed'\n"
            "FIG_DIR = PROJECT_ROOT / 'figures'\n\n"
            "contract = json.loads((DATA_PROC / 'data_contract.json').read_text(encoding='utf-8'))\n"
            "print(json.dumps(contract['datasets'], indent=2, ensure_ascii=False)[:1800])"
        ),
        md_cell("## 1. ASTD Sentiment Dataset Audit"),
        code_cell(
            "astd_raw = pd.read_parquet(PROJECT_ROOT.parent / 'train-00000-of-00001.parquet')\n"
            "print('Raw shape:', astd_raw.shape)\n"
            "print('Null values:', astd_raw.isnull().sum().to_dict())\n"
            "print('Exact duplicate tweets:', astd_raw['tweet'].duplicated().sum())\n"
            "print('Raw label counts (0=Neutral, 1=Objective, 2=Positive, 3=Negative):')\n"
            "print(astd_raw['label'].value_counts().sort_index())\n"
            "astd_raw.head(5)"
        ),
        code_cell(
            "display(Image(filename=str(FIG_DIR / '01_astd_class_distribution.png')))"
        ),
        md_cell("## 2. Arabic-English Code-Switching LID Dataset Audit"),
        code_cell(
            "def load_jsonl(path):\n"
            "    with open(path, 'r', encoding='utf-8') as f:\n"
            "        return [json.loads(line) for line in f if line.strip()]\n\n"
            "lid_train = load_jsonl(DATA_PROC / 'lid' / 'train.jsonl')\n"
            "print('LID train sentences:', len(lid_train))\n"
            "print('Code-switched %:', contract['datasets']['lid_ar_en']['code_switched_share_pct'])\n"
            "print('Train token tag counts:', contract['datasets']['lid_ar_en']['train_token_tag_counts'])\n"
            "print('Train token class weights:', contract['datasets']['lid_ar_en']['train_token_class_weights'])\n"
            "pd.DataFrame(lid_train[:5])[['id', 'text', 'script_type', 'n_tokens', 'n_switches', 'cmi']]"
        ),
        code_cell(
            "display(Image(filename=str(FIG_DIR / '02_lid_token_and_switch_eda.png')))"
        ),
        md_cell("## 3. Self-Annotated Team Gold Sheet (100 Rows -> 99 Unique Aligned)"),
        code_cell(
            "team_df = pd.read_csv(DATA_INTERIM / 'self_annotated_100_cleaned.csv')\n"
            "print('Total rows merged:', len(team_df))\n"
            "print('Unique non-duplicate rows:', int((team_df['is_duplicate'] == 0).sum()))\n"
            "print('\\nAnnotator counts (after trimming whitespace bug on ID 78):')\n"
            "print(team_df['annotator'].value_counts().sort_index())\n"
            "print('\\nSentiment counts (unique):')\n"
            "print(team_df[team_df['is_duplicate'] == 0]['sentiment'].value_counts())\n"
            "display(Image(filename=str(FIG_DIR / '03_team_gold_audit.png')))"
        ),
        md_cell("## 4. Egyptian Arabizi Corpus Sample & Parallel Franco-Arabic Resources"),
        code_cell(
            "arb_sample = pd.read_csv(DATA_INTERIM / 'egyptian_arabizi_sample_10k.csv')\n"
            "print('Sample shape:', arb_sample.shape, '(full 3 shards = 571,524 docs, ~853 MB)')\n"
            "print(arb_sample[['text_len_words', 'text_len_chars', 'arabizi_digit_count']].describe().round(1))\n\n"
            "ak_tr = pd.read_csv(DATA_PROC / 'normalization' / 'train.csv')\n"
            "print('\\nArabiziKit parallel train shape:', ak_tr.shape)\n"
            "display(ak_tr[['arabizi', 'reference_arabic', 'baseline_norm', 'dialect']].head(5))\n"
            "display(Image(filename=str(FIG_DIR / '04_franco_corpus_and_arabizikit.png')))"
        ),
        md_cell("## 5. Check `lid_hineng_test.csv` Trap (Why It Cannot Train AR-EN Models)"),
        code_cell(
            "hin = pd.read_csv(PROJECT_ROOT.parent / 'lid_hineng_test.csv')\n"
            "print('Shape:', hin.shape, '| Columns:', hin.columns.tolist())\n"
            "print('Rows with ANY alphabetic LID tag:', int(hin['lid'].str.contains(r'[A-Za-z]', regex=True).sum()))\n"
            "hin.head(3)"
        ),
        md_cell("## 6. Final Leakage-Free Split Overview"),
        code_cell(
            "display(Image(filename=str(FIG_DIR / '05_final_split_summary.png')))"
        ),
    ]
    save_nb(cells, "01_dataset_exploration.ipynb")


def build_cleaning_notebook() -> None:
    cells = [
        md_cell(
            "# 02 — Data Cleaning, Franco Normalization & Leakage-Free Pipeline\n"
            "**Owner:** Person 1 — Dataset Engineering & Preprocessing  \n\n"
            "This notebook demonstrates and verifies:\n"
            "1. Re-running or verifying the deterministic build (`src/build_datasets.py`, `SEED=42`).\n"
            "2. Every single repair logged on the Team Self-Annotated Sheet (`14` logged fixes: alignment, duplicates, whitespace, script type).\n"
            "3. `FrancoNormalizer` hybrid lexicon (`19,454` entries) + rule-based fallback on mixed code-switched examples.\n"
            "4. Traditional `Vocabulary` & `CharVocabulary` encoding/decoding for Model 1 (Scratch Transformer) & Character Ablation.\n"
            "5. Strict **Zero-Data-Leakage Verification** across train / val / test / gold splits."
        ),
        code_cell(
            "import json, sys\n"
            "from pathlib import Path\n"
            "import pandas as pd\n\n"
            "PROJECT_ROOT = Path('..').resolve()\n"
            "sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.franco_normalizer import FrancoNormalizer, normalize_arabic_script\n"
            "from src.tokenizer import Vocabulary, CharVocabulary, tokenize_text\n"
            "from src.build_datasets import norm_dedup_key\n\n"
            "DATA_INTERIM = PROJECT_ROOT / 'data' / 'interim'\n"
            "DATA_PROC = PROJECT_ROOT / 'data' / 'processed'\n"
            "print('Imports OK | Project root:', PROJECT_ROOT)"
        ),
        md_cell("## 1. Self-Annotated Sheet Cleaning Audit Log"),
        code_cell(
            "log_df = pd.read_csv(DATA_INTERIM / 'self_annotated_cleaning_log.csv')\n"
            "print(f'Total rows with documented repairs/flags: {len(log_df)}')\n"
            "log_df"
        ),
        md_cell("## 2. Franco Normalization Pipeline Demonstration"),
        code_cell(
            "norm = FrancoNormalizer.from_json(DATA_PROC / 'normalization' / 'franco_lexicon.json')\n"
            "print('Loaded lexicon size:', len(norm.lexicon))\n\n"
            "examples = [\n"
            "    ('el movie كانت gamda gedan', ['AR','EN','AR','AR','AR']),\n"
            "    ('3ayez a3raf el price kam لو سمحت', ['AR','AR','AR','EN','AR','AR','AR']),\n"
            "    ('ya gma3a el game de amazing bgd 🔥', ['AR','AR','AR','EN','AR','EN','AR','OTHER']),\n"
            "    ('el password msh sha8al w ana zhe2t', ['AR','EN','AR','AR','AR','AR','AR']),\n"
            "    ('tagroba msh lazeza awy w l batats msh crunchy', ['AR','AR','AR','AR','AR','AR','AR','AR','EN']),\n"
            "]\n"
            "rows = []\n"
            "for txt, tags in examples:\n"
            "    rows.append({'Raw': txt, 'Normalized': ' '.join(norm.normalize_tokens(txt.split(), tags))})\n"
            "pd.DataFrame(rows)"
        ),
        md_cell("## 3. Baseline Normalization Score on ArabiziKit Test Set (`n=49`)"),
        code_cell(
            "def token_f1(a, b):\n"
            "    sa = set(normalize_arabic_script(str(a), unify_alef=True, unify_yaa=True).split())\n"
            "    sb = set(normalize_arabic_script(str(b), unify_alef=True, unify_yaa=True).split())\n"
            "    if not sa or not sb: return 0.0\n"
            "    return 2 * len(sa & sb) / (len(sa) + len(sb))\n\n"
            "tdf = pd.read_csv(DATA_PROC / 'normalization' / 'test.csv')\n"
            "raw_f1 = tdf.apply(lambda r: token_f1(r['arabizi'], r['reference_arabic']), axis=1).mean()\n"
            "norm_f1 = tdf.apply(lambda r: token_f1(r['baseline_norm'], r['reference_arabic']), axis=1).mean()\n"
            "eg_f1 = tdf[tdf['dialect']=='egyptian'].apply(lambda r: token_f1(r['baseline_norm'], r['reference_arabic']), axis=1).mean()\n"
            "print(f'Raw Arabizi token F1      : {raw_f1:.4f}')\n"
            "print(f'Baseline Normalizer F1    : {norm_f1:.4f}')\n"
            "print(f'Egyptian Subset F1        : {eg_f1:.4f}')\n"
            "print('Note: ArabiziKit reports human exact-match IAA = 0.171 due to Arabizi ambiguity.')"
        ),
        md_cell("## 4. Traditional Word & Character Vocabularies (Model 1 + Ablation)"),
        code_cell(
            "wvocab = Vocabulary.load(DATA_PROC / 'vocab' / 'word_vocab.json')\n"
            "cvocab = CharVocabulary.load(DATA_PROC / 'vocab' / 'char_vocab.json')\n"
            "print(f'Word vocab size: {len(wvocab):,} | Char vocab size: {len(cvocab):,}')\n\n"
            "sample = 'الفيلم ده overhyped أوي وممل'\n"
            "toks = tokenize_text(sample)\n"
            "ids = wvocab.encode(toks, add_special=True)\n"
            "padded, mask = wvocab.pad(ids, max_len=12)\n"
            "print('Tokens :', toks)\n"
            "print('IDs    :', ids)\n"
            "print('Padded :', padded)\n"
            "print('Mask   :', mask)\n"
            "print('Decoded:', wvocab.decode(padded))"
        ),
        md_cell("## 5. Zero Data Leakage & 1:1 Alignment Verification"),
        code_cell(
            "def load_jsonl(p):\n"
            "    with open(p, 'r', encoding='utf-8') as f:\n"
            "        return [json.loads(line) for line in f if line.strip()]\n\n"
            "# Check LID splits\n"
            "lid_tr = load_jsonl(DATA_PROC / 'lid' / 'train.jsonl')\n"
            "lid_va = load_jsonl(DATA_PROC / 'lid' / 'val.jsonl')\n"
            "lid_te = load_jsonl(DATA_PROC / 'lid' / 'test.jsonl')\n"
            "lid_g  = load_jsonl(DATA_PROC / 'lid' / 'test_gold_team.jsonl')\n\n"
            "k_tr = {norm_dedup_key(r['text']) for r in lid_tr}\n"
            "k_va = {norm_dedup_key(r['text']) for r in lid_va}\n"
            "k_te = {norm_dedup_key(r['text']) for r in lid_te}\n"
            "k_g  = {norm_dedup_key(r['text']) for r in lid_g}\n\n"
            "assert k_tr.isdisjoint(k_va), 'LID train-val leak!'\n"
            "assert k_tr.isdisjoint(k_te), 'LID train-test leak!'\n"
            "assert k_va.isdisjoint(k_te), 'LID val-test leak!'\n"
            "assert k_tr.isdisjoint(k_g),  'LID train-gold leak!'\n\n"
            "for name, split in [('train', lid_tr), ('val', lid_va), ('test', lid_te), ('gold_team', lid_g)]:\n"
            "    bad = [r['id'] for r in split if len(r['tokens']) != len(r['tags']) or len(r['tags']) != len(r['tag_ids'])]\n"
            "    assert not bad, f'Alignment error in {name}: {bad}'\n\n"
            "# Check Sentiment splits\n"
            "for var in ['3class', '3class_no_obj', '4class']:\n"
            "    s_tr = {norm_dedup_key(t) for t in pd.read_csv(DATA_PROC / 'sentiment' / f'train_{var}.csv')['text']}\n"
            "    s_va = {norm_dedup_key(t) for t in pd.read_csv(DATA_PROC / 'sentiment' / f'val_{var}.csv')['text']}\n"
            "    s_te = {norm_dedup_key(t) for t in pd.read_csv(DATA_PROC / 'sentiment' / f'test_{var}.csv')['text']}\n"
            "    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te), f'Sentiment leak {var}!'\n\n"
            "print('ALL LEAKAGE & 1:1 ALIGNMENT ASSERTIONS PASSED!')"
        ),
    ]
    save_nb(cells, "02_data_cleaning_and_pipeline.ipynb")


if __name__ == "__main__":
    build_eda_notebook()
    build_cleaning_notebook()
