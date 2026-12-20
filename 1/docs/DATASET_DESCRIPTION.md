# Dataset Description (Report Sections 2 & 3 Ready)

**Project:** Cross-Lingual Code-Switching Analyzer (NLP Final Project — Option 1)  
**Owner:** Person 1 — Dataset Engineering & Preprocessing  
**Random Seed:** `42` (Stratified `80% / 10% / 10%` splits after deduplication)

---

## 1. Datasets Summary

| Task | Dataset & Source | License | Raw Size | Clean / Used Size | Label Provenance |
|---|---|---|---:|---:|---|
| **Token-level LID (AR-EN)** | `MagedSaeed/arabic-english-code-switching-text` | MIT | 12,480 | **12,126** (`9,700` / `1,213` / `1,213`) | Script-based **silver** labels (`AR`, `EN`, `OTHER`) |
| **LID & Sentiment Gold Eval** | Team Self-Annotated Sheet (4 annotators) | Internal | 100 | **99** unique aligned rows | **Gold** human labels (includes Franco/Arabizi; strict blind IAA: Sentiment κ=`0.8485`, LID κ=`1.0000` on `n=10`) |
| **LID Gold Linguistic Bench** | `TigreGotico/arabic-dialects-gold20-code-switch` (`ar-EG.tsv`) | CC-BY-4.0 | 20 | **20** Egyptian CS sentences | Linguistic reference set |
| **Sentiment Analysis** | ASTD (`train-00000-of-00001.parquet`) | Research | 9,694 | **9,632** (3-class all) / **3,209** (no Objective) | Human tweet sentiment labels |
| **Franco Corpus (EDA/Stats)** | Egyptian Arabizi 3-shard parquet (`train-0000{0..2}-of-00003.parquet`) | Unpaired | 571,524 (~853 MB) | 10,000 EDA sample | Unpaired raw Egyptian Franco text |
| **Franco→Arabic Parallel** | `rabeeeehh/arabizi-kit-corpus` | MIT | 323 | **226 / 48 / 49** (`train/val/test`) | Parallel Arabizi→Arabic with dialect tags |
| **Franco→Arabic Lexicon** | `arbml/Arabizi_Transliteration` + 165 curated Egyptian overrides | Research | 21,499 pairs | **19,454** unique keys | Word-level dictionary |
| **Franco Extra Test** | `medievalo/arabizi-msa-transliteration` (test split) | Research | 49 | **49** Egyptian sentences | Parallel evaluation set |
| **Optional Zero-Shot Bonus** | `HuggMachas/Lince_benchmark_lid_hineng_train_valid` (`dev`) | Research | 744 | **744** labeled Hindi-English | External dev split (§5.3 bonus) |

---

## 2. Important Raw-Data Findings & Honest Limitations

1. **`lid_hineng_test.csv` Exclusion:** The file originally placed in the project folder is the **Hindi-English unlabeled test split** (`1,854` rows, `0` non-empty `lid` labels). It cannot be used for Arabic-English training or evaluation.
2. **Official LinCE `lid_msaea` Note:** In the LinCE benchmark, `lid_msaea` covers **Modern Standard Arabic vs. Egyptian Arabic (both in Arabic script)** rather than Arabic–English code-switching. Automated download from `ritual.uh.edu` also timed out, so we paired a clean public Arabic–English code-switching corpus (`MagedSaeed/arabic-english-code-switching-text`, MIT) with our team's human-annotated Arabic–English–Franco gold set. If `lid_msaea.zip` is later downloaded manually, it can be evaluated separately for dialect-switch analysis.
3. **Silver vs. Gold LID Distinction:** Because the 12,126 Arabic–English sentences are script-separated (`AR` vs `EN` vs `OTHER`), their token tags are **silver script-based labels**, whereas the 99-row team sheet is **gold human-annotated** and contains **Franco/Arabizi tokens** (`AR` in Latin letters). Reporting both scores separately gives an honest view of real-world Franco difficulty.
4. **ASTD Class Imbalance:** `6,470` of `9,694` raw ASTD tweets (`66.7%`) are `Objective`. We provide three clean split variants so Models 2 & 3 can compare fairly:
   - `3class` (`Objective → Neutral`, `n=9,632`, matches team schema, uses class weights).
   - `3class_no_obj` (`Objective` dropped, `n=3,209`, cleaner subjective polarity).
   - `4class` (original ASTD classes).
5. **Unpaired Egyptian Arabizi Corpus:** The three 284 MB parquet shards (`571,524` Egyptian Franco documents) contain **no aligned Arabic targets**, so supervised transliteration cannot be trained directly on them. We sourced parallel Arabizi→Arabic data from MIT-licensed `ArabiziKit` and `arbml/Arabizi_Transliteration`.
6. **Self-Annotated PDF Caveat:** In the initial Takeout Excel file (Dec 10), rows `51–75` (Fatimah Ahmed) were empty, while the exported PDF (`b910a953-...pdf`) showed all 100 rows completed. Rows `51–75` were carefully transcribed from the PDF and audited; replacing them with a fresh `.xlsx` export from Google Sheets (`data/raw/team_sheet_latest.xlsx`) is recommended before final camera-ready submission.

---

## 3. Preprocessing & Tokenization Decisions (§4.2 & §4.3)

- **Gentle Cleaning (No Blind Stripping):** Punctuation (`?`, `؟`, `!`), emojis (`🔥`, `😍`, `😡`), negation words (`مش`, `msh`, `not`), and code-switch tokens are preserved because they carry crucial sentiment and switch-boundary signals. Only zero-width Unicode chars, HTML entities, and stray newlines/tabs are removed; URLs are mapped to `<URL>`.
- **Hybrid Franco Normalization (`src/franco_normalizer.py`):**
  1. Preserves `EN` and `OTHER` tokens verbatim (so `movie`, `update`, `support`, `crunchy` are never corrupted).
  2. Applies 165 high-precision Egyptian social-media overrides (`3ayez → عايز`, `gamda → جامدة`, `l → ال`, `kam → كام`, `fel → في ال`).
  3. Falls back to the `19,454`-entry `arbml/Arabizi_Transliteration` dictionary and an Arabizi-digit rule-based transliterator (`2→ء, 3→ع, 5→خ, 6→ط, 7→ح, 8→غ, 9→ق`).
  4. Baseline evaluation on `ArabiziKit` test (`n=49`): raw Arabizi token overlap F1 = `0.0099` → hybrid baseline = **`0.1488`** (`0.1649` on the Egyptian subset), close to the dataset's reported human exact-match inter-annotator agreement (`0.171`).
- **Traditional Tokenizer & Vocabularies (`src/tokenizer.py`):**
  - Fitted **strictly on train splits** (`LID train + ASTD train_3class`) to guarantee zero leakage.
  - `word_vocab.json`: **`18,154`** tokens (`<PAD>=0, <UNK>=1, <BOS>=2, <EOS>=3`, `min_freq=2`).
  - `char_vocab.json`: **`256`** characters for the required character-level ablation.

---

## 4. Key EDA Highlights (Figures in `figures/`)

- `figures/01_astd_class_distribution.png` — ASTD 4-class skew vs. team-compatible 3-class variants.
- `figures/02_lid_token_and_switch_eda.png` — Token tag balance, intra-sentential switch count (`85.0%` code-switched), and length distribution.
- `figures/03_team_gold_audit.png` — Team gold set script mix, balanced sentiment (`Pos/Neu/Neg`), and 25/25 completion.
- `figures/04_franco_corpus_and_arabizikit.png` — 10k sample document lengths from the 571k Egyptian Arabizi corpus and ArabiziKit dialects.
- `figures/05_final_split_summary.png` — Final 80/10/10 split sizes across all tasks.
