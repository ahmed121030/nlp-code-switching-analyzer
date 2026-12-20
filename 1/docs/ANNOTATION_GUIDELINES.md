# Annotation Guidelines & Data Quality Audit (Option 1)

This document formalizes the team annotation schema, resolves ambiguities observed during the 100-row annotation sprint, and logs all 14 automated/verified cleaning actions applied to produce `data/processed/lid/test_gold_team.jsonl`.

---

## 1. Schema Definitions

| Column | Allowed Values | Rule |
|---|---|---|
| `Raw_Text` | Raw string | Original user text with mixed scripts/Franco; do not edit spelling or delete punctuation/emojis. |
| `Lang_Tags` | `AR`, `EN`, `OTHER` | Space-separated **word-level** tags with **strict 1:1 token alignment**. |
| `Normalized_Text` | Standard Arabic + English | Convert Franco & extreme dialect noise to clean Arabic; **keep genuine English words untouched** (e.g., `movie`, `update`, `support`). |
| `Sentiment` | `Positive`, `Negative`, `Neutral` | Overall sentence tone; keep balanced across the team. |
| `Script_Type` | `Arabic Only`, `Franco Only`, `Mixed (AR+EN)`, `Mixed (Franco+EN)`, `Mixed (AR+Franco)`, `Mixed (AR+EN+Franco)`, `English Only` | Used to slice error analysis by script mix. |

### Tagging Rules (`Lang_Tags`)
- **`AR`**: Arabic words in Arabic script **and** Egyptian/Arabic words written in Latin/Franco (`gamda`, `3ayez`, `msh`, `el`).
- **`EN`**: Explicit English words written in Latin letters (`movie`, `update`, `support`, `boring`, `deadline`).
- **`OTHER`**: Named entities (`الدحيح`, `cs50p`, `Watchdogs 2`), `@mentions`, `#hashtags`, standalone numbers (`5`, `٤`), punctuation separated by whitespace (`؟`), and emojis (`🔥`, `😍`).

### Punctuation Consistency Rule
- Attached punctuation (`emta?`) is treated as **part of the token** (`AR`), matching the whitespace tokenizer (`1:1`).
- Standalone space-separated punctuation (`bokra ?`) is tagged `OTHER`.
- Do **not** split attached punctuation in `Lang_Tags` without splitting it in `Raw_Text`.

---

## 2. Team Allocation & Completion Audit

| Member | Assigned IDs | Raw Filled | Issue Found | Clean Status |
|---|---|---:|---|---|
| Ahmed | `1 – 25` | 25 / 25 | None (4 NE rows kept as `Mixed (AR+EN)`) | 25 / 25 |
| Engy Ahmed Ali | `26 – 50` | 25 / 25 | None | 25 / 25 |
| Fatimah Ahmed | `51 – 75` | 25 / 25* | 6 tag-count mismatches, 1 swapped tag (`why`), 1 `Script_Type` | 25 / 25 |
| Marina Ashraf | `76 – 100` | 25 / 25 | Leading spaces on ID 78 (`COUNTIF` showed `24/25`), formatting space ID 80, alignment IDs 87 & 100, exact duplicate of ID 51 on ID 96 | 24 unique / 25 |
| **Total** | **`1 – 100`** | **100** | **14 rows logged & repaired** | **99 unique aligned gold** |

*\*Transcribed from PDF export `b910a953-0954-4dc7-9928-1e8ad327e400.pdf` because the Dec 10 Takeout `.xlsx` had rows `51–75` blank. Drop the updated Google Sheet export at `data/raw/team_sheet_latest.xlsx` and re-run `python src/build_datasets.py` to refresh automatically.*

---

## 3. Exact Cleaning Log Summary (Full CSV: `data/interim/self_annotated_cleaning_log.csv`)

- **ID 51** (Fatimah): Removed 1 extra `AR` tag (`8` words vs `9` tags).
- **ID 66** (Fatimah): Added 1 missing `AR` tag (`5` words vs `4` tags).
- **ID 67** (Fatimah): Removed 1 extra `AR` tag (`7` words vs `8` tags).
- **ID 68** (Fatimah): Updated `Script_Type` `Mixed (Franco+EN)` → `Mixed (AR+EN+Franco)`.
- **ID 69** (Fatimah): Removed 1 extra `AR` tag (`7` words vs `8` tags).
- **ID 70** (Fatimah): Removed 1 extra `AR` tag (`4` words vs `5` tags).
- **ID 71** (Fatimah): Removed 1 extra `AR` tag (`5` words vs `6` tags).
- **ID 74** (Fatimah): Fixed swapped tag for `why` (`AR` → `EN`, aligned `6:6`).
- **ID 75** (Fatimah): Removed 1 extra `AR` tag (`7` words vs `8` tags).
- **ID 78** (Marina): Stripped leading spaces from `Annotator` (`'        Marina Ashraf'` → `'Marina Ashraf'`).
- **ID 80** (Marina): Fixed missing space in `Script_Type` (`Mixed(AR+Franco)` → `Mixed (AR+Franco)`).
- **ID 87** (Marina): Merged split `?` into `emta?` (`9` words vs `10` tags).
- **ID 96** (Marina): Exact duplicate of ID `51` — flagged and excluded from gold test set.
- **ID 100** (Marina): Added missing `OTHER` tag for standalone `؟` (`6` words vs `5` tags) and corrected `Script_Type` → `Mixed (AR+EN+Franco)`.

---

## 4. Measured Inter-Annotator Agreement (Bonus §5.3 — Completed!)

Second annotator **Marina Ashraf** independently re-annotated a stratified blind 15-row sample (`iaa_blind_sample_15rows-1.xlsx`, `94` tokens total; full JSON: `data/processed/iaa/iaa_report.json`). To keep the measurement scientifically strict, we separate **inter-annotator agreement** (rows authored by Ahmed, Engy, and Fatimah) from **intra-annotator consistency** (Marina's own 5 rows: `78, 79, 80, 86, 91`):

| Scope | Sentences | Tokens | Sentiment Exact % | Sentiment Cohen's κ | LID Exact % | LID Cohen's κ | Landis & Koch Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| **Strict Inter-Annotator (excl. Marina's rows)** | **10** | **60** | **90.00%** | **0.8485** | **100.00%** | **1.0000** | **Almost Perfect** |
| Intra-Annotator (Marina self-consistency) | 5 | 34 | 100.00% | 1.0000 | 94.12% | 0.8373 | Almost Perfect |
| Combined 15-Row Blind Sample | 15 | 94 | 93.33% | 0.9000 | 97.87% | 0.9408 | Almost Perfect |

### Concrete Disagreements Observed (Honest Audit)
- **Sentiment (1/10 inter-annotator disagreement):** ID `71` — `"ana mesh 3arfa a5od decision"` (Fatimah: `Neutral` vs. Marina: `Negative`), reflecting genuine ambiguity between factual indecision and mild frustration.
- **LID (0/60 inter-annotator; 2/34 self-consistency slip):** ID `79` — `"ana msh ready for exams"`, where Marina tagged `ready` and `for` as `AR` instead of `EN` during the blind re-pass.

> *Note:* Our strict blind sample has zero missing tags and `1:1` token alignment on all `15/15` rows!
