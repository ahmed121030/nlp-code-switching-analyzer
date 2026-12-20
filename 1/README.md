# NLP Final Project — Option 1 (Person 1 Deliverables)

**Cross-Lingual Code-Switching Analyzer**  
**Role:** Person 1 — Dataset Engineering & Preprocessing  
**Seed:** `42` (fully reproducible, zero data leakage)

## Folder Structure

- `src/franco_normalizer.py` — Hybrid lexicon (`19,454` entries + `165` Egyptian overrides) + rule-based Franco→Arabic normalizer (protects English words, preserves emojis/punctuation).
- `src/tokenizer.py` — Traditional word-level `Vocabulary` (`18,154`) & `CharVocabulary` (`256`) for Model 1 & character-level ablations.
- `src/preprocessing.py` — Gentle social-media cleaning, script silver tagger, switch-point & CMI metrics, 1:1 alignment checker.
- `src/build_datasets.py` — Reproducible end-to-end build script generating every file in `data/interim/` and `data/processed/`.
- `src/generate_figures.py` — Generates 5 high-DPI EDA & audit figures in `figures/`.
- `notebooks/01_dataset_exploration.ipynb` — Complete EDA deliverable.
- `notebooks/02_data_cleaning_and_pipeline.ipynb` — Cleaning audit, Franco normalizer evaluation, tokenization & zero-leakage assertions.
- `docs/DATASET_DESCRIPTION.md` — Report-ready Sections 2 & 3.
- `docs/ANNOTATION_GUIDELINES.md` — Annotation schema, rules, completion audit & 14 logged fixes.
- `docs/TEAM_HANDOFF_CONTRACT.md` — Exact guide & file paths for Persons 2, 3, and 4.
- `data/processed/` — Final leakage-free splits (`lid/`, `sentiment/`, `normalization/`, `vocab/`, `data_contract.json`).

## Reproduce From Scratch

```bash
python src/build_datasets.py
python src/generate_figures.py
```

If a fresh Google Sheets export of the Team Annotation Sheet is placed at `data/raw/team_sheet_latest.xlsx`, `src/build_datasets.py` automatically uses it instead of the Dec 10 Excel + PDF fallback.

## Pending Items for Final Sign-Off

1. **Fresh Google Sheets `.xlsx` export** of the 100-row Team Annotation Sheet (copy to `data/raw/team_sheet_latest.xlsx`) to double-check rows `51–75` (Fatimah Ahmed) verbatim.
2. *(Optional)* Manual download of official LinCE `lid_msaea.zip` if the team wants an additional MSA-vs-Egyptian-Arabic evaluation track (`ritual.uh.edu` timed out from automated fetch).
3. ~~*(Optional Bonus §5.3)* Two members double-annotate 15 overlapping rows to compute Cohen's Kappa IAA.~~ **DONE!** Marina completed `iaa_blind_sample_15rows-1.xlsx` (`data/processed/iaa/iaa_report.json`): strict inter-annotator (`n=10`, `60` tokens) **Sentiment κ = `0.8485` (`90.0%`)**, **LID κ = `1.0000` (`100.0%`)**.
