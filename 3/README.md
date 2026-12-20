# Person 3 - Model 2: Pretrained Multilingual Encoder (`xlm-roberta-base`)

**Owner:** Person 3  
**Notebook:** [Person3_Model2_XLMR (1).ipynb](file:///D:/universty%20courses/4/1/NLP/project/3/Person3_Model2_XLMR%20(1).ipynb)  
**Hardware Run:** Google Colab T4 GPU (`torch 2.14.1+cu130`, AMP `fp16`)  
**Seed:** `42` | **Max Length:** `128` | **Data Source:** Person 1 (`../1/data/processed/`)

---

## Selected Hyperparameters (Validation-Only Grid Search)
- **LID (`hp_search_lid.csv`, 8 configs):** `lr=5e-5`, `batch_size=16`, `weighted_loss=True`, `epochs=5`, `patience=2` (best val Macro-F1 = `0.9996` in search).
- **Sentiment (`hp_search_sent.csv`, 12 configs):** `lr=2e-5`, `batch_size=16`, `weighted_loss=False`, `epochs=6`, `patience=2` (best val Macro-F1 = `0.6441` in search).

---

## Key Verified Results (Extracted to `tables/`)

| Task | Variant | In-Domain Test (Macro-F1) | Team Gold `n=99` (Macro-F1) | `Gold-20 EG` (2-cls / 3-cls) | Notes |
|---|---|---:|---:|---:|---|
| LID | `XLM-R` (raw) | `0.9989` | `0.5823` `[0.496, 0.662]` | `0.9238` / `0.6158` | Franco recall `0.000`, Hi-En ZS `0.5980` |
| LID | **`XLM-R` (Franco-norm train+test)** | **`0.9998`** | **`0.8890`** `[0.805, 0.955]` | `0.9435` / `0.6290` | **Franco recall `99.18%`**, Hi-En ZS `0.6201` |
| LID | `XLM-R + Char-CNN` (raw) | `0.9997` | `0.6381` `[0.555, 0.714]` | **`0.9499`** / `0.6333` | Franco recall `6.9%`, **Hi-En ZS `0.6596`** |
| Sentiment | `XLM-R` (raw, `no_obj`) | `0.6715` | `0.4693` `[0.399, 0.544]` | - | `Neutral F1 = 0.0541` on Gold |
| Sentiment | **`XLM-R` (norm train+test, `no_obj`)** | **`0.6773`** | **`0.5627`** `[0.479, 0.650]` | - | `+9.34%` Macro-F1 over raw on Gold |
| Sentiment | `XLM-R + Char-CNN` (raw, `no_obj`) | `0.6274` | `0.4179` `[0.355, 0.476]` | - | Hurts sentiment vs base XLM-R |
| Sentiment | `XLM-R` (`full 3-class`, weighted, raw train) | `0.5904` | `0.6058` (`norm`: **`0.7213`**) | - | Benefits from 3× more Neutral examples |

> **Important Honesty Note:** LID training data uses **silver** script-based labels (only `0.2%` of Latin tokens are `AR`). The `0.8890` Gold Team Macro-F1 after Franco normalization is a **zero-Franco-training transfer** result. Also, `gold20_eg` contains **0 `OTHER` tokens**, so `Macro-F1 (2 present classes)` is the fair metric alongside `Token Accuracy`.

---

## Local Folder Contents
- `figures/` - `model2_xlmr_architecture.png` + 5 extracted Colab GPU plots (`tokenization_fertility.png`, `curves_lid.png`, `curves_sentiment.png`, `lid_confusion_matrices.png`, `sentiment_confusion_matrices.png`).
- `tables/` - `results_all.csv`, `final_summary.csv`, `hp_search_lid.csv`, `hp_search_sent.csv`, `selected_hparams.json`, `ablation_franco_lid.csv`, `ablation_franco_sent.csv`, `ablation_char.csv`, `tokenization_fertility.csv`.
