# Person 4 - Model 3: Multitask Learning (Shared Encoder + 2 Heads)

**Owner:** Person 4  
**Notebook:** [Model3_Multitask_Learning.ipynb](file:///D:/universty%20courses/4/1/NLP/project/4/Model3_Multitask_Learning.ipynb) (`14/14` code cells executed with **embedded real outputs**!)  
**Seed:** `42` | **Data & Normalizer:** Person 1 (`../1/data/processed/`, `FrancoNormalizer`) | **HF Target:** `xlm-roberta-base` (matched 1:1 with Person 3)

---

## Hardware Transparency Note
- **On Google Colab T4 GPU (`cuda`):** automatically runs `BACKBONE = "xlm-roberta-base"` (`~278M` shared params, FP16 AMP) for an exact apples-to-apples comparison against Person 3's two separate `xlm-roberta-base` models (`~556M` total params).
- **Locally on CPU (`1.0 GB` free RAM):** automatically ran `BACKBONE = "local_bigru_char"` (`2,109,071` params - 2-layer BiGRU + Char-CNN + attention pooling) so every experiment, ablation, curve, confusion matrix, and inference demo is **real and verified** without crashing RAM or fabricating GPU results.

---

## Fixes Applied to Original Draft
1. Replaced the 4-word `FRANCO_MAP` placeholder with Person 1's full `FrancoNormalizer` (19,454-entry lexicon + 165 Egyptian rules, **no gold tags passed**).
2. Fixed paths to load Person 1's `1/data/processed/` splits and removed the silent `toy_data()` fallback.
3. Fixed labels to match `data_contract.json`: `["AR", "EN", "OTHER"]` and integer `["Negative", "Neutral", "Positive"]`.
4. Added word-level `first_pos` evaluation, `test_gold_team` (`99`), `test_gold20_eg` (`20`, both 2-class present and 3-class Macro-F1), 95% bootstrap CIs, switch-boundary accuracy, and Franco-token recall.
5. Added full controlled ablations (`w_sent` tuning, Franco normalization, Char-CNN, and same-backbone Separate vs. Multitask baselines).
6. Populated Section 10 with Person 3's exact Colab T4 GPU results, fixed the Section 11 architecture diagram, and verified live inference on 4 mixed code-switched examples.

---

## Key Verified Local Results (`local_bigru_char`, `tables/summary_results.csv`)

| Run | Params | LID Silver mF1 | LID Gold99 mF1 | Franco Recall | Switch Acc (Gold99) | `Gold-20` (2-cls) | Sent ASTD mF1 | Sent Gold99 mF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mtl_norm_main`** | `2,109,071` | `0.9887` | **`0.8517`** `[0.763, 0.922]` | **`0.9918`** | **`1.0000`** | `0.9406` | `0.3783` | `0.3695` |
| `mtl_raw_ablation` | `2,109,071` | `0.9884` | `0.5912` `[0.500, 0.676]` | `0.0000` | `0.6715` | `0.9157` | `0.4063` | `0.1798` |
| `mtl_norm_nochar` | `2,059,975` | `0.9401` | `0.6593` `[0.584, 0.733]` | `0.9184` | `0.8375` | `0.6624` | `0.4199` | `0.4325` |
| `sep_lid_norm` | `2,109,071` | `0.9907` | `0.8644` `[0.780, 0.939]` | `0.9918` | `1.0000` | `0.9434` | - | - |
| `sep_sent_norm` | `2,109,071` | - | - | - | - | - | **`0.4277`** | **`0.4919`** |

**Key takeaway for defense:** Franco normalization boosted Gold99 LID from `0.5912 → 0.8517` (`+26.1%`) and doubled Gold99 Sentiment (`0.1798 → 0.3695`), while Char-CNN prevented a `-19.2%` Gold99 / `-27.8%` Gold20 collapse. Comparing `mtl_norm_main` vs. same-backbone `sep_*_norm` honestly reveals **negative transfer on Sentiment** (`0.4919 → 0.3695`) because LID contributes ~10× more labeled tokens (`133k` vs `2.5k` sentences) to the small shared encoder.
