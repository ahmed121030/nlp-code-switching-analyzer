# Final Project Report - Option 1: Cross-Lingual Code-Switching Analyzer (Arabic–English–Franco)

**Course:** Natural Language Processing (Year 4, Semester 1, 2026–2027) - Alexandria National University  
**Team Members:** Person 1 (Dataset Engineering, Preprocessing & IAA), Person 2 (Model 1: Scratch PyTorch Transformer), Person 3 (Model 2: Pretrained XLM-RoBERTa Base), Person 4 (Model 3: Multitask Learning)  
**Random Seed:** `42` | **Single Source of Truth:** [data_contract.json](file:///D:/universty%20courses/4/1/NLP/project/1/data/processed/data_contract.json)

---

## 1. Introduction

Egyptian social media text routinely mixes three forms within a single sentence: Arabic script (Modern Standard and Egyptian dialect), English words, and **Franco / Arabizi** (Egyptian Arabic written in Latin letters and digits such as `3ayez`, `7aga`, `gamda`, `gedan`). Standard monolingual NLP pipelines fail on these inputs because subword tokenizers fragment Arabizi unpredictably, script-based heuristics misclassify Latin-script Arabic words as English, and downstream sentiment classifiers lose lexical cues across scripts.

This project builds and evaluates an end-to-end **Cross-Lingual Code-Switching Analyzer** covering three coupled tasks:
1. **Token-level Language Identification (LID):** tagging every word as `AR`, `EN`, or `OTHER` (numbers, punctuation, emojis, named entities).
2. **Script & Variant Normalization:** mapping Franco/Arabizi words into Arabic script (`1:1` word-aligned, without using gold tags at inference time) while keeping English and non-letter tokens intact.
3. **Downstream 3-Class Sentiment Analysis:** classifying sentences as `Negative`, `Neutral`, or `Positive` under mixed-script noise.

We implement and compare three distinct modeling approaches:
- **Model 1 (Person 2):** Transformer architecture implemented from scratch in PyTorch (no `nn.Transformer` or `nn.MultiheadAttention`).
- **Model 2 (Person 3):** Two separately fine-tuned `xlm-roberta-base` encoders (`~556M` total parameters) on Google Colab T4 GPU.
- **Model 3 (Person 4):** A **multitask shared-encoder** architecture with two heads and `-100` loss masking (`xlm-roberta-base` GPU target; verified locally with a 2-layer shared BiGRU + Char-CNN backbone, `2.11M` params, due to local CPU/RAM constraints).

---

## 2. Dataset Description

All splits were deduplicated prior to stratified `80% / 10% / 10%` splitting (`seed=42`). Vocabularies were fitted **strictly on training splits** to prevent data leakage.

| Task | Dataset & Source | License | Raw Size | Clean / Used Splits | Label Provenance |
|---|---|---|---:|---:|---|
| **Token-level LID (AR–EN)** | `MagedSaeed/arabic-english-code-switching-text` | MIT | 12,480 | **12,126** (`9,700 / 1,213 / 1,213`) | **Silver** script-based tags (`AR`, `EN`, `OTHER`) |
| **LID & Sentiment Gold Eval** | Team Self-Annotated Sheet (4 annotators) | Internal | 100 | **99** unique aligned rows (`646` tokens) | **Gold** human tags (incl. Franco; **eval only**) |
| **LID Linguistic Bench** | `TigreGotico/arabic-dialects-gold20-code-switch` (`ar-EG`) | CC-BY-4.0 | 20 | **20** sentences (`88 AR`, `24 EN`, **`0 OTHER`**) | Gold Egyptian CS reference set |
| **Sentiment Analysis** | ASTD (`train-00000-of-00001.parquet`) | Research | 9,694 | **3,209** `no_obj` (`2,567 / 321 / 321`) / **9,632** full 3-class | Human tweet sentiment labels |
| **Franco→Arabic Parallel** | `rabeeeehh/arabizi-kit-corpus` | MIT | 323 | `226 / 48 / 49` | Parallel Arabizi→Arabic |
| **Franco Lexicon** | `arbml/Arabizi_Transliteration` + 165 Egyptian rules | Research | 21,499 | **19,454** unique keys | Word-level dictionary |
| **Zero-Shot Bonus (§5.3)** | `HuggMachas/Lince_benchmark_lid_hineng_train_valid` | Research | 744 | **744** dev rows (`EN / NON_EN / OTHER`) | External Hindi–English dev split |

### Key Raw-Data Audit Findings & Limitations
1. **`lid_hineng_test.csv` excluded:** The unlabeled file initially placed in the workspace contained Hindi–English rows (`1,854` rows, `0` non-empty labels).
2. **Silver vs. Gold Gap (critical honesty note):** In the LID training split (`133,577` tokens), **99.8% of Latin-script tokens are tagged `EN`** and only `41` tokens (`0.2%`) are tagged `AR` (`38` contain Arabizi digits). Conversely, in the human **Gold Team** set (`646` tokens), **57.4% of Latin-script tokens (`245/427`) are Franco words tagged `AR`**. Therefore, **no model is trained on Franco LID**; all Franco results measure **zero-Franco-training transfer**.
3. **ASTD Imbalance:** `66.7%` (`6,470/9,694`) of raw ASTD tweets are `Objective`. Primary experiments use `3class_no_obj` (`Negative=0, Neutral=1, Positive=2`, `n=3,209`) for clean subjective polarity, alongside a class-weighted `full 3-class` (`Objective→Neutral`) comparison in Model 2.
4. **Class Weights (`data_contract.json`):** LID `[0.4330, 2.1713, 4.3495]`; ASTD `no_obj` `[0.6537, 1.3391, 1.3823]`.
5. **Inter-Annotator Agreement Bonus (§5.3):** One team member (Marina) blindly re-annotated a stratified 15-row sample (`5` Pos / `5` Neu / `5` Neg) with `1:1` alignment (`1/data/processed/iaa/iaa_report.json`):
   - **Strict Inter-Annotator (`n=10` non-self rows, `60` tokens):** Sentiment agreement = **`90.00%` (`κ = 0.8485`)**, LID agreement = **`100.00%` (`κ = 1.0000`)** - *Almost Perfect* on Landis & Koch.
   - **Intra-Annotator (`n=5` self rows, `34` tokens):** Sentiment `κ = 1.0000`, LID `κ = 0.8373`.
   - **Real disagreement documented:** Row `71` (`"ana mesh 3arfa a5od decision"`) was tagged `Neutral` by Fatimah vs. `Negative` by Marina.

*(Exploratory figures: [01_astd_class_distribution.png](file:///D:/universty%20courses/4/1/NLP/project/1/figures/01_astd_class_distribution.png), [02_lid_token_and_switch_eda.png](file:///D:/universty%20courses/4/1/NLP/project/1/figures/02_lid_token_and_switch_eda.png), [03_team_gold_audit.png](file:///D:/universty%20courses/4/1/NLP/project/1/figures/03_team_gold_audit.png), [04_franco_corpus_and_arabizikit.png](file:///D:/universty%20courses/4/1/NLP/project/1/figures/04_franco_corpus_and_arabizikit.png), [05_final_split_summary.png](file:///D:/universty%20courses/4/1/NLP/project/1/figures/05_final_split_summary.png).)*

---

## 3. Data Preprocessing & Tokenization

### 3.1 Gentle Cleaning & Hybrid Franco Normalization
Following the project rule against blind stripping, punctuation (`?`, `؟`, `!`), emojis (`🔥`), negation tokens (`مش`, `msh`, `not`), and switch markers are preserved. Person 1's `FrancoNormalizer` ([franco_normalizer.py](file:///D:/universty%20courses/4/1/NLP/project/1/src/franco_normalizer.py)) performs `1:1` word-level normalization **without passing gold tags**:
1. 165 high-precision Egyptian social-media overrides (`el → ال`, `3ayez → عايز`, `gamda → جامدة`, `gedan → جدا`).
2. `19,454`-entry `arbml/Arabizi_Transliteration` lexicon lookup.
3. Digit-based transliteration fallback (`2→ء, 3→ع, 5→خ, 6→ط, 7→ح, 8→غ, 9→ق`).

Share of words normalized: `train 0.06%`, `val 0.08%`, `test_silver 0.05%`, **`gold_team 37.93%`**, `gold20_eg 9.82%`. On `ArabiziKit` test (`n=49`), overlap F1 rises from `0.0099` (raw) to **`0.1488`** (`0.1649` Egyptian subset).

> **Honest normalizer limitation caught by Model 2 error analysis:** The alphanumeric course code `cs50p` (`OTHER`) was erroneously transliterated to `كسخ0ب` (`AR`) by the digit-mapping rule. Future work should skip mixed alphanumeric tokens matching identifier/course-code patterns.

### 3.2 Traditional Vocabularies vs. XLM-R SentencePiece
- **Traditional tokenizer (Models 1 & local Model 3):** Word vocabulary (`18,154` train-only tokens; `<PAD>=0, <UNK>=1, <BOS>=2, <EOS>=3`, `min_freq=2`) + character vocabulary (`256` chars for Char-CNN ablations). Unseen English/Franco words map directly to `<UNK>`, forcing word-level models without character features to guess the majority class (`AR`).
- **Pretrained tokenizer (Models 2 & GPU Model 3):** `xlm-roberta-base` SentencePiece (`250,002` subwords, `0.0%` `<unk>` rate). Subword alignment tags **only the first subword** of each word and sets continuation pieces and `<s>`/`</s>` to **`-100`**.
- **Fertility impact of normalization** ([tokenization_fertility.png](file:///D:/universty%20courses/4/1/NLP/project/3/figures/tokenization_fertility.png)):
  - English (`gold_team`): `1.20` subwords/word (`13.8%` split)
  - Arabic script (`gold_team`): `1.65` subwords/word (`52.4%` split)
  - **Franco raw:** `1.90` subwords/word (`55.5%` split - e.g., `bgd → ▁|bg|d`, `3ayez → ▁3|aye|z`)
  - **Franco normalized:** **`1.47` subwords/word (`38.4%` split)** - e.g., `3ayez → عايز → ▁عا|يز`, `gedan → جدا → ▁جدا`.
- **`max_length = 128`:** Truncates only `0.01%` of LID training sentences (`p99=87`) and `0.23%` of Sentiment training sentences (`p99=60`).

---

## 4. Model Architectures

1. **Model 1 - From-Scratch PyTorch Transformer (Person 2):**  
   Diagram: [model1_architecture.png](file:///D:/universty%20courses/4/1/NLP/project/2/figures/model1_architecture.png)  
   Implemented entirely without `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention`: custom embedding, sinusoidal positional encoding, scaled dot-product attention, multi-head attention, feed-forward blocks, encoder, causal-masked decoder with cross-attention, and padding masks (`~2.6M` params, word-level, LID task).

2. **Model 2 - Pretrained Multilingual Encoder `xlm-roberta-base` (Person 3):**  
   Diagram: [model2_xlmr_architecture.png](file:///D:/universty%20courses/4/1/NLP/project/3/figures/model2_xlmr_architecture.png)  
   Two **separate** fine-tuned encoders (`~278M` params each, `~556M` total): `AutoModelForTokenClassification` for LID and `AutoModelForSequenceClassification` (`<s>` pooled) for Sentiment. Optional `Char-CNN` (`k=2,3,4`, 192-dim) concatenated at subword level (LID) or mean-pooled with `<s>` (Sentiment).

3. **Model 3 - Multitask Shared Encoder + 2 Heads (Person 4):**  
   Diagram: [architecture_multitask.png](file:///D:/universty%20courses/4/1/NLP/project/4/figures/architecture_multitask.png)  
   **One shared encoder** feeds a token-level LID head (`Linear(H → 3)`) and a sentence-level Sentiment MLP head (`Linear → Tanh → Dropout → Linear(3)`). Joint loss uses `-100` masking (`L = w_lid · L_lid + w_sent · L_sent`), returning a graph-connected `0.0` (`logits.sum()*0.0`) whenever a batch lacks labels for one task to avoid `NaN`. Primary HF target matches Person 3 (`xlm-roberta-base`, `1×278M`, ~50% parameter saving); locally executed on CPU with a shared **2-layer BiGRU + Char-CNN + attention pooling** encoder (`2,109,071` params).

---

## 5. Model Training

| Model | Device | Optimizer & Schedule | Tuning Grid (Val-only) | Selected Config | Curves |
|---|---|---|---|---|---|
| **Model 1** (Person 2) | CPU | AdamW | 3 configs (`lr` × `dropout`, 6 ep) | `lr=1e-3, dropout=0.1` (`val mF1=0.9457`) | [lr_1e3_drop_01_curves.png](file:///D:/universty%20courses/4/1/NLP/project/2/figures/lr_1e3_drop_01_curves.png) |
| **Model 2 LID** (Person 3) | Colab T4 GPU (fp16) | AdamW + linear warmup | 8 configs (`lr` × `bs` × `weighted`, 3 ep) | `lr=5e-5, bs=16, weighted=True, ep=5, patience=2` | [curves_lid.png](file:///D:/universty%20courses/4/1/NLP/project/3/figures/curves_lid.png) |
| **Model 2 Sent** (Person 3) | Colab T4 GPU (fp16) | AdamW + linear warmup | 12 configs (`lr` × `bs` × `weighted`, 4 ep) | `lr=2e-5, bs=16, weighted=False, ep=6, patience=2` | [curves_sentiment.png](file:///D:/universty%20courses/4/1/NLP/project/3/figures/curves_sentiment.png) |
| **Model 3** (Person 4, local) | CPU (6 threads) | AdamW + Cosine LR | 4 configs (`lr` × `w_sent`, 3 ep) | `lr=4e-3, w_sent=1.0, bs=128, ep=5, weighted_sent=True` | [training_curves.png](file:///D:/universty%20courses/4/1/NLP/project/4/figures/training_curves.png) |

**Training Difficulties Encountered:**
1. **Unstable high LR in XLM-R Sentiment:** In Person 3's 12-run grid, `lr=5e-5, bs=16` collapsed to `val_macro_f1 = 0.2245` (majority-class prediction), whereas `lr=2e-5, bs=16` reached `0.6441`.
2. **XLM-R LID instability after epoch 1:** `lid_raw` peaked at epoch 1 (`0.9985`) before overfitting/spiking at epoch 3 (`0.9139`); early stopping (`patience=2`) restored epoch 1 cleanly.
3. **Local RAM & CPU constraint:** With `1.01 GB` free physical RAM and no local CUDA GPU, Model 3 could not run `xlm-roberta-base` locally; instead, it auto-switches to `local_bigru_char` locally while keeping `xlm-roberta-base` active by default on Colab T4 GPUs.
4. **Cross-task scale imbalance in Multitask:** LID has `133,577` labeled tokens vs. `2,567` Sentiment sentences, causing LID gradients to dominate the small shared BiGRU encoder.

---

## 6. Model Evaluation

### 6.1 Metrics & Harmonization Note
- **LID:** Token-level Micro-F1 (= accuracy) and **Macro-F1**, plus **Franco-token recall** and **switch-boundary accuracy/F1**.
- **Sentiment:** **Macro-F1** (balances `Negative`, `Neutral`, `Positive` equally).
- **Important `gold20_eg` Harmonization:** `test_gold20_eg.jsonl` has **zero `OTHER` tokens** (`88 AR`, `24 EN`). Person 3's fixed 3-class Macro-F1 assigned `F1_OTHER = 0.0` (`0.6158–0.6333`), whereas Person 2 averaged over the 2 present classes (`0.7335`). Table 6.2 reports the harmonized **2-class present Macro-F1** for every model.

### 6.2 Master Quantitative Results ([master_model_comparison.csv](file:///D:/universty%20courses/4/1/NLP/project/results/master_model_comparison.csv))

![Master Model Comparison](file:///D:/universty%20courses/4/1/NLP/project/figures/master_model_comparison.png)

| Person | Model Variant | HW | # Enc | LID Silver mF1 | LID Gold99 mF1 | Franco Recall | Gold-20 (2-cls) | Sent ASTD mF1 | Sent Gold99 mF1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| P2 | Model 1: Scratch Transformer (Raw) | CPU | 1 | `0.9466` | `0.6981` | - | `0.7335` | - | - |
| P3 | Model 2: XLM-R Separate (Raw) | T4 | 2 | `0.9989` | `0.5823` | `0.0000` | `0.9238` | `0.6715` | `0.4693` |
| P3 | **Model 2: XLM-R Separate (Norm)** | T4 | 2 | **`0.9998`** | **`0.8890`** | **`0.9918`** | `0.9435` | **`0.6773`** | **`0.5627`** |
| P3 | Model 2: XLM-R + Char-CNN (Raw) | T4 | 2 | `0.9997` | `0.6381` | `0.0690` | **`0.9499`** | `0.6274` | `0.4179` |
| P3 | Model 2: XLM-R Full 3-cls (Norm eval) | T4 | 1 | - | - | - | - | `0.5912` | **`0.7213`** |
| P4 | Model 3: MTL BiGRU+Char (Raw) | CPU | 1 | `0.9884` | `0.5912` | `0.0000` | `0.9157` | `0.4063` | `0.1798` |
| P4 | Model 3: MTL BiGRU+Char (Norm) | CPU | 1 | `0.9887` | `0.8517` | **`0.9918`** | `0.9406` | `0.3783` | `0.3695` |
| P4 | Model 3: MTL BiGRU NoChar (Norm) | CPU | 1 | `0.9401` | `0.6593` | `0.9184` | `0.6624` | `0.4199` | `0.4325` |
| P4 | Model 3 Base: Sep BiGRU+Char (Norm) | CPU | 2 | `0.9907` | `0.8644` | `0.9918` | `0.9434` | `0.4277` | `0.4919` |

### 6.3 Required Ablations Summary
1. **Franco Normalization (2×2 controlled):**
   - **Model 2 LID (`gold_team`, n=99):** `0.5823` (raw) → **`0.8890`** (norm, `+30.67%`), Franco recall **`0.0000 → 0.9918`** (`243/245` tokens).
   - **Model 2 Sentiment (`gold_team`, n=99):** `0.4693` (raw) → **`0.5627`** (norm, `+9.34%`).
   - **Model 3 LID (`gold_team`, n=99):** `0.5912` (raw) → **`0.8517`** (norm, `+26.05%`), switch-boundary acc **`0.6715 → 1.0000`**.
   - **Model 3 Sentiment (`gold_team`, n=99):** `0.1798` (raw) → **`0.3695`** (norm, `+18.97%`).
2. **Character-Level Features (Char-CNN):**
   - **Model 2 (Pretrained XLM-R):** Char-CNN gave a modest raw LID lift (`0.5823 → 0.6381`, Franco recall `0.000 → 0.069`), boosted **zero-shot Hindi–English (`0.5980 → 0.6596`)**, and boosted `Gold-20` (`0.9238 → 0.9499`), but **hurt Sentiment** (`0.6715 → 0.6274` ASTD).
   - **Model 3 (Local BiGRU):** Removing Char-CNN caused a **severe LID collapse** - `Gold-99` dropped **`0.8517 → 0.6593` (`-19.24%`)**, `Gold-20` dropped **`0.9406 → 0.6624` (`-27.82%`)**, and switch-boundary accuracy dropped **`1.0000 → 0.8375`**.

### 6.4 Error Analysis (By Script Type, Switch Point & Qualitative Examples)
- **By Script Type on Gold-99 (Model 2 `lid_raw` vs `lid_norm` & Model 3 `raw` vs `norm`):**
  - `Arabic Only`: `1.000 → 1.000` (both models).
  - `Franco Only`: Model 2 **`0.017 → 0.966`** | Model 3 **`0.017 → 0.966`**.
  - `Mixed (Franco+EN)`: Model 2 **`0.357 → 1.000`** | Model 3 **`0.347 → 0.990`**.
  - `Mixed (AR+EN+Franco)`: Model 2 **`0.612 → 0.993`** | Model 3 **`0.612 → 0.993`**.
- **By Switch Point:**
  - Model 1 (silver test): `no_switch = 0.9975` vs. `has_switch = 0.9553` (switch-boundary F1 = `0.8806`).
  - Model 3 (Gold-99): raw switch-boundary accuracy `0.6715` → **`1.0000`** after normalization!
- **Remaining Gold-99 LID Errors (Model 2 `lid_norm`, only `14/646` wrong!):** Named entities tagged `OTHER` by humans (`Noire`, `Route`, `Watchdogs`, `edx` predicted `EN`; `الدحيح`, `الحريفة` predicted `AR`), punctuation `؟` (`2`), and the single normalizer error `cs50p → كسخ0ب`.
- **Qualitative Examples (Model 3 live inference demo):**
  - Correct: `"el movie كانت gamda gedan"` → `el/AR movie/EN كانت/AR gamda/AR gedan/AR` | `Positive (68.90%)`.
  - Correct LID / Sentiment error: `"3ayez a3raf el price kam لو سمحت"` → LID `100%` exact; Sentiment predicted `Negative (52.60%)` vs. gold `Neutral` (question phrasing bias).
  - Rare-emoji error: `"ya gma3a el game de amazing bgd 🔥"` → all words exact, `🔥` predicted `AR` instead of `OTHER`; Sentiment `Positive (61.76%)`.
- **Model 2 Sentiment `Neutral` bottleneck:** Under `no_obj`, `Neutral` recall was very low on Gold-99 (`F1_Neutral = 0.0541` raw, `0.2326` norm) because `ASTD no_obj` only has `639` subjective-neutral training tweets and `gold_team` contains neutral questions (`"hwa el course online wala offline?"`). Training on **full 3-class ASTD** (3× more neutral data) raised Gold-99 Macro-F1 to **`0.7213`**.

*(Confusion matrices: [lid_confusion_matrices.png](file:///D:/universty%20courses/4/1/NLP/project/3/figures/lid_confusion_matrices.png), [sentiment_confusion_matrices.png](file:///D:/universty%20courses/4/1/NLP/project/3/figures/sentiment_confusion_matrices.png), [confusion_matrices.png](file:///D:/universty%20courses/4/1/NLP/project/4/figures/confusion_matrices.png).)*

---

## 7. Model Comparison (Addressing All §4.6 Criteria)

1. **Best overall model:** **Model 2 (`xlm-roberta-base`, Franco-normalized)** achieved the highest scores across both tasks (`0.9998` silver LID, `0.8890` Gold-99 LID, `0.6773` ASTD Sentiment, `0.5627` Gold-99 Sentiment `no_obj` / `0.7213` full 3-class).
2. **Traditional/from-scratch vs. Pretrained Transformers:** Model 1 (`~2.6M` word-level scratch Transformer) reached `0.9466` silver LID but struggled with out-of-vocabulary English tokens (`548` `<UNK>`), explaining why its `EN F1` (`0.8733`) lagged behind `xlm-roberta-base` (`0.9989`) and `BiGRU+Char` (`0.9887`). Interestingly, Model 1's raw Gold-99 Macro-F1 (`0.6981`) appeared higher than raw XLM-R (`0.5823`) **only because `<UNK>` defaulted toward the majority class `AR`**, which happened to match Franco tokens tagged `AR`!
3. **Multitask vs. Separate Encoders (efficiency vs. transfer):** Comparing Model 3 (`mtl_norm_main`, `1×2.11M` params) against the **exact same backbone trained separately** (`sep_lid_norm` + `sep_sent_norm`, `2×2.11M` = `4.22M` params) halves memory and inference passes while retaining nearly identical LID (`0.8517` vs `0.8644`). However, Sentiment suffered **negative transfer** (`0.4919 → 0.3695` Gold-99; `0.4277 → 0.3783` ASTD) because LID has ~10× more labeled tokens dominating shared encoder gradients.
4. **Architecture effect:** SentencePiece + 12 pretrained multilingual layers (`XLM-R`) dominate Sentiment (`0.6773` vs `0.4277` local BiGRU) because Sentiment requires deep semantic cues across dialects, whereas **LID is already ~99% solvable** by compact character-aware models (`BiGRU+CharCNN`).
5. **Compute & Training Time:** Model 1 took `~3 min/config` on CPU; Model 3 local took `~1.8 min/run` on CPU (`2.1M` params); Model 2 required a **Colab T4 GPU** (`~108s/ep` LID, `~28s/ep` Sent for `no_obj`, `~85s/ep` for full 3-class; 20 HP grid runs + 7 final runs ≈ `~95 min` GPU total).
6. **Main Training Challenges:** Silver-to-gold Franco gap, `XLM-R` LR sensitivity (`5e-5` collapse on Sentiment), `Objective` class skew in ASTD, and negative transfer in unbalanced multitask training.
7. **Observed Limitations:** No Franco in LID training data; `OTHER` named entities confused with script (`الدحيح → AR`, `Route → EN`); `cs50p` rule collision; small `gold_team` (`n=99`, wide 95% CIs); Model 3 `xlm-roberta-base` GPU run pending Colab execution.

---

## 8. Conclusion, Research Bonuses & Academic Integrity

### Conclusion & Future Work
This study proves that **hybrid script normalization before a multilingual encoder** is the single highest-leverage intervention for Arabic–English–Franco code-switching, lifting zero-shot Franco recall from **`0.0%` to `99.2%`** across *both* pretrained (`XLM-R`) and recurrent (`BiGRU+CharCNN`) architectures and improving Sentiment Macro-F1 by **`+9.3%` to `+19.0%`** on code-switched Egyptian text. Future work includes: (1) executing Model 3's ready `xlm-roberta-base` mode on Colab T4 with gradient-balanced task weighting (e.g., PCGrad / temperature sampling) to eliminate Sentiment negative transfer; (2) adding regex protection for alphanumeric course codes (`cs50p`) inside `FrancoNormalizer`; and (3) expanding the human-annotated gold set with explicit NE (`OTHER`) tags.

### Research Bonuses Completed (§5.3)
1. **Zero-Shot Cross-Lingual Transfer (Hindi–English, `n=744`):** Trained strictly on Arabic–English, Model 2 achieved **`0.5980`** Macro-F1 (`lid_raw`), **`0.6201`** (`lid_norm`), and **`0.6596`** (**`lid_char`** - `+6.16%` from character features!).
2. **Dataset Release & Blind IAA:** Published the 99-row gold set with guidelines (`1/docs/ANNOTATION_GUIDELINES.md`) and verified human blind Cohen's Kappa (`Sentiment κ = 0.8485`, `LID κ = 1.0000` on `n=10` non-self rows).

### Academic Integrity & AI-Tool Disclosure
- All code, experiments, metrics, plots, and numbers reported here come from **real, executed runs** saved in `1/`, `2/`, `3/`, and `4/`. No metrics were fabricated or simulated.
- Generative AI assistance (Antigravity) was used for pipeline auditing, bug fixing, notebook execution/refactoring, diagram generation, and report drafting/formatting. Every team member reviewed and verified the datasets, code, experiments, and findings and can defend their owned component in the oral discussion.
- Note on datasets: external datasets (`MagedSaeed/arabic-english-code-switching-text` [MIT], `TigreGotico/arabic-dialects-gold20-code-switch` [CC-BY-4.0], `ASTD`, `ArabiziKit` [MIT], `arbml/Arabizi_Transliteration`, and `LinCE Hindi-English dev`) are properly cited and credited.
