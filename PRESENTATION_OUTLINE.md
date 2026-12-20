# Presentation Deck Outline (5–7 Minutes) & Defense Q&A

**Project:** Option 1 - Cross-Lingual Code-Switching Analyzer (Arabic–English–Franco)  
**Target Time:** ~6 minutes + live demo + Q&A

---

## Slide-by-Slide Plan (9 Slides)

1. **Slide 1 - Title & Team (20s)**
   - Project title, Option 1 tasks (LID + Franco Normalization + Sentiment), team members (Persons 1–4), `seed=42`.
2. **Slide 2 - The Real-World Problem: Arabic–English–Franco (35s)**
   - Concrete example: `"el movie كانت gamda gedan"` → `el/AR movie/EN كانت/AR gamda/AR gedan/AR` → `"ال movie كانت جامدة جدا"` → `Positive`.
   - Show why standard pipelines break (Latin letters ≠ English; Arabizi digits `3, 5, 7`; subword fragmentation).
3. **Slide 3 - Datasets, Silver vs. Gold Audit & Blind IAA (45s)**
   - Visual: `1/figures/02_lid_token_and_switch_eda.png` & `03_team_gold_audit.png`.
   - Key fact: `99.8%` of Latin tokens in train are `EN` (silver), vs `57.4%` Franco `AR` in team gold (`n=99`).
   - **Bonus §5.3:** Blind human IAA (`n=10`): Sentiment **`κ = 0.8485`**, LID **`κ = 1.0000`**!
4. **Slide 4 - Preprocessing & Tokenization Analysis (45s)**
   - Visual: `3/figures/tokenization_fertility.png`.
   - `FrancoNormalizer` (19,454 lexicon + 165 Egyptian rules, `1:1` aligned, zero gold tags).
   - XLM-R fertility drops for Franco from **`1.90 → 1.47`** subwords/word; `word_vocab=18,154` vs SentencePiece `250,002`.
5. **Slide 5 - Three Model Architectures (50s)**
   - Visuals side-by-side: `2/figures/model1_architecture.png`, `3/figures/model2_xlmr_architecture.png`, `4/figures/architecture_multitask.png`.
   - Highlight: Model 1 has **zero `nn.Transformer`/`nn.MultiheadAttention`**; Model 2 uses **2×278M** separate XLM-R encoders; Model 3 shares **1 encoder** with `-100` masked joint loss.
6. **Slide 6 - Key Quantitative Comparison (55s)**
   - Visual: `figures/master_model_comparison.png`.
   - Best overall: **Model 2 XLM-R (Normalized)** - `0.9998` silver LID, **`0.8890`** Gold-99 LID, **`0.6773`** ASTD Sentiment, **`0.7213`** Gold-99 Sentiment (full 3-class).
   - Mention harmonized `Gold-20` (2-class present because `0 OTHER` tokens!).
7. **Slide 7 - The Two Required Ablations (50s)**
   - **Franco Normalization:** Franco recall **`0.0% → 99.2%`** on *both* XLM-R and BiGRU; Sentiment Gold-99 **`+9.3%`** (XLM-R) and **`+19.0%`** (BiGRU).
   - **Char-CNN:** Essential for non-pretrained models (**`-19.2%` Gold-99 / `-27.8%` Gold-20** without it!) and boosted **zero-shot Hindi–English** on XLM-R (`0.5980 → 0.6596`).
8. **Slide 8 - Honest Error Analysis & Multitask Finding (45s)**
   - Visual: `4/figures/multitask_vs_separate_ablations.png` & `3/figures/lid_confusion_matrices.png`.
   - **Negative transfer** on Sentiment in small shared BiGRU (`0.4919 → 0.3695`) due to `10×` more LID tokens.
   - Named entities (`الدحيح`, `Route`) & normalizer collision (`cs50p → كسخ0ب`) & `Neutral` question bias in Sentiment.
9. **Slide 9 - Live Demo & Conclusion (45s)**
   - Run Cell 27 of `4/Model3_Multitask_Learning.ipynb` (or pick live sentences).
   - Takeaway: Normalization + multilingual pretraining beat scaling raw encoders; Colab T4 `xlm-roberta-base` Multitask ready to run.

---

## Likely Oral Defense Questions & Crisp Answers
1. **"Why did you get `0.8890` on Gold-99 when your training data has no Franco?"**  
   Because `FrancoNormalizer` converts Latin-script Franco into Arabic script *without using gold tags*, turning a zero-shot script shift back into in-distribution Arabic (`99.2%` recall on `245` Franco tokens).
2. **"Why did Model 1 (`0.6981` raw Gold-99) beat raw XLM-R (`0.5823`)?"**  
   Not because it understood Franco! Model 1 is word-level without Char-CNN, so unseen words became `<UNK>` and defaulted to the majority class `AR` - which accidentally matched Franco words tagged `AR` (and hurt `EN F1 = 0.8733`).
3. **"Why did `gold20_eg` look like `0.62` in Person 3's printout?"**  
   Because `gold20_eg` has **0 `OTHER` tokens**. Averaging across 3 fixed labels injects `F1_OTHER = 0.0`. Over the 2 present classes (`AR`, `EN`), XLM-R scores **`0.9238–0.9499`**.
4. **"Did Multitask always help?"**  
   On our local `2.1M` shared BiGRU, **no - Sentiment dropped (`0.4919 → 0.3695`)**. LID has `133k` labeled tokens vs. `2.5k` Sentiment sentences, so LID gradients dominated the shared encoder. Reporting this honestly demonstrates understanding of **negative transfer**.
5. **"How do you prevent `NaN` in Multitask loss when a batch has only one task?"**  
   With `ignore_index=-100`, if a task mask is completely empty we return `logits.sum() * 0.0` - numerically `0.0` yet still connected to the autograd graph so backward passes never crash.
