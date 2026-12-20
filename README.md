# Cross-Lingual Code-Switching Analyzer (Arabic-English-Franco)

**NLP Final Project - Option 1** | Alexandria National University (Year 4, Sem 1, `2026-2027`)  
**Seed:** `42` | **Full Report:** [FINAL_PROJECT_REPORT.pdf](./FINAL_PROJECT_REPORT.pdf) ([Markdown](./FINAL_PROJECT_REPORT.md)) | **Slides Outline:** [PRESENTATION_OUTLINE.md](./PRESENTATION_OUTLINE.md)

---

## Repository Structure

| Folder | Owner | Contents | Status |
|---|---|---|---|
| [1/](./1/) | **Person 1 (Ahmed)** | Data engineering, EDA (`01`), cleaning/splitting (`02`), `FrancoNormalizer`, vocabs, `data_contract.json`, blind IAA (`κ=0.8485 / 1.0000`) | Done (outputs saved) |
| [2/](./2/) | **Person 2** | **Model 1:** From-scratch PyTorch Transformer ([Person2_Scratch_Transformer.ipynb](./2/Person2_Scratch_Transformer.ipynb), zero `nn.Transformer`/`nn.MultiheadAttention`), best checkpoint, curves | Done (outputs saved) |
| [3/](./3/) | **Person 3** | **Model 2:** Fine-tuned `xlm-roberta-base` ([Person3_Model2_XLMR (1).ipynb](./3/Person3_Model2_XLMR%20(1).ipynb), Colab T4 GPU run), extracted tables, 6 figures incl. architecture diagram | Done (GPU outputs saved) |
| [4/](./4/) | **Person 4** | **Model 3:** Multitask Shared Encoder ([Model3_Multitask_Learning.ipynb](./4/Model3_Multitask_Learning.ipynb)), local CPU run (`BiGRU+CharCNN`) + Colab T4 `xlm-roberta-base` mode, best checkpoint, curves | Done (outputs saved) |
| [results/](./results/) & [figures/](./figures/) | Team | Harmonized cross-model comparison ([master_model_comparison.csv](./results/master_model_comparison.csv), [master_model_comparison.png](./figures/master_model_comparison.png)) | Done |

---

## Headline Results (All Numbers Verified)

| Model | LID Silver mF1 | LID Gold-99 mF1 | Franco Recall | `Gold-20` (2-cls) | Sent ASTD mF1 | Sent Gold-99 mF1 |
|---|---:|---:|---:|---:|---:|---:|
| Model 1: Scratch Transformer (Raw) | `0.9466` | `0.6981` | - | `0.7335` | - | - |
| **Model 2: XLM-R Separate (Franco-Norm, T4)** | **`0.9998`** | **`0.8890`** | **`0.9918`** | `0.9435` | **`0.6773`** | **`0.5627`** (`0.7213` full 3-cls) |
| Model 2: XLM-R + Char-CNN (Raw, T4) | `0.9997` | `0.6381` | `0.0690` | **`0.9499`** | `0.6274` | `0.4179` (`Hi-En ZS: 0.6596`) |
| Model 3: Multitask BiGRU+Char (Franco-Norm, CPU) | `0.9887` | `0.8517` | **`0.9918`** | `0.9406` | `0.3783` | `0.3695` |

![Master Model Comparison](./figures/master_model_comparison.png)

---

## Quick Reproduction

```bash
pip install -r requirements.txt
# 1) Rebuild processed splits (optional - already saved in 1/data/processed/)
python 1/src/build_datasets.py
# 2) Open any notebook in Jupyter / VS Code / Google Colab - all outputs are already embedded.
#    For Model 3's xlm-roberta-base GPU run: upload folder 1/ to Google Drive and Run All on Colab T4.
```

> **Note on Checkpoints:** To keep the repository lightweight, only the two final best local checkpoints (`2/checkpoints/model1_transformer_best.pt` and `4/checkpoints/mtl_norm_main_best.pt`) are committed. Person 3's 7 `xlm-roberta-base` checkpoints (~1.1 GB each) are stored on Google Drive; all Colab GPU metrics and figures are embedded directly in the notebook and extracted to `3/tables/` and `3/figures/`.

---

## Research Bonuses Completed (§5.3)
- **Zero-Shot Transfer (Hindi-English, `n=744`):** Model 2 achieved **`0.5980`** (`lid_raw`), **`0.6201`** (`lid_norm`), and **`0.6596`** (`lid_char`) Macro-F1 with zero Hindi training data.
- **Dataset Release & Blind IAA:** 99-row gold set with [ANNOTATION_GUIDELINES.md](./1/docs/ANNOTATION_GUIDELINES.md) and blind Cohen's Kappa in [iaa_report.json](./1/data/processed/iaa/iaa_report.json) (strict `n=10` non-self rows: Sentiment **`κ = 0.8485`**, LID **`κ = 1.0000`**).

---

## Individual Contribution Table

| Member | Primary Ownership (Experiments, Code & Optimization) |
|---|---|
| **Person 1 (Ahmed)** | Dataset sourcing/auditing, leakage-free stratified splits (`seed=42`), hybrid `FrancoNormalizer` (19,454 lexicon + 165 Egyptian rules), train-only word/char vocabularies, `data_contract.json`, blind IAA kit & Cohen's Kappa computation. |
| **Person 2** | Model 1 from-scratch PyTorch Transformer (attention, MHA, encoder, decoder, masking - zero built-in Transformer modules), hyperparameter tuning (`lr` x `dropout`), switch-boundary & script error analysis. |
| **Person 3** | Model 2 `xlm-roberta-base` fine-tuning on Colab T4 GPU (20 HP grid runs + 7 final runs), subword label alignment & fertility analysis, Franco-normalization & Char-CNN ablations, bootstrap 95% CIs, zero-shot Hindi-English transfer bonus. |
| **Person 4** | Model 3 multitask shared encoder + 2 heads + `-100` NaN-safe joint loss, loss-weight (`w_sent`) tuning, controlled Franco/Char-CNN ablations, same-backbone Separate vs. Multitask negative-transfer study, live inference demo. |

---

## AI-Tool Disclosure (Academic Integrity)
All experiments, checkpoints, plots, and metrics come from real executed runs with zero fabricated data. Generative AI tooling was used to assist with code debugging, notebook refactoring, visualization layout, and report drafting/editing; all team members reviewed and understand their contributions for the individual oral defense.
