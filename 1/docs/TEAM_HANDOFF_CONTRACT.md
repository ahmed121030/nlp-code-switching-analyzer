# Team Handoff Contract — Persons 2, 3 & 4

**Single Source of Truth:** `data/processed/data_contract.json`  
**Random Seed:** `42` | **No-Leakage Guarantee:** All splits deduplicated before splitting; vocabularies fitted on **train only**.

---

## Shared Label Maps

- **LID (`data/processed/vocab/lid_label2id.json`):** `{"AR": 0, "EN": 1, "OTHER": 2}`
- **Sentiment 3-class (Recommended — matches Team Gold Sheet):** `{"Negative": 0, "Neutral": 1, "Positive": 2}`
- **Sentiment 4-class (Original ASTD):** `{"Neutral": 0, "Objective": 1, "Positive": 2, "Negative": 3}`

---

## What Each Member Should Load

### Person 2 — Model 1 (Scratch PyTorch Transformer)
- **LID Data:** `data/processed/lid/{train,val,test}.jsonl`
  - Each line has `tokens`, `tags`, `tag_ids`, `text_normalized`, `script_type`, `n_switches`, `cmi`.
- **Gold Evaluation (with Franco!):** `data/processed/lid/test_gold_team.jsonl` (`99` rows) & `test_gold20_eg.jsonl` (`20` rows).
- **Vocabularies (DO NOT refit on val/test!):**
  - `data/processed/vocab/word_vocab.json` (`18,154` tokens; `<PAD>=0, <UNK>=1, <BOS>=2, <EOS>=3`)
  - `data/processed/vocab/char_vocab.json` (`256` chars — use for required character-level ablation!)
- **Helper:** `from src.tokenizer import Vocabulary, CharVocabulary`
- **Metric:** Token-level F1 (ignore `PAD_ID=0` via `ignore_index`).
- **Reminder:** Do **NOT** use `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention`.

### Person 3 — Model 2 (Pretrained Multilingual Encoder: XLM-R / mBERT / AraBERT)
- **LID Data:** `data/processed/lid/{train,val,test}.jsonl`
  - Align subword labels properly (tag first subword of each word, `-100` for subsequent subwords and special tokens!).
  - Evaluate **both** on `test.jsonl` (silver AR-EN, `1,213`) AND `test_gold_team.jsonl` (gold AR-EN-Franco, `99`).
- **Sentiment Data:**
  - Primary (recommended for Team Gold compatibility & balanced F1): `data/processed/sentiment/{train,val,test}_3class_no_obj.csv` (`3,209` rows)
  - Full dataset comparison: `data/processed/sentiment/{train,val,test}_3class.csv` (`9,632` rows — **use class weights** from `data_contract.json`!)
  - Gold Team eval: `data/processed/sentiment/test_gold_team_sentiment.csv` (`99` rows).
- **Ablation Column (Ready Out-of-the-Box!):** Compare training/evaluating on `text` (raw) vs `text_normalized` (Franco-normalized!).
- **Optional Zero-Shot Bonus (§5.3):** `data/processed/lid/test_zeroshot_hineng_dev.jsonl` (`744` labeled Hindi-English rows).
- **Coordinate with Person 4** on the exact HuggingFace checkpoint name & tokenizer before starting fine-tuning!

### Person 4 — Model 3 (Multitask Shared Encoder)
- **Shared Inputs:** Same HuggingFace encoder & tokenizer chosen with Person 3.
- **LID Head:** `data/processed/lid/{train,val,test}.jsonl` (token-level `AR/EN/OTHER`, `CrossEntropyLoss(ignore_index=-100)`).
- **Sentiment Head:** `data/processed/sentiment/{train,val,test}_3class_no_obj.csv` (or `3class.csv` with class weights).
- **Loss Masking:** Samples from LID don't have Sentiment labels (`sentiment_label = -100`), and samples from ASTD don't have LID labels (`lid_labels = [-100, ...]`). Use `joint_loss = alpha * loss_lid + (1 - alpha) * loss_sent`.
- **Fair Comparison:** Evaluate against Person 3's **exact** `test.jsonl`, `test_gold_team.jsonl`, `test_3class*.csv`, and `test_gold_team_sentiment.csv`!
- **Error Analysis Columns Already Included:** `script_type`, `n_switches`, `has_switch`, `cmi`.
