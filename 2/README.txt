PERSON 2 — SCRATCH TRANSFORMER NOTEBOOK

Open notebooks/Person2_Scratch_Transformer.ipynb in Jupyter or Google Colab.

The notebook expects the project structure created by Person 1:
data/processed/lid/{train,val,test}.jsonl
data/processed/vocab/word_vocab.json
data/processed/vocab/lid_label2id.json
src/tokenizer.py

Run from the notebooks directory so PROJECT_ROOT = Path("..").resolve()
points to the project root. If not, edit PROJECT_ROOT in the first code cell.

No prebuilt Transformer architecture or MultiheadAttention is used.
The decoder is implemented and smoke-tested separately; the token LID task
uses an encoder with a per-token classification head.

The notebook must be executed to produce actual metrics and checkpoints.
