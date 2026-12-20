"""
Compute real Inter-Annotator Agreement (Cohen's Kappa & Exact Agreement)
after a teammate fills in data/processed/iaa/iaa_blind_sample_15rows.xlsx.

Run:
    python src/compute_iaa.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import openpyxl
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IAA_DIR = PROJECT_ROOT / "data" / "processed" / "iaa"


def main(xlsx_path: Path | None = None) -> None:
    filled_path = xlsx_path or (IAA_DIR / "iaa_blind_sample_15rows.xlsx")
    ref_path = IAA_DIR / "iaa_original_reference_DO_NOT_SHARE.csv"
    if not filled_path.exists() or not ref_path.exists():
        raise FileNotFoundError("Run `python src/create_iaa_kit.py` first.")

    ref_df = pd.read_csv(ref_path)
    wb = openpyxl.load_workbook(filled_path, data_only=True)
    ws = wb["Blind_Annotation"]

    ann_rows = {}
    for r in range(2, ws.max_row + 1):
        id_ = ws.cell(r, 1).value
        tags_str = ws.cell(r, 4).value
        sent = ws.cell(r, 5).value
        if id_ is None:
            continue
        ann_rows[int(id_)] = (
            "" if tags_str is None else str(tags_str).strip().upper(),
            "" if sent is None else str(sent).strip().title(),
        )

    tok_a, tok_b = [], []
    sent_a, sent_b = [], []
    skipped = []

    for _, row in ref_df.iterrows():
        id_ = int(row["id"])
        tags_orig = ast.literal_eval(row["tags"]) if isinstance(row["tags"], str) else list(row["tags"])
        sent_orig = str(row["sentiment"]).strip().title()
        tags_new_str, sent_new = ann_rows.get(id_, ("", ""))
        tags_new = tags_new_str.split()

        if sent_new in ("Positive", "Neutral", "Negative"):
            sent_a.append(sent_orig)
            sent_b.append(sent_new)
        else:
            skipped.append((id_, "missing/invalid sentiment"))

        if len(tags_new) == len(tags_orig) and all(t in ("AR", "EN", "OTHER") for t in tags_new):
            tok_a.extend(tags_orig)
            tok_b.extend(tags_new)
        else:
            skipped.append((id_, f"tags len/value mismatch ({len(tags_new)} vs {len(tags_orig)})"))

    if not sent_a or not tok_a:
        print("No completed blind annotations found yet in:", filled_path)
        print("Send `iaa_blind_sample_15rows.xlsx` to a teammate to fill columns D & E, then re-run.")
        return

    lid_labels = ["AR", "EN", "OTHER"]
    sent_labels = ["Negative", "Neutral", "Positive"]

    report = {
        "n_sentences_sentiment": len(sent_a),
        "n_tokens_lid": len(tok_a),
        "sentiment_exact_agreement": round(sum(a == b for a, b in zip(sent_a, sent_b)) / len(sent_a), 4),
        "sentiment_cohen_kappa": round(float(cohen_kappa_score(sent_a, sent_b, labels=sent_labels)), 4),
        "sentiment_confusion_matrix": {
            "labels": sent_labels,
            "matrix": confusion_matrix(sent_a, sent_b, labels=sent_labels).tolist(),
        },
        "lid_token_exact_agreement": round(sum(a == b for a, b in zip(tok_a, tok_b)) / len(tok_a), 4),
        "lid_token_cohen_kappa": round(float(cohen_kappa_score(tok_a, tok_b, labels=lid_labels)), 4),
        "lid_confusion_matrix": {
            "labels": lid_labels,
            "matrix": confusion_matrix(tok_a, tok_b, labels=lid_labels).tolist(),
        },
        "skipped_items": skipped,
    }
    out_json = IAA_DIR / "iaa_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("\nSaved IAA report ->", out_json)


if __name__ == "__main__":
    main()
