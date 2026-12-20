"""Generate a blind 15-row re-annotation Excel workbook for genuine Cohen's Kappa IAA (§5.3 Bonus)."""

from __future__ import annotations

import json
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
IAA_DIR = PROJECT_ROOT / "data" / "processed" / "iaa"
IAA_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(DATA_INTERIM / "self_annotated_100_cleaned.csv")
    gold = df[df["is_duplicate"] == 0].copy()

    # Stratified sample of 15 rows: 5 Positive, 5 Neutral, 5 Negative (diverse scripts & annotators)
    parts = []
    for sent in ["Positive", "Neutral", "Negative"]:
        sub = gold[gold["sentiment"] == sent].sort_values("id")
        parts.append(sub.sample(n=5, random_state=42))
    sample = pd.concat(parts, ignore_index=True).sort_values("id").reset_index(drop=True)

    # Save reference key privately for compute_iaa.py (DO NOT send this CSV to the second annotator!)
    sample[["id", "raw_text", "tags", "sentiment", "annotator", "script_type"]].to_csv(
        IAA_DIR / "iaa_original_reference_DO_NOT_SHARE.csv", index=False, encoding="utf-8-sig"
    )

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Blind_Annotation"

    headers = ["ID", "Raw_Text", "Word_Count_Check", "Lang_Tags (AR / EN / OTHER)", "Sentiment", "Notes (Optional)"]
    header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)

    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, row in sample.iterrows():
        excel_row = r_idx + 2
        raw_text = str(row["raw_text"])
        wc = len(raw_text.split())
        ws.cell(row=excel_row, column=1, value=int(row["id"])).alignment = Alignment(horizontal="center")
        ws.cell(row=excel_row, column=2, value=raw_text).alignment = Alignment(wrap_text=True, vertical="center")
        ws.cell(row=excel_row, column=3, value=wc).alignment = Alignment(horizontal="center")
        ws.cell(row=excel_row, column=4, value="")  # Blank for blind annotator
        ws.cell(row=excel_row, column=5, value="")  # Dropdown
        ws.cell(row=excel_row, column=6, value="")

    # Excel dropdown validation for Sentiment
    dv = DataValidation(type="list", formula1='"Positive,Neutral,Negative"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{len(sample)+1}")

    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 48
    ws.column_dimensions["C"].width = 18
    ws.column_dimensions["D"].width = 36
    ws.column_dimensions["E"].width = 16
    ws.column_dimensions["F"].width = 24
    ws.row_dimensions[1].height = 28
    for r in range(2, len(sample) + 2):
        ws.row_dimensions[r].height = 26

    # Instructions sheet
    wi = wb.create_sheet("Instructions")
    instructions = [
        "NLP Option 1 — Blind Inter-Annotator Agreement (IAA) Sheet (15 Rows)",
        "Goal: Independently annotate these 15 sentences WITHOUT looking at the main team sheet.",
        "Takes ~3 minutes! Return this file to Ahmed so we can compute real Cohen's Kappa.",
        "",
        "Rules for Lang_Tags:",
        "• AR = Arabic script OR Franco/Arabizi words (e.g., gamda, 3ayez, el, msh)",
        "• EN = Explicit English words (e.g., movie, update, support, boring)",
        "• OTHER = Named entities, @mentions, #hashtags, standalone numbers, standalone punctuation, emojis",
        "• STRICT 1:1 RULE: Number of space-separated tags MUST equal Word_Count_Check!",
        "",
        "Rules for Sentiment:",
        "• Choose Positive, Neutral, or Negative from the dropdown.",
        "",
        "Example:",
        '  Raw_Text: "el movie كانت gamda gedan" (Word_Count_Check = 5)',
        '  Lang_Tags: "AR EN AR AR AR" | Sentiment: Positive',
    ]
    for i, line in enumerate(instructions, start=1):
        c = wi.cell(row=i, column=1, value=line)
        if i == 1:
            c.font = Font(bold=True, size=13, color="1E3A8A")
        else:
            c.font = Font(size=11)
    wi.column_dimensions["A"].width = 92

    out_xlsx = IAA_DIR / "iaa_blind_sample_15rows.xlsx"
    wb.save(out_xlsx)
    print(f"Saved blind 15-row IAA sheet -> {out_xlsx}")
    print(f"Saved private reference key  -> {IAA_DIR / 'iaa_original_reference_DO_NOT_SHARE.csv'}")


if __name__ == "__main__":
    main()
