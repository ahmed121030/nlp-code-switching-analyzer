"""Generate clean, high-DPI publication-ready EDA & Data Quality visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROC = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})

PALETTE = ["#2563eb", "#f97316", "#16a34a", "#dc2626", "#7c3aed", "#0891b2"]


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def plot_astd_distribution() -> None:
    df = pd.read_csv(DATA_INTERIM / "astd_cleaned.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # 4-class original distribution
    order4 = ["Objective", "Negative", "Neutral", "Positive"]
    counts4 = df["label_4_name"].value_counts().reindex(order4)
    bars = axes[0].bar(order4, counts4.values, color=["#64748b", "#dc2626", "#2563eb", "#16a34a"])
    axes[0].set_title("ASTD 4-Class Distribution (After Cleaning, n=9,632)")
    axes[0].set_ylabel("Tweets")
    for b, v in zip(bars, counts4.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 120, f"{v:,}\n({100*v/len(df):.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, max(counts4.values) * 1.18)

    # Compare 3-class variants (merged vs subjective-only)
    cats = ["Negative", "Neutral", "Positive"]
    merged = [
        int((df["label_4_name"] == "Negative").sum()),
        int(df["label_4_name"].isin(["Neutral", "Objective"]).sum()),
        int((df["label_4_name"] == "Positive").sum()),
    ]
    no_obj = [
        int((df["label_4_name"] == "Negative").sum()),
        int((df["label_4_name"] == "Neutral").sum()),
        int((df["label_4_name"] == "Positive").sum()),
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, merged, width=w, label="3-class (Obj→Neutral, n=9,632)", color="#2563eb")
    b2 = axes[1].bar(x + w / 2, no_obj, width=w, label="3-class (No Obj, n=3,209)", color="#f97316")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats)
    axes[1].set_title("Sentiment Split Variants (Team-Compatible 3 Classes)")
    axes[1].set_ylabel("Tweets")
    axes[1].legend(fontsize=8.5)
    for bars_grp in (b1, b2):
        for b in bars_grp:
            v = int(b.get_height())
            axes[1].text(b.get_x() + b.get_width() / 2, v + 90, f"{v:,}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0, max(merged) * 1.16)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_astd_class_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_lid_eda() -> None:
    train = load_jsonl(DATA_PROC / "lid" / "train.jsonl")
    tag_counts = {"AR": 0, "EN": 0, "OTHER": 0}
    cmi_vals = []
    switches = []
    lengths = []
    for r in train:
        for t in r["tags"]:
            tag_counts[t] = tag_counts.get(t, 0) + 1
        cmi_vals.append(r["cmi"])
        switches.append(r["n_switches"])
        lengths.append(r["n_tokens"])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # 1. Token tag distribution
    labels = list(tag_counts.keys())
    vals = [tag_counts[k] for k in labels]
    total = sum(vals)
    bars = axes[0].bar(labels, vals, color=["#16a34a", "#2563eb", "#94a3b8"])
    axes[0].set_title(f"LID Train Token Tags (total={total:,})")
    axes[0].set_ylabel("Token Count")
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + total * 0.015, f"{v:,}\n({100*v/total:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylim(0, max(vals) * 1.2)

    # 2. Switch count per sentence
    sw_s = pd.Series(switches).clip(upper=6).value_counts().sort_index()
    sw_labels = [str(k) if k < 6 else "6+" for k in sw_s.index]
    axes[1].bar(sw_labels, sw_s.values, color="#f97316")
    axes[1].set_title("Intra-Sentential Switch Count (LID Train)")
    axes[1].set_xlabel("AR <-> EN Switches per Sentence")
    axes[1].set_ylabel("Sentences")

    # 3. Sequence length histogram
    axes[2].hist(lengths, bins=25, color="#7c3aed", edgecolor="white", alpha=0.9)
    axes[2].axvline(np.median(lengths), color="#dc2626", linestyle="--", label=f"Median={np.median(lengths):.0f}")
    axes[2].set_title("Token Length Distribution (LID Train)")
    axes[2].set_xlabel("Tokens per Sentence")
    axes[2].set_ylabel("Sentences")
    axes[2].legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_lid_token_and_switch_eda.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_team_gold_audit() -> None:
    df = pd.read_csv(DATA_INTERIM / "self_annotated_100_cleaned.csv")
    gold = df[df["is_duplicate"] == 0]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))

    # 1. Script_Type distribution
    st_counts = gold["script_type"].value_counts()
    axes[0].barh(st_counts.index[::-1], st_counts.values[::-1], color="#0891b2")
    axes[0].set_title("Team Gold Set: Script Type (n=99 unique)")
    axes[0].set_xlabel("Samples")
    for i, v in enumerate(st_counts.values[::-1]):
        axes[0].text(v + 0.5, i, str(v), va="center", fontsize=9)

    # 2. Sentiment balance
    s_order = ["Positive", "Neutral", "Negative"]
    s_counts = gold["sentiment"].value_counts().reindex(s_order)
    bars = axes[1].bar(s_order, s_counts.values, color=["#16a34a", "#2563eb", "#dc2626"])
    axes[1].set_title("Team Gold Set: Sentiment Balance")
    axes[1].set_ylabel("Samples")
    for b, v in zip(bars, s_counts.values):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v} ({100*v/len(gold):.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, max(s_counts.values) * 1.18)

    # 3. Annotator contribution (all 100 rows incl. dup audit)
    ann_counts = df["annotator"].value_counts().sort_index()
    bars2 = axes[2].bar(ann_counts.index, ann_counts.values, color=PALETTE[:len(ann_counts)])
    axes[2].set_title("Team Allocation Completion (All 100 Rows)")
    axes[2].set_ylabel("Assigned Rows")
    axes[2].tick_params(axis="x", rotation=15)
    for b, v in zip(bars2, ann_counts.values):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v}/25", ha="center", va="bottom", fontsize=9)
    axes[2].set_ylim(0, 30)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_team_gold_audit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_franco_and_splits() -> None:
    sample = pd.read_csv(DATA_INTERIM / "egyptian_arabizi_sample_10k.csv")
    ak_train = pd.read_csv(DATA_PROC / "normalization" / "train.csv")
    contract = json.loads((DATA_PROC / "data_contract.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # 1. Egyptian Arabizi corpus document length (clipped 99th pct for readability)
    cap = np.percentile(sample["text_len_words"], 99)
    w_clipped = sample["text_len_words"].clip(upper=cap)
    axes[0].hist(w_clipped, bins=30, color="#2563eb", edgecolor="white", alpha=0.9)
    axes[0].axvline(sample["text_len_words"].median(), color="#dc2626", linestyle="--",
                    label=f"Median={sample['text_len_words'].median():.0f} words")
    axes[0].set_title("Egyptian Arabizi Corpus (10k Sample of 571,524)")
    axes[0].set_xlabel("Words per Document (clipped at P99)")
    axes[0].set_ylabel("Documents")
    axes[0].legend(fontsize=9)

    # 2. ArabiziKit dialect distribution
    d_counts = ak_train["dialect"].value_counts()
    bars = axes[1].bar(d_counts.index, d_counts.values, color=PALETTE[:len(d_counts)])
    axes[1].set_title("ArabiziKit Parallel Train Split by Dialect (n=226)")
    axes[1].set_ylabel("Parallel Sentences")
    axes[1].tick_params(axis="x", rotation=15)
    for b, v in zip(bars, d_counts.values):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1, str(v), ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, max(d_counts.values) * 1.18)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_franco_corpus_and_arabizikit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 5. Summary chart of final split sizes across tasks
    fig2, ax = plt.subplots(figsize=(9.5, 4.0))
    tasks = ["LID (AR-EN CS)", "ASTD 3-Class (All)", "ASTD 3-Class (No Obj)", "ArabiziKit Parallel"]
    tr = [
        contract["datasets"]["lid_ar_en"]["train"],
        contract["datasets"]["sentiment_astd"]["variant_3class"]["train"],
        contract["datasets"]["sentiment_astd"]["variant_3class_no_obj"]["train"],
        226,
    ]
    va = [
        contract["datasets"]["lid_ar_en"]["val"],
        contract["datasets"]["sentiment_astd"]["variant_3class"]["val"],
        contract["datasets"]["sentiment_astd"]["variant_3class_no_obj"]["val"],
        48,
    ]
    te = [
        contract["datasets"]["lid_ar_en"]["test"],
        contract["datasets"]["sentiment_astd"]["variant_3class"]["test"],
        contract["datasets"]["sentiment_astd"]["variant_3class_no_obj"]["test"],
        49,
    ]
    y = np.arange(len(tasks))
    ax.barh(y, tr, color="#2563eb", label="Train (80%)")
    ax.barh(y, va, left=tr, color="#f97316", label="Val (10%)")
    ax.barh(y, te, left=np.array(tr) + np.array(va), color="#16a34a", label="Test (10%)")
    ax.set_yticks(y)
    ax.set_yticklabels(tasks)
    ax.invert_yaxis()
    ax.set_xlabel("Samples")
    ax.set_title("Final Leakage-Free Dataset Splits (Seed = 42)")
    ax.legend(loc="lower right")
    for i, (a, b, c) in enumerate(zip(tr, va, te)):
        ax.text(a + b + c + 120, i, f"{a+b+c:,}", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, max(np.array(tr) + np.array(va) + np.array(te)) * 1.12)
    plt.tight_layout()
    fig2.savefig(FIG_DIR / "05_final_split_summary.png", dpi=180, bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    plot_astd_distribution()
    plot_lid_eda()
    plot_team_gold_audit()
    plot_franco_and_splits()
    print("Saved 5 EDA figures ->", FIG_DIR)


if __name__ == "__main__":
    main()
