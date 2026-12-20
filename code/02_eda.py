"""
Step 2 - Exploratory Data Analysis (EDA).

Reads the cleaned splits produced by 01_data_prep.py and results/data_audit.json,
and saves report-ready figures (PNG, 200 dpi) plus summary statistics.

Outputs
  results/figures/fig1_cleaning_pipeline.png   rows left after each cleaning step
  results/figures/fig2_split_leakage.png       shared articles: original split vs new split
  results/figures/fig3_class_balance.png       Real/Fake per split
  results/figures/fig4_fake_subtypes.png       fake sub-type counts
  results/figures/fig5_length_distribution.png article length by class
  results/figures/fig6_distinctive_words.png   words most typical of Fake vs Real
  results/eda_summary.json
  results/distinctive_words.csv
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = RES / "figures"

# Palette (validated categorical slots 1-2) and text inks
REAL, FAKE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#9aa5b1"

plt.rcParams.update({
    "font.family": ["Segoe UI", "Nirmala UI", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "figure.facecolor": "white",
})

BN_WORD = re.compile(r"[ঀ-৥ৰ-৿]+")   # Bangla letters, no Bangla digits
# offensive slang kept in the CSV but hidden from report figures
HIDE_IN_FIGURE = {"খানকির", "পুটু"}
THOUSANDS = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("saved", name)


def hbar_labels(ax, bars, fmt="{:,.0f}"):
    for b in bars:
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(b.get_width()),
                va="center", ha="left", fontsize=9, color=INK)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    audit = json.loads((RES / "data_audit.json").read_text(encoding="utf-8"))
    splits = {s: pd.read_csv(DATA / f"{s}.csv", encoding="utf-8") for s in ["train", "val", "test"]}
    df = pd.concat([d.assign(split=s) for s, d in splits.items()], ignore_index=True)
    df["headline"] = df["headline"].fillna("")
    df["n_words"] = df["content"].str.split().str.len()
    df["n_head_words"] = df["headline"].str.split().str.len()
    summary = {}

    # ---------- Fig 1: cleaning pipeline ----------
    raw = audit["ds1_raw"]["rows"]
    c = audit["cleaning"]
    steps = [
        ("Raw BanFakeNews-2.0", raw),
        ("− empty articles", raw - c["removed_empty"]),
        ("− non-Bangla articles", raw - c["removed_empty"] - c["removed_non_bangla"]),
        ("− contradictory labels", raw - c["removed_empty"] - c["removed_non_bangla"] - c["removed_conflicting_label_rows"]),
        ("− duplicates (final)", c["final_rows"]),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    names, vals = zip(*steps)
    # bars are drawn bottom-up, so the first colour is the final (kept) dataset
    bars = ax.barh(names[::-1], vals[::-1], color=[REAL] + [NEUTRAL] * 4, height=0.6)
    hbar_labels(ax, bars)
    ax.set_xlim(0, raw * 1.15)
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.set_xlabel("Articles")
    ax.grid(axis="y", visible=False)
    ax.set_title("Data cleaning: articles remaining after each step", loc="left")
    save(fig, "fig1_cleaning_pipeline.png")

    # ---------- Fig 2: leakage original vs new split ----------
    old = audit["ds1_provided_split_leakage"]
    new = audit["new_split"]["leakage_check"]
    pairs = ["Train–Test", "Train–Val", "Val–Test"]
    old_v = [old["train_test_shared_articles"], old["train_val_shared_articles"], old["val_test_shared_articles"]]
    new_v = [new["train_test"], new["train_val"], new["val_test"]]
    x = np.arange(len(pairs)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    b1 = ax.bar(x - w / 2 - 0.01, old_v, w, color=NEUTRAL, label="Original split (provided)")
    b2 = ax.bar(x + w / 2 + 0.01, new_v, w, color=REAL, label="New split (this project)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, pairs)
    ax.set_ylabel("Articles shared between splits")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Data leakage: identical articles across splits", loc="left")
    save(fig, "fig2_split_leakage.png")

    # ---------- Fig 3: class balance per split ----------
    tab = df.groupby(["split", "label"]).size().unstack().reindex(["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ylab = ["Train", "Validation", "Test"][::-1]
    real = tab[0].values[::-1]; fake = tab[1].values[::-1]
    ax.barh(ylab, real, color=REAL, height=0.55, label="Real")
    ax.barh(ylab, fake, left=real + real.max() * 0.004, color=FAKE, height=0.55, label="Fake")
    for i, (r, f) in enumerate(zip(real, fake)):
        ax.text(r / 2, i, f"Real {r:,}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(r + f + real.max() * 0.01, i, f"Fake {f:,} ({100 * f / (r + f):.1f}%)", va="center", fontsize=9)
    ax.set_xlim(0, (real + fake).max() * 1.28)
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.set_xlabel("Articles")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=2)
    ax.set_title("Class balance in each split (stratified 70/15/15)", loc="left")
    save(fig, "fig3_class_balance.png")

    # ---------- Fig 4: fake sub-types ----------
    st = df.loc[df.label == 1, "fake_subtype"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 2.6))
    names = [f"Sub-type {int(i)}" for i in st.index][::-1]
    bars = ax.barh(names, st.values[::-1], color=FAKE, height=0.55)
    hbar_labels(ax, bars)
    ax.set_xlim(0, st.max() * 1.18)
    ax.set_xlabel("Fake articles")
    ax.grid(axis="y", visible=False)
    ax.set_title("Fake news by original sub-type label (merged into 'Fake')", loc="left")
    save(fig, "fig4_fake_subtypes.png")

    # ---------- Fig 5: length distribution ----------
    cap = int(df["n_words"].quantile(0.99))
    bins = np.linspace(0, cap, 60)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for lab, col, name in [(0, REAL, "Real"), (1, FAKE, "Fake")]:
        v = df.loc[(df.label == lab) & (df.n_words <= cap), "n_words"]
        h, e = np.histogram(v, bins=bins, density=True)
        ax.step(e[:-1], h * 100 * (e[1] - e[0]), where="post", color=col, linewidth=2, label=f"{name} (median {int(df.loc[df.label == lab, 'n_words'].median())} words)")
    ax.set_xlabel(f"Words per article (longest 1% beyond {cap} words not shown)")
    ax.set_ylabel("% of articles")
    ax.legend(loc="upper right")
    ax.set_title("Article length by class", loc="left")
    save(fig, "fig5_length_distribution.png")

    # ---------- Distinctive words (smoothed log-odds) ----------
    cnt = {0: Counter(), 1: Counter()}
    for lab, text in zip(df["label"], df["headline"] + " " + df["content"]):
        cnt[lab].update(BN_WORD.findall(text))
    n0, n1 = sum(cnt[0].values()), sum(cnt[1].values())
    vocab = set(cnt[0]) | set(cnt[1])
    rows = []
    for w_ in vocab:
        a, b = cnt[1][w_], cnt[0][w_]
        if a + b < 300 or len(w_) < 2:
            continue
        lo = math.log((a + 1) / (n1 + len(vocab))) - math.log((b + 1) / (n0 + len(vocab)))
        rows.append((w_, a, b, lo))
    dw = pd.DataFrame(rows, columns=["word", "fake_count", "real_count", "log_odds_fake_vs_real"])
    dw = dw.sort_values("log_odds_fake_vs_real", ascending=False)
    dw.to_csv(RES / "distinctive_words.csv", index=False, encoding="utf-8-sig")

    k = 15
    shown = dw[~dw["word"].isin(HIDE_IN_FIGURE)]
    top_f = shown.head(k); top_r = shown.tail(k).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.2))
    for ax, d, col, title, sign in [(axes[0], top_f, FAKE, "More typical of FAKE", 1),
                                    (axes[1], top_r, REAL, "More typical of REAL", -1)]:
        vals = sign * d["log_odds_fake_vs_real"].values
        ax.barh(d["word"].values[::-1], vals[::-1], color=col, height=0.6)
        ax.set_yticks(range(k), d["word"].values[::-1], fontfamily="Nirmala UI", fontsize=11)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Log-odds ratio")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Most distinctive Bangla words per class (min. 300 occurrences)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "fig6_distinctive_words.png")

    # ---------- Summary ----------
    for lab, name in [(0, "real"), (1, "fake")]:
        d = df[df.label == lab]
        summary[name] = {
            "articles": int(len(d)),
            "words_mean": round(float(d.n_words.mean()), 1),
            "words_median": int(d.n_words.median()),
            "words_p95": int(d.n_words.quantile(0.95)),
            "headline_words_mean": round(float(d.n_head_words.mean()), 1),
            "tokens_total": int(n0 if lab == 0 else n1),
        }
    summary["vocabulary_size_bangla_words"] = len(vocab)
    summary["articles_over_300_words_pct"] = round(100 * float((df.n_words > 300).mean()), 1)
    summary["top_fake_words"] = top_f["word"].tolist()
    summary["top_real_words"] = top_r["word"].tolist()
    (RES / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
