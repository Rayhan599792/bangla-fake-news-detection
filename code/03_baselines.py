"""
Step 3 - Classical machine-learning baselines (TF-IDF features).

Experiments
  A. Four classifiers on headline + content:
       Logistic Regression, Linear SVM, Complement Naive Bayes, Random Forest
  B. Which part of the article carries the signal? (LR on headline only / content only)
  C. Shortcut test: retrain LR after masking news-source cues (publisher names,
     satire-site names, reporter bylines) to see how much the model depends on them.

Model selection uses the validation set; the test set is only used for the final numbers.

Outputs
  results/baseline_results.csv          metrics for every experiment (val + test)
  results/baseline_top_features.csv     strongest LR features for Fake and Real
  results/figures/fig7_baseline_comparison.png
  results/figures/fig8_confusion_matrices.png
  results/figures/fig9_lr_top_features.png
  results/figures/fig10_shortcut_test.png
"""
import json
import re
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = RES / "figures"
SEED = 42

REAL, FAKE = "#257de0", "#f47230"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9aa5b1"
plt.rcParams.update({
    "font.family": ["Segoe UI", "Nirmala UI", "DejaVu Sans"], "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})

# Bangla-aware tokenizer: sklearn's default \w pattern splits Bangla words at vowel signs.
TOKEN_PATTERN = r"[ঀ-৥ৰ-৿]{2,}"

# News-source cues found in EDA (step 2) and in LR feature weights: publisher names,
# satire-site names/bylines, wire-agency tags and reporter initials.
SOURCE_NAMES = [   # publisher / site names: masked together with any attached suffix (e.g. ঢাকাটাইমসকে)
    "মতিকণ্ঠ", "মতিকন্ঠ", "মতিবেদক", "মতিচুর",                      # satire site Motikontho + byline
    "ঢাকাটাইমস", "বাসস", "বিডিনিউজ", "জাগোনিউজ", "রাইজিংবিডি", "আরটিএনএন",
    "বাংলানিউজ", "বাংলাট্রিবিউন", "ইউএনবি", "ইত্তেফাক", "বিডিলাইভ", "স্বাধীনবাংলা",
]
MULTIWORD_SOURCES = ["বিডি লাইভ"]
REPORTER_TAGS = [  # reporter initials used as end-of-article bylines: masked only as exact tokens
    "জেআইএম", "এএইচ", "এইচকে", "আরআইপি", "এমএএস", "এমআরএম", "এসআর", "এমএস", "এমএইচ", "এএস", "আরএস",
]
BN = "\u0980-\u09E5\u09F0-\u09FF"   # Bangla letters only (digits count as separators)
# Agency/byline tags made of slash-joined parts, e.g. "(ঢাকাটাইমস/২১সেপ্টেম্বর/প্রতিনিধি/এলএ)"
BYLINE_RE = re.compile(r"\(?[\u0980-\u09FF0-9A-Za-z.]+(?:\s?/\s?[\u0980-\u09FF0-9A-Za-z.]+)+\)?")
SOURCE_RE = re.compile(
    "(?<![" + BN + "])(?:"
    + "|".join(map(re.escape, SOURCE_NAMES + MULTIWORD_SOURCES)) + ")[" + BN + "]*"
    + "|(?<![" + BN + "])(?:" + "|".join(map(re.escape, REPORTER_TAGS)) + ")(?![" + BN + "])"
)

# Date / time cues: month names, weekdays, digits and the news-agency timestamp "বাংলাদেশ সময় ... ঘণ্টা".
# These reflect WHEN an article was collected, not whether it is true.
DATE_WORDS = ["জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর",
              "অক্টোবর", "নভেম্বর", "ডিসেম্বর", "শনিবার", "রবিবার", "রোববার", "সোমবার", "মঙ্গলবার",
              "বুধবার", "বৃহস্পতিবার", "শুক্রবার", "ঘণ্টা", "সময়"]
DATE_RE = re.compile("(?<![" + BN + "])(?:" + "|".join(map(re.escape, DATE_WORDS)) + ")(?![" + BN + "])"
                     "|[০-৯0-9]+")
# offensive slang hidden from figures (kept in the CSV)
HIDE_IN_FIGURE = {"পুটু", "খানকির"}


def load():
    d = {}
    for s in ["train", "val", "test"]:
        x = pd.read_csv(DATA / f"{s}.csv", encoding="utf-8")
        x["headline"] = x["headline"].fillna("")
        x["text"] = x["headline"] + " । " + x["content"]
        d[s] = x
    return d


def vectorizer():
    return TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=3, max_df=0.9,
                           max_features=200_000, sublinear_tf=True, dtype=np.float32)


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def metrics(y, pred, score):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_fake": precision_score(y, pred),
        "recall_fake": recall_score(y, pred),
        "f1_fake": f1_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "roc_auc": roc_auc_score(y, score),
    }


def run(name, model, Xtr, ytr, sets, experiment, rows, keep=None):
    t = time.time()
    model.fit(Xtr, ytr)
    train_s = time.time() - t
    out = {}
    for split, (X, y) in sets.items():
        pred = model.predict(X)
        m = metrics(y, pred, scores(model, X))
        rows.append({"experiment": experiment, "model": name, "split": split, **m, "train_seconds": round(train_s, 1)})
        out[split] = pred
    v = [r for r in rows if r["model"] == name and r["experiment"] == experiment and r["split"] == "val"][0]
    print(f"[{experiment}] {name:<22} val macro-F1 {v['macro_f1']:.4f}  ({train_s:.1f}s)")
    if keep is not None:
        keep[name] = (model, out)
    return model


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = load()
    ytr, yva, yte = d["train"].label.values, d["val"].label.values, d["test"].label.values
    rows, fitted = [], {}

    # ---------------- A. four classifiers on full text ----------------
    vec = vectorizer()
    Xtr = vec.fit_transform(d["train"].text)
    Xva, Xte = vec.transform(d["val"].text), vec.transform(d["test"].text)
    print("TF-IDF features:", Xtr.shape[1])
    sets = {"val": (Xva, yva), "test": (Xte, yte)}
    models = {
        "Logistic Regression": LogisticRegression(C=10, class_weight="balanced", max_iter=2000, solver="liblinear"),
        "Linear SVM": LinearSVC(C=0.5, class_weight="balanced"),
        "Complement Naive Bayes": ComplementNB(alpha=0.3),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                min_samples_leaf=2, n_jobs=-1, random_state=SEED),
    }
    for name, m in models.items():
        run(name, m, Xtr, ytr, sets, "A_full_text", rows, keep=fitted)

    # top LR features
    lr = fitted["Logistic Regression"][0]
    feats = np.array(vec.get_feature_names_out())
    coef = lr.coef_[0]
    order = np.argsort(coef)
    top = pd.DataFrame({
        "fake_feature": feats[order[::-1][:40]], "fake_weight": coef[order[::-1][:40]],
        "real_feature": feats[order[:40]], "real_weight": coef[order[:40]],
    })
    top.to_csv(RES / "baseline_top_features.csv", index=False, encoding="utf-8-sig")

    # ---------------- B. headline only vs content only ----------------
    for part in ["headline", "content"]:
        v = vectorizer()
        Xa = v.fit_transform(d["train"][part])
        s = {"val": (v.transform(d["val"][part]), yva), "test": (v.transform(d["test"][part]), yte)}
        run("Logistic Regression", LogisticRegression(C=10, class_weight="balanced", max_iter=2000, solver="liblinear"),
            Xa, ytr, s, f"B_{part}_only", rows)

    # ---------------- C. shortcut test: mask news-source cues ----------------
    mask = lambda t: SOURCE_RE.sub(" ", BYLINE_RE.sub(" ", t))
    masked = {s: d[s].text.map(mask) for s in d}
    has_cue = lambda t: t.str.contains(SOURCE_RE) | t.str.contains(BYLINE_RE)
    hit_rate = {s: float(has_cue(d[s].text).mean()) for s in d}
    hits_by_class = d["train"].groupby("label")["text"].apply(lambda t: float(has_cue(t).mean())).to_dict()
    v = vectorizer()
    Xm = v.fit_transform(masked["train"])
    s = {"val": (v.transform(masked["val"]), yva), "test": (v.transform(masked["test"]), yte)}
    run("Logistic Regression", LogisticRegression(C=10, class_weight="balanced", max_iter=2000, solver="liblinear"),
        Xm, ytr, s, "C_source_cues_masked", rows)
    masked2 = {k_: t.map(lambda x: DATE_RE.sub(" ", x)) for k_, t in masked.items()}
    v2 = vectorizer()
    Xm2 = v2.fit_transform(masked2["train"])
    s2 = {"val": (v2.transform(masked2["val"]), yva), "test": (v2.transform(masked2["test"]), yte)}
    lr_d = run("Logistic Regression", LogisticRegression(C=10, class_weight="balanced", max_iter=2000, solver="liblinear"),
               Xm2, ytr, s2, "D_source_and_date_masked", rows)
    f2 = np.array(v2.get_feature_names_out()); c2 = lr_d.coef_[0]; o2 = np.argsort(c2)
    pd.DataFrame({"fake_feature": f2[o2[::-1][:40]], "fake_weight": c2[o2[::-1][:40]],
                  "real_feature": f2[o2[:40]], "real_weight": c2[o2[:40]]})         .to_csv(RES / "baseline_top_features_masked.csv", index=False, encoding="utf-8-sig")

    res = pd.DataFrame(rows)
    res.to_csv(RES / "baseline_results.csv", index=False)

    # ---------------- Figures ----------------
    A = res[(res.experiment == "A_full_text") & (res.split == "test")].set_index("model")
    names = list(models)
    mets = [("accuracy", "Accuracy"), ("precision_fake", "Precision (Fake)"),
            ("recall_fake", "Recall (Fake)"), ("f1_fake", "F1 (Fake)"), ("macro_f1", "Macro-F1")]
    colors = {n: c for n, c in zip(names, ["#0b4f9c", "#257de0", "#7fb2ee", NEUTRAL])}
    x = np.arange(len(mets)); w = 0.2
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, n in enumerate(names):
        vals = [A.loc[n, m] for m, _ in mets]
        bars = ax.bar(x + (i - 1.5) * (w + 0.01), vals, w, color=colors[n], label=n)
    ax.set_xticks(x, [l for _, l in mets])
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Baseline models on the held-out test set (8,310 articles)", loc="left")
    save(fig, "fig7_baseline_comparison.png")

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.1))
    for ax, n in zip(axes, names):
        cm = confusion_matrix(yte, fitted[n][1]["test"])
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                frac = cm[i, j] / cm[i].sum()
                ax.text(j, i, f"{cm[i, j]:,}\n({frac:.1%})", ha="center", va="center",
                        color="white" if frac > 0.5 else INK, fontsize=9)
        ax.set_xticks([0, 1], ["Real", "Fake"]); ax.set_yticks([0, 1], ["Real", "Fake"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual" if n == names[0] else "")
        ax.set_title(n, fontsize=10, loc="left"); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Confusion matrices on the test set", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "fig8_confusion_matrices.png")

    k = 15
    shown_f = top[~top.fake_feature.isin(HIDE_IN_FIGURE)].head(k)
    shown_r = top[~top.real_feature.isin(HIDE_IN_FIGURE)].head(k)
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.2))
    for ax, f, wts, col, title in [(axes[0], shown_f.fake_feature, shown_f.fake_weight, FAKE, "Pushes towards FAKE"),
                                   (axes[1], shown_r.real_feature, -shown_r.real_weight, REAL, "Pushes towards REAL")]:
        ax.barh(range(k), wts.values[::-1], color=col, height=0.6)
        ax.set_yticks(range(k), f.values[::-1], fontfamily="Nirmala UI", fontsize=11)
        ax.set_title(title, loc="left"); ax.set_xlabel("|LR coefficient|"); ax.grid(axis="y", visible=False)
    fig.suptitle("Logistic Regression: strongest TF-IDF features", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "fig9_lr_top_features.png")

    t = res[(res.model == "Logistic Regression") & (res.split == "test")].set_index("experiment")
    exps = [("A_full_text", "Headline + content"), ("B_headline_only", "Headline only"),
            ("B_content_only", "Content only"), ("C_source_cues_masked", "Sources + bylines masked"),
            ("D_source_and_date_masked", "Sources + bylines + dates masked")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    vals = [t.loc[e, "macro_f1"] for e, _ in exps]
    bars = ax.barh([l for _, l in exps][::-1], vals[::-1], color=[REAL, REAL, NEUTRAL, NEUTRAL, NEUTRAL], height=0.55)  # bottom-up: masked run highlighted
    for b in bars:
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {b.get_width():.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1); ax.set_xlabel("Test macro-F1 (Logistic Regression)"); ax.grid(axis="y", visible=False)
    ax.set_title("What does the model rely on?", loc="left")
    save(fig, "fig10_shortcut_test.png")

    summary = {
        "tfidf_features": int(Xtr.shape[1]),
        "source_cue_hit_rate_by_split": hit_rate,
        "source_cue_hit_rate_train_by_label (0=Real,1=Fake)": {int(k): v for k, v in hits_by_class.items()},
        "best_model_by_val_macro_f1": res[(res.experiment == "A_full_text") & (res.split == "val")]
            .sort_values("macro_f1", ascending=False).iloc[0]["model"],
    }
    (RES / "baseline_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("saved", name)


if __name__ == "__main__":
    main()
