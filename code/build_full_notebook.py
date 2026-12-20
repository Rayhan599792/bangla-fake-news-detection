"""
Builds notebooks/BanglaFake_Full_Pipeline.ipynb - ONE Colab notebook that reproduces every Phase-I result:
data audit & cleaning, EDA, baselines, shortcut tests, data-quality findings, word-level explanations,
and (on a GPU) BanglaBERT fine-tuning with calibration and the shortcut test.

Run:  .venv/Scripts/python code/build_full_notebook.py
Then (optional, to embed outputs): .venv/Scripts/python code/run_full_notebook.py
"""
import importlib.util
import json
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "BanglaFake_Full_Pipeline.ipynb"

cells = []
md = lambda s: cells.append(("markdown", textwrap.dedent(s).strip("\n")))
code = lambda s: cells.append(("code", textwrap.dedent(s).strip("\n")))

# =====================================================================================================
md(r"""
# Reliable and Explainable Deep Learning for Bangla Fake News Detection
### FYDP Phase-I — complete pipeline and results (one notebook)
**Rayhan Bhuyan (0242220005101352)** · Supervisor: Muhammed Masum Bakaul · Co-supervisor: Tapasy Rabeya ·
Dept. of CSE, Daffodil International University

This notebook reproduces **every result in the Phase-I report**, from the raw data to the final numbers:

| Part | What it shows |
|---|---|
| 1 | Data audit & cleaning — duplicates, leakage, contradictory labels, leakage-free split |
| 2 | Exploratory data analysis |
| 3 | Baseline models (TF-IDF + LR / SVM / NB / RF) |
| 4 | Reliability: shortcut tests (headline, sources, bylines, dates) |
| 5 | Data-quality findings (stripped text, debunk articles, regional cue) |
| 6 | Word-level explanations (Phase-I explainability) |
| 7 | BanglaBERT: token lengths, fine-tuning, evaluation, calibration, shortcut test (**needs a GPU**) |

### How to run on Google Colab
1. In Google Drive create **`MyDrive/BanglaFake/raw/`** and upload the 4 files from `D:\BanglaFake\data\colab_full\`:
   `train_cleaned.csv.gz`, `val_cleaned.csv.gz`, `test_cleaned.csv.gz`, `bengali_fake_news.csv.gz`.
2. For Part 7 choose **Runtime → Change runtime type → T4 GPU** (Parts 1–6 also run on CPU, ~10 min).
3. **Runtime → Run all.** Parts 1–6 take about 10 minutes; Part 7 about 1.5–2.5 hours on a T4.
""")

md("## 0. Setup")
code(r"""
import os, sys, re, json, math, time, unicodedata, html
from collections import Counter
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    !pip install -q datasets accelerate git+https://github.com/csebuetnlp/normalizer
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/BanglaFake"
else:
    BASE = os.environ.get("BANGLAFAKE_BASE", ".")
RAW_DIR, DATA_DIR = f"{BASE}/raw", f"{BASE}/data"
RES_DIR = f"{BASE}/results"; FIG_DIR = f"{RES_DIR}/figures"
for p in (DATA_DIR, FIG_DIR):
    os.makedirs(p, exist_ok=True)

import numpy as np, pandas as pd
import matplotlib, matplotlib.pyplot as plt, matplotlib.ticker as mticker
from IPython.display import display, HTML, Markdown
from sklearn.model_selection import train_test_split
pd.set_option("display.width", 160); pd.set_option("display.max_colwidth", 80)
SEED = 42

REAL, FAKE, NEUTRAL, INK, INK2, GRID = "#257de0", "#f47230", "#9aa5b1", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 150, "savefig.bbox": "tight", "figure.dpi": 100})
THOUSANDS = mticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
def save(fig, name):
    fig.savefig(f"{FIG_DIR}/{name}"); plt.show()

# Bangla text is shown with HTML (the browser shapes Bangla correctly; matplotlib may not)
BN_STYLE = "font-family:'Noto Sans Bengali','Nirmala UI','Vrinda',sans-serif;font-size:15px"
def bar_table(items, color, title, value_label="score"):
    mx = max([abs(v) for _, v in items] or [1])
    rows = "".join(f"<tr><td style='text-align:right;padding:1px 8px;{BN_STYLE}'>{html.escape(str(w))}</td>"
                   f"<td><div style='background:{color};height:13px;width:{int(220*abs(v)/mx)}px;border-radius:0 3px 3px 0'></div></td>"
                   f"<td style='color:#666;font-size:12px;padding-left:6px'>{v:.2f}</td></tr>" for w, v in items)
    return f"<div style='display:inline-block;vertical-align:top;margin-right:28px'><b>{title}</b><table>{rows}</table></div>"
print("Base folder:", BASE, "| Colab:", IN_COLAB)
""")

# ----------------------------------------------------------------------------------------- PART 1
md(r"""
## Part 1 — Data audit and cleaning
**Main dataset:** BanFakeNews-2.0 (cleaned Kaggle release, pre-split train/val/test). Label 3 = authentic news;
labels 0, 1, 2 = three sub-types of fake news. **Secondary dataset:** Bengali Fake News (11,839 articles) — audited
to decide whether it can be merged.
""")
code(r"""
URL_RE = re.compile(r"(https?://\S+|www\.\S+)"); EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
HTML_RE = re.compile(r"<[^>]+>|&[a-z]+;"); SITE_TAG_RE = re.compile(r"\s[-|]\s*[A-Za-z][A-Za-z .]{2,30}$")
REPEAT_PUNCT_RE = re.compile(r"([!?.*।])\1{1,}"); SPACE_RE = re.compile(r"\s+")
BANGLA_RE = re.compile(r"[\u0980-\u09FF]"); LETTER_RE = re.compile(r"[\u0980-\u09FFA-Za-z]")

def clean(text, is_headline=False):
    if not isinstance(text, str): return ""
    t = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    t = HTML_RE.sub(" ", EMAIL_RE.sub(" ", URL_RE.sub(" ", t))).replace("***", " ")
    t = SPACE_RE.sub(" ", REPEAT_PUNCT_RE.sub(r"\1", t)).strip()
    return SITE_TAG_RE.sub("", t).strip() if is_headline else t

def bangla_ratio(t):
    n = len(LETTER_RE.findall(t)); return len(BANGLA_RE.findall(t)) / n if n else 0.0
key = lambda t: SPACE_RE.sub(" ", str(t)).strip()

parts = []
for split in ["train", "val", "test"]:
    x = pd.read_csv(f"{RAW_DIR}/{split}_cleaned.csv.gz"); x["orig_split"] = split; parts.append(x)
ds1 = pd.concat(parts, ignore_index=True).rename(columns={"Headline": "headline", "Content": "content", "Label": "orig_label"})
ds1["_k"] = ds1["content"].map(key)

print(f"BanFakeNews-2.0: {len(ds1):,} articles"); display(ds1.groupby(["orig_split", "orig_label"]).size().unstack())
sets = {s: set(ds1.loc[ds1.orig_split == s, "_k"]) for s in ["train", "val", "test"]}
leak = {"Train–Test": len(sets["train"] & sets["test"]), "Train–Val": len(sets["train"] & sets["val"]),
        "Val–Test": len(sets["val"] & sets["test"])}
print("Identical articles shared between the PROVIDED splits (data leakage):", leak)
print("Duplicate articles in total:", int(ds1.duplicated("_k").sum()))
""")
code(r"""
# Secondary dataset: is it independent?
ds2 = pd.read_csv(f"{RAW_DIR}/bengali_fake_news.csv.gz")
h2l = dict(zip(ds1["headline"].map(key), ds1["orig_label"]))
ds2["ds1_label"] = ds2["headline"].map(key).map(h2l)
m = ds2["ds1_label"].notna()
ds2_bin = ds2["label"].map({1: 0, 0: 1})                               # ds2: 1 = real, 0 = fake
ds1_bin = ds2["ds1_label"].map(lambda v: np.nan if pd.isna(v) else (0 if v == 3 else 1))
ds2_audit = {"rows": len(ds2), "headlines_also_in_BanFakeNews2": int(m.sum()),
             "label_conflicts": int((ds2_bin[m] != ds1_bin[m]).sum())}
print(ds2_audit, "\n=> almost entirely a re-labelled copy of BanFakeNews-2.0 with conflicting labels: NOT merged.")
""")
code(r"""
# Cleaning
df = ds1.copy()
df["headline"] = df["headline"].map(lambda x: clean(x, True)); df["content"] = df["content"].map(clean)
steps = [("Raw BanFakeNews-2.0", len(df))]
df = df[df["content"].str.len() > 0];                                   steps.append(("− empty articles", len(df)))
df["label"] = (df["orig_label"] != 3).astype(int)                       # 1 = Fake, 0 = Real
df["fake_subtype"] = df["orig_label"].where(df["label"] == 1, -1)
df = df[df["content"].map(bangla_ratio) >= 0.5];                        steps.append(("− non-Bangla articles", len(df)))
df["_k"] = df["content"].map(key)
nl = df.groupby("_k")["label"].nunique(); conflict = set(nl[nl > 1].index)
df = df[~df["_k"].isin(conflict)];                                      steps.append(("− contradictory labels", len(df)))
df = df.drop_duplicates("_k");                                          steps.append(("− duplicates (final)", len(df)))
display(pd.DataFrame(steps, columns=["Step", "Articles remaining"]))

df = df[["headline", "content", "label", "fake_subtype", "orig_label"]].reset_index(drop=True)
train, tmp = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
val, test = train_test_split(tmp, test_size=0.50, stratify=tmp["label"], random_state=SEED)
splits = {"train": train, "val": val, "test": test}
kk = lambda p: set(p["content"].map(key))
new_leak = {"Train–Test": len(kk(train) & kk(test)), "Train–Val": len(kk(train) & kk(val)), "Val–Test": len(kk(val) & kk(test))}
display(pd.DataFrame({s: {"articles": len(p), "fake": int(p.label.sum()), "fake %": round(100 * p.label.mean(), 1)}
                      for s, p in splits.items()}).T)
print("Shared articles in the NEW split:", new_leak)
for s, p in splits.items():
    p.to_csv(f"{DATA_DIR}/{s}.csv.gz", index=False, compression="gzip")
""")

# ----------------------------------------------------------------------------------------- PART 2
md("## Part 2 — Exploratory data analysis")
code(r"""
fig, ax = plt.subplots(figsize=(7.5, 3)); names, vals = zip(*steps)
bars = ax.barh(names[::-1], vals[::-1], color=[REAL] + [NEUTRAL] * 4, height=0.6)
for b in bars: ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {b.get_width():,.0f}", va="center", fontsize=9)
ax.set_xlim(0, vals[0] * 1.15); ax.xaxis.set_major_formatter(THOUSANDS); ax.grid(axis="y", visible=False)
ax.set_title("Data cleaning: articles remaining after each step", loc="left"); save(fig, "fig1_cleaning_pipeline.png")

x = np.arange(3); w = 0.36; fig, ax = plt.subplots(figsize=(6.5, 3.2))
b1 = ax.bar(x - w/2, list(leak.values()), w, color=NEUTRAL, label="Original split (provided)")
b2 = ax.bar(x + w/2, list(new_leak.values()), w, color=REAL, label="New split")
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width()/2, b.get_height(), f"{int(b.get_height()):,}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x, list(leak)); ax.set_ylabel("Shared articles"); ax.grid(axis="x", visible=False); ax.legend()
ax.set_title("Data leakage: identical articles across splits", loc="left"); save(fig, "fig2_split_leakage.png")

tab = pd.DataFrame({s: p.label.value_counts() for s, p in splits.items()}).T.reindex(["train", "val", "test"])
fig, ax = plt.subplots(figsize=(7.5, 2.6)); lab = ["Train", "Validation", "Test"][::-1]
r_, f_ = tab[0].values[::-1], tab[1].values[::-1]
ax.barh(lab, r_, color=REAL, height=.55, label="Real"); ax.barh(lab, f_, left=r_ + r_.max() * .004, color=FAKE, height=.55, label="Fake")
for i, (r, f) in enumerate(zip(r_, f_)): ax.text(r + f + r_.max() * .01, i, f"Fake {f:,} ({100*f/(r+f):.1f}%)", va="center", fontsize=9)
ax.set_xlim(0, (r_ + f_).max() * 1.28); ax.xaxis.set_major_formatter(THOUSANDS); ax.grid(axis="y", visible=False); ax.legend(loc="lower right")
ax.set_title("Class balance in each split (stratified 70/15/15)", loc="left"); save(fig, "fig3_class_balance.png")
""")
code(r"""
full = pd.concat(splits.values()); full["n_words"] = full["content"].str.split().str.len()
full["n_head"] = full["headline"].fillna("").str.split().str.len()
display(full.groupby(full.label.map({0: "Real", 1: "Fake"}))[["n_words", "n_head"]].agg(["mean", "median"]).round(1))
st = full.loc[full.label == 1, "fake_subtype"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 2.4)); bars = ax.barh([f"Sub-type {int(i)}" for i in st.index][::-1], st.values[::-1], color=FAKE, height=.55)
for b in bars: ax.text(b.get_width(), b.get_y() + b.get_height()/2, f" {b.get_width():,.0f}", va="center", fontsize=9)
ax.set_xlim(0, st.max() * 1.18); ax.grid(axis="y", visible=False); ax.set_title("Fake articles by original sub-type", loc="left")
save(fig, "fig4_fake_subtypes.png")
cap = int(full.n_words.quantile(.99)); bins = np.linspace(0, cap, 60); fig, ax = plt.subplots(figsize=(7.5, 3.2))
for lab_, col, nm in [(0, REAL, "Real"), (1, FAKE, "Fake")]:
    v = full.loc[(full.label == lab_) & (full.n_words <= cap), "n_words"]; h, e = np.histogram(v, bins=bins, density=True)
    ax.step(e[:-1], h * 100 * (e[1] - e[0]), where="post", color=col, lw=2, label=f"{nm} (median {int(full.loc[full.label == lab_, 'n_words'].median())} words)")
ax.set_xlabel(f"Words per article (longest 1% beyond {cap} not shown)"); ax.set_ylabel("% of articles"); ax.legend()
ax.set_title("Article length by class", loc="left"); save(fig, "fig5_length_distribution.png")
""")
code(r"""
# Most distinctive words per class (smoothed log-odds); two offensive slang words are hidden
BN_WORD = re.compile(r"[\u0980-\u09E5\u09F0-\u09FF]+"); HIDE = {"খানকির", "পুটু"}
cnt = {0: Counter(), 1: Counter()}
for lab_, t in zip(full.label, full.headline.fillna("") + " " + full.content): cnt[lab_].update(BN_WORD.findall(t))
n0, n1 = sum(cnt[0].values()), sum(cnt[1].values()); V = len(set(cnt[0]) | set(cnt[1]))
lo = {w: math.log((cnt[1][w] + 1) / (n1 + V)) - math.log((cnt[0][w] + 1) / (n0 + V))
      for w in set(cnt[0]) | set(cnt[1]) if cnt[0][w] + cnt[1][w] >= 300 and len(w) > 1 and w not in HIDE}
srt = sorted(lo.items(), key=lambda kv: kv[1])
display(HTML(bar_table(srt[::-1][:15], FAKE, "Most typical of FAKE") + bar_table([(w, -v) for w, v in srt[:15]], REAL, "Most typical of REAL")))
print("Note: satire-site names (মতিকণ্ঠ, মতিবেদক) and publisher/reporter tags (ঢাকাটাইমস, জেআইএম) → possible source shortcuts.")
""")

# ----------------------------------------------------------------------------------------- PART 3
md(r"""
## Part 3 — Baseline models (TF-IDF features)
scikit-learn's default tokenizer breaks Bangla words at vowel signs (`প্রধানমন্ত্রী` → `রধ`, `নমন`), so a Bangla-aware
token pattern is used. All models use class weights (only 15.7% of articles are fake). Model choice uses the
validation set; the test set is used once.
""")
code(r"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

print("default tokenizer:", re.findall(r"(?u)\b\w\w+\b", "প্রধানমন্ত্রী বিস্ফোরণে নিহত"))
TOKEN_PATTERN = r"[\u0980-\u09E5\u09F0-\u09FF]{2,}"
print("Bangla-aware    :", re.findall(TOKEN_PATTERN, "প্রধানমন্ত্রী বিস্ফোরণে নিহত"))

for p in splits.values(): p["text"] = p["headline"].fillna("") + " । " + p["content"]
ytr, yva, yte = (splits[s].label.values for s in ["train", "val", "test"])
vectorizer = lambda: TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=3, max_df=0.9,
                                     max_features=200_000, sublinear_tf=True, dtype=np.float32)
def metrics(y, pred, score):
    return {"accuracy": accuracy_score(y, pred), "precision_fake": precision_score(y, pred), "recall_fake": recall_score(y, pred),
            "f1_fake": f1_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"), "roc_auc": roc_auc_score(y, score)}
score_of = lambda m, X: m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)
rows, fitted = [], {}
def run(name, model, Xtr, sets, exp):
    t0 = time.time(); model.fit(Xtr, ytr); sec = round(time.time() - t0, 1)
    for split, (X, y) in sets.items():
        rows.append({"experiment": exp, "model": name, "split": split, **metrics(y, model.predict(X), score_of(model, X)), "train_seconds": sec})
    return model
LR_ = lambda: LogisticRegression(C=10, class_weight="balanced", max_iter=2000, solver="liblinear")

vec = vectorizer(); Xtr = vec.fit_transform(splits["train"].text)
sets = {"val": (vec.transform(splits["val"].text), yva), "test": (vec.transform(splits["test"].text), yte)}
models = {"Logistic Regression": LR_(), "Linear SVM": LinearSVC(C=0.5, class_weight="balanced"),
          "Complement Naive Bayes": ComplementNB(alpha=0.3),
          "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=SEED)}
for n, m_ in models.items(): fitted[n] = run(n, m_, Xtr, sets, "A_full_text")
res = pd.DataFrame(rows)
A = res[(res.experiment == "A_full_text") & (res.split == "test")].set_index("model")
display(A[["accuracy", "precision_fake", "recall_fake", "f1_fake", "macro_f1", "roc_auc"]].round(4)
        .style.highlight_max(color="#dbeafc").format("{:.4f}"))
""")
code(r"""
mets = [("accuracy", "Accuracy"), ("precision_fake", "Precision (Fake)"), ("recall_fake", "Recall (Fake)"), ("f1_fake", "F1 (Fake)"), ("macro_f1", "Macro-F1")]
cols = dict(zip(models, ["#0b4f9c", "#257de0", "#7fb2ee", NEUTRAL])); x = np.arange(len(mets)); fig, ax = plt.subplots(figsize=(9, 3.6))
for i, n in enumerate(models): ax.bar(x + (i - 1.5) * .21, [A.loc[n, k] for k, _ in mets], .2, color=cols[n], label=n)
ax.set_xticks(x, [l for _, l in mets]); ax.set_ylim(0, 1.05); ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
ax.grid(axis="x", visible=False); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.1))
ax.set_title(f"Baseline models on the held-out test set ({len(yte):,} articles)", loc="left"); save(fig, "fig7_baseline_comparison.png")

fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for ax, n in zip(axes, models):
    cm = confusion_matrix(yte, fitted[n].predict(sets["test"][0])); ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            f = cm[i, j] / cm[i].sum(); ax.text(j, i, f"{cm[i, j]:,}\n({f:.1%})", ha="center", va="center", color="white" if f > .5 else INK, fontsize=9)
    ax.set_xticks([0, 1], ["Real", "Fake"]); ax.set_yticks([0, 1], ["Real", "Fake"]); ax.set_xlabel("Predicted"); ax.set_title(n, fontsize=10, loc="left"); ax.grid(False)
fig.tight_layout(); save(fig, "fig8_confusion_matrices.png")

lr = fitted["Logistic Regression"]; feats = np.array(vec.get_feature_names_out()); coef = lr.coef_[0]; o = np.argsort(coef)
top_f = [(feats[i], coef[i]) for i in o[::-1] if feats[i] not in HIDE][:15]; top_r = [(feats[i], -coef[i]) for i in o if feats[i] not in HIDE][:15]
display(HTML(bar_table(top_f, FAKE, "LR: pushes towards FAKE") + bar_table(top_r, REAL, "LR: pushes towards REAL")))
print("Many strong features are publisher names, month names and agency timestamps → tested in Part 4.")
""")

# ----------------------------------------------------------------------------------------- PART 4
md(r"""
## Part 4 — Reliability: shortcut tests
Does the model rely on **where/when** an article was published instead of its content? We retrain Logistic
Regression (B) on the headline only / content only and (C, D) after masking publisher names, slash-joined agency
bylines such as `(ঢাকাটাইমস/২১সেপ্টেম্বর/প্রতিনিধি/এলএ)`, reporter initials, dates and numbers.
""")
code(r"""
BN = "\u0980-\u09E5\u09F0-\u09FF"
SOURCE_NAMES = ["মতিকণ্ঠ", "মতিকন্ঠ", "মতিবেদক", "মতিচুর", "ঢাকাটাইমস", "বাসস", "বিডিনিউজ", "জাগোনিউজ", "রাইজিংবিডি", "আরটিএনএন",
                "বাংলানিউজ", "বাংলাট্রিবিউন", "ইউএনবি", "ইত্তেফাক", "বিডিলাইভ", "স্বাধীনবাংলা", "বিডি লাইভ"]
REPORTER_TAGS = ["জেআইএম", "এএইচ", "এইচকে", "আরআইপি", "এমএএস", "এমআরএম", "এসআর", "এমএস", "এমএইচ", "এএস", "আরএস"]
DATE_WORDS = ["জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর", "অক্টোবর", "নভেম্বর", "ডিসেম্বর",
              "শনিবার", "রবিবার", "রোববার", "সোমবার", "মঙ্গলবার", "বুধবার", "বৃহস্পতিবার", "শুক্রবার", "ঘণ্টা", "সময়"]
NFC = lambda L: [unicodedata.normalize("NFC", w) for w in L]
BYLINE_RE = re.compile(r"\(?[\u0980-\u09FF0-9A-Za-z.]+(?:\s?/\s?[\u0980-\u09FF0-9A-Za-z.]+)+\)?")
SOURCE_RE = re.compile("(?<![" + BN + "])(?:" + "|".join(map(re.escape, NFC(SOURCE_NAMES))) + ")[" + BN + "]*"
                       "|(?<![" + BN + "])(?:" + "|".join(map(re.escape, NFC(REPORTER_TAGS))) + ")(?![" + BN + "])")
DATE_RE = re.compile("(?<![" + BN + "])(?:" + "|".join(map(re.escape, NFC(DATE_WORDS))) + ")(?![" + BN + "])|[\u09E6-\u09EF0-9]+")
ex = "মাল। (ঢাকাটাইমস/২১সেপ্টেম্বর/প্রতিনিধি/এলএ) গত রবিবার ঢাকাটাইমসকে বলেন"
print("masking example:", ex, "→", DATE_RE.sub("_", SOURCE_RE.sub("_", BYLINE_RE.sub("_", ex))))

def retrain(exp, texts):
    v = vectorizer(); Xa = v.fit_transform(texts["train"])
    run("Logistic Regression", LR_(), Xa, {"val": (v.transform(texts["val"]), yva), "test": (v.transform(texts["test"]), yte)}, exp)
for part in ["headline", "content"]:
    retrain(f"B_{part}_only", {s: splits[s][part].fillna("") for s in splits})
mask1 = {s: splits[s].text.map(lambda t: SOURCE_RE.sub(" ", BYLINE_RE.sub(" ", t))) for s in splits}
retrain("C_source_cues_masked", mask1)
retrain("D_source_and_date_masked", {s: mask1[s].map(lambda t: DATE_RE.sub(" ", t)) for s in splits})
has_cue = splits["train"].text.str.contains(SOURCE_RE) | splits["train"].text.str.contains(BYLINE_RE)
print(f"Articles containing a source/byline cue: {has_cue.mean():.1%} (Real {has_cue[splits['train'].label.values == 0].mean():.1%}, Fake {has_cue[splits['train'].label.values == 1].mean():.1%})")
res = pd.DataFrame(rows)
T = res[(res.model == "Logistic Regression") & (res.split == "test")].set_index("experiment")
labels = {"A_full_text": "Headline + content", "B_headline_only": "Headline only", "B_content_only": "Content only",
          "C_source_cues_masked": "Sources + bylines masked", "D_source_and_date_masked": "Sources + bylines + dates masked"}
shortcut = T.loc[list(labels), ["macro_f1", "recall_fake", "roc_auc"]].rename(index=labels).round(4); display(shortcut)
fig, ax = plt.subplots(figsize=(7.5, 3.2)); v_ = shortcut.macro_f1.values
bars = ax.barh(list(shortcut.index)[::-1], v_[::-1], color=[REAL, REAL, NEUTRAL, NEUTRAL, NEUTRAL], height=.55)
for b in bars: ax.text(b.get_width(), b.get_y() + b.get_height()/2, f" {b.get_width():.3f}", va="center", fontsize=9)
ax.set_xlim(0, 1.1); ax.set_xlabel("Test macro-F1 (Logistic Regression)"); ax.grid(axis="y", visible=False)
ax.set_title("What does the model rely on?", loc="left"); save(fig, "fig10_shortcut_test.png")
res.to_csv(f"{RES_DIR}/baseline_results.csv", index=False); res.to_csv(f"{DATA_DIR}/baseline_results.csv", index=False)
""")

# ----------------------------------------------------------------------------------------- PART 5
md("## Part 5 — Data-quality findings")
code(r"""
# (a) Fake articles stored with their function words stripped
STOP = set(NFC(["ও", "এবং", "করে", "হয়", "এই", "থেকে", "একটি", "তার", "এর", "না", "করা", "হয়েছে", "জন্য", "সঙ্গে", "সাথে", "বলে", "যে", "তিনি", "কিন্তু", "করেন"]))
stop_rate = lambda t: (lambda w: sum(x in STOP for x in w) / max(len(w), 1))(BN_WORD.findall(str(t)))
full["stop_rate"] = full.content.map(stop_rate)
full["group"] = np.where(full.label == 0, "Real", "Fake sub-type " + full.fake_subtype.astype(int).astype(str))
display(full.groupby("group").stop_rate.agg(articles="size", mean_function_word_rate="mean",
        pct_almost_none=lambda s: round(100 * (s < .01).mean(), 1)).round(4))
te = splits["test"].copy(); te["pred"] = lr.predict(sets["test"][0]); te["stripped"] = te.content.map(stop_rate) < .01
display(pd.DataFrame({nm: {"articles": len(x_), "macro_f1": round(f1_score(x_.label, x_.pred, average="macro"), 4), "recall_fake": round(recall_score(x_.label, x_.pred), 4)}
                      for nm, x_ in [("all test", te), ("natural text only", te[~te.stripped]), ("stripped only", te[te.stripped])]}).T)
""")
code(r"""
# (b) Debunk / fact-check wording inside the Fake class, (c) regional cue
DEBUNK = re.compile("|".join(NFC(["ভিত্তিহীন", "গুজব", "সত্যতা পাওয়া যায়নি", "সত্যতা পাওয়া যায় নি", "ভুয়া খবর", "ভুয়ো খবর", "ফ্যাক্টচেক"])))
NOAKHALI = unicodedata.normalize("NFC", "নোয়াখালী")
summary = pd.DataFrame({
    "contains debunk wording": full.groupby("label").apply(lambda d: (d.headline.fillna("") + d.content).str.contains(DEBUNK).mean()),
    "mentions Noakhali": full.groupby("label").apply(lambda d: (d.headline.fillna("") + d.content).str.contains(NOAKHALI).mean()),
}).rename(index={0: "Real", 1: "Fake"})
display((100 * summary).round(2).astype(str) + " %")
nk = [(f, c) for f, c in zip(feats, coef) if f.startswith(NOAKHALI)]
display(HTML(bar_table(sorted(nk, key=lambda kv: -kv[1])[:6], FAKE, "LR weight of 'Noakhali' features (positive = Fake)")))
print("Debunking articles (which report that a rumour is false) are labelled Fake, and a district name acts as a fake-news cue.")
""")

# ----------------------------------------------------------------------------------------- PART 6
md(r"""
## Part 6 — Word-level explanations (Phase-I explainability)
For a linear model the explanation is exact: each word's contribution = its TF-IDF value × the model weight.
Orange words push towards **Fake**, blue words towards **Real**. (Phase II replaces this with SHAP/LIME on BanglaBERT.)
""")
code(r"""
TOKEN_RE = re.compile(TOKEN_PATTERN)
def explain_html(text, title):
    X = vec.transform([text]); p = lr.predict_proba(X)[0, 1]
    contrib = {feats[j]: float(X[0, j] * coef[j]) for j in X.indices}; ws = {}
    for f_, c_ in contrib.items():
        parts = f_.split(" ")
        for w_ in parts: ws[w_] = ws.get(w_, 0) + c_ / len(parts)
    sc = max(map(abs, ws.values())) or 1; out, last = [], 0
    for m_ in TOKEN_RE.finditer(text):
        out.append(html.escape(text[last:m_.start()])); s_ = ws.get(m_.group(0), 0); a = min(1, abs(s_) / sc) * .85
        rgb = "244,114,48" if s_ > 0 else "37,125,224"
        out.append(f"<span style='background:rgba({rgb},{a:.2f});border-radius:3px;padding:0 2px'>{html.escape(m_.group(0))}</span>" if a > .06 else html.escape(m_.group(0)))
        last = m_.end()
    out.append(html.escape(text[last:])); verdict = "FAKE" if p >= .5 else "REAL"; col = FAKE if p >= .5 else REAL
    top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:8]
    return (f"<div style='border:1px solid #ccc;border-radius:8px;padding:12px;margin:8px 0'><b>{title}</b> — verdict "
            f"<b style='color:{col}'>{verdict}</b> (P(fake) = {p:.1%})<br><small>top words: "
            + ", ".join(f"<span style='{BN_STYLE}'>{html.escape(w_)}</span> ({c_:+.2f})" for w_, c_ in top)
            + f"</small><div style='{BN_STYLE};line-height:2;margin-top:8px'>{''.join(out)}</div></div>")
test_df = splits["test"]
examples = [("Fake example (viral hoax)", "টয়লেটের দরজা মনে করে"), ("Real example (local election)", "ভূঞাপুরের অলোয়া")]
for title, h in examples:
    hit = test_df[test_df.headline.fillna("").str.contains(unicodedata.normalize("NFC", h), regex=False)]
    row = hit.iloc[0] if len(hit) else test_df[test_df.label == (1 if "Fake" in title else 0)].iloc[0]
    display(HTML(explain_html(row.text, f"{title} · dataset label: {'Fake' if row.label else 'Real'}")))
""")

# ----------------------------------------------------------------------------------------- PART 7
md(r"""
## Part 7 — BanglaBERT
First, how long are the articles in BanglaBERT tokens (runs on CPU)? Then fine-tuning, evaluation, calibration and
the shortcut test — these run **only when a GPU is available** (Colab: Runtime → Change runtime type → T4 GPU).
""")
code(r"""
from transformers import AutoTokenizer
try:
    from normalizer import normalize
except ImportError:
    normalize = lambda t: unicodedata.normalize("NFKC", t)
tokenizer = AutoTokenizer.from_pretrained("csebuetnlp/banglabert")
smp = splits["train"].sample(3000, random_state=SEED)
n_tok = np.array([len(tokenizer(normalize(t))["input_ids"]) for t in smp.text])
print(f"median {int(np.median(n_tok))} tokens | 90th percentile {int(np.percentile(n_tok, 90))} | "
      f"{(n_tok > 512).mean():.1%} longer than 512 | {(n_tok > 256).mean():.1%} longer than 256")
import torch
RUN_BANGLABERT = torch.cuda.is_available()
print("GPU available → BanglaBERT will be trained" if RUN_BANGLABERT else
      "No GPU → BanglaBERT cells below are skipped (switch to a T4 GPU runtime to run them).")
""")

# Re-use the tested BanglaBERT cells from build_colab_notebook.py, each guarded by RUN_BANGLABERT
spec = importlib.util.spec_from_file_location("bb", ROOT / "code" / "build_colab_notebook.py")
bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
started = False
for kind, src in bb.cells:
    if kind == "markdown" and src.startswith("## 2. Settings"):
        started = True
    if not started:
        continue
    if kind == "markdown":
        cells.append(("markdown", src.replace("## ", "### 7.", 1) if src.startswith("## ") else src))
        continue
    body = src
    if "IN_COLAB = " in body:      # settings cell: keep Drive paths consistent with Part 0
        body = body.replace('RUN_DIR  = f"{BASE}/banglabert_run"', 'RUN_DIR  = f"{BASE}/banglabert_run"')
    lines = body.split("\n")
    if lines and not lines[-1].startswith((" ", "\t")) and re.match(r"^[A-Za-z_][\w\.\[\]\"', ]*$", lines[-1].strip()) \
            and "=" not in lines[-1]:
        lines[-1] = f"display({lines[-1].strip()})"
    guarded = "if RUN_BANGLABERT:\n" + textwrap.indent("\n".join(lines), "    ")
    cells.append(("code", guarded + "\nelse:\n    print('skipped (no GPU)')"))

md(r"""
## Summary of Phase-I findings
* **Data:** 60,544 → 55,398 articles after removing empty, non-Bangla, contradictory and duplicate articles; the
  provided split leaked 660 identical articles between train and test, so a new leakage-free split was made.
* **Baselines:** TF-IDF + Logistic Regression is best (≈94.7% accuracy, macro-F1 ≈0.899, ROC-AUC ≈0.962).
* **Reliability:** masking publisher names, bylines and dates costs only ≈0.01 macro-F1; on natural-text articles
  macro-F1 is ≈0.886; debunking articles are labelled Fake and a district name acts as a fake cue.
* **BanglaBERT:** results appear in Part 7 when run on a GPU.
""")



def to_nb(cells):
    out = []
    for kind, src in cells:
        lines = src.split("\n")
        c = {"cell_type": kind, "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        out.append(c)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(to_nb(cells), ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT, "-", len(cells), "cells")
