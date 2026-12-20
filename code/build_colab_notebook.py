"""
Builds notebooks/04_banglabert_colab.ipynb (Step 4 - fine-tune BanglaBERT on Google Colab).

Run:  .venv/Scripts/python code/build_colab_notebook.py
The notebook can be smoke-tested locally with code/smoke_test_notebook.py (tiny CPU run).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "04_banglabert_colab.ipynb"

cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

md(r"""
# Step 4 — Fine-tuning BanglaBERT for Bangla Fake News Detection
**Project:** Reliable and Explainable Deep Learning for Bangla Fake News Detection (FYDP Phase-I)

This notebook fine-tunes **BanglaBERT** (`csebuetnlp/banglabert`) on the cleaned, leakage-free
BanFakeNews-2.0 split from Steps 1–3 and evaluates it exactly like the TF-IDF baselines
(same test set, same metrics), plus two reliability checks:
**calibration** (are the confidence scores trustworthy?) and the **shortcut test**
(does performance survive when news-source names, bylines and dates are masked?).

### Before you run
1. **Runtime → Change runtime type → T4 GPU** (free tier is enough).
2. In Google Drive create the folder **`MyDrive/BanglaFake/data/`** and upload these 4 files from
   `D:\BanglaFake\data\colab\`: `train.csv.gz`, `val.csv.gz`, `test.csv.gz`, `baseline_results.csv`.
3. **Runtime → Run all.** Allow Drive access when asked.

Training (3 epochs, max length 512) takes roughly **1.5–2.5 hours on a T4**. Checkpoints are saved to
Drive after every epoch — if Colab disconnects, just *Run all* again and it resumes.
At the end a `banglabert_results.zip` is downloaded: unzip it into `D:\BanglaFake\results\`.
""")

md("## 1. Check the GPU and install packages")
code(r"""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q datasets accelerate git+https://github.com/csebuetnlp/normalizer
""")

md("## 2. Settings")
code(r"""
import os, sys, json, re, time, unicodedata
IN_COLAB = "google.colab" in sys.modules
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny local test run, ignore on Colab

MODEL_NAME   = "csebuetnlp/banglabert"
MAX_LEN      = 512      # BanglaBERT's maximum; use 256 to train ~2x faster
EPOCHS       = 3
LR           = 2e-5
BATCH        = 16       # lower to 8 if you get "CUDA out of memory"
GRAD_ACCUM   = 1        # set to 2 if you lower BATCH to 8
WEIGHT_DECAY = 0.01
WARMUP_FRAC  = 0.1
SEED         = 42
TRAIN_SUBSET = None     # e.g. 10000 for a quick trial run

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/BanglaFake"
else:
    BASE = os.environ.get("BANGLAFAKE_BASE", ".")
DATA_DIR = f"{BASE}/data"
RUN_DIR  = f"{BASE}/banglabert_run"
RES_DIR  = f"{RUN_DIR}/results"
FIG_DIR  = f"{RES_DIR}/figures"
os.makedirs(FIG_DIR, exist_ok=True)

if SMOKE_TEST:
    MAX_LEN, EPOCHS, BATCH, TRAIN_SUBSET = 64, 1, 8, 64
print("Data:", DATA_DIR, "| Output:", RUN_DIR)
""")

md("## 3. Load the data and normalise the text\nBanglaBERT was pre-trained on text passed through its own `normalizer`, so we apply the same normaliser.")
code(r"""
import numpy as np, pandas as pd, torch
from transformers import set_seed
set_seed(SEED)

try:
    from normalizer import normalize            # official BanglaBERT normaliser
except ImportError:
    print("WARNING: normalizer not installed, falling back to Unicode NFKC")
    normalize = lambda t: unicodedata.normalize("NFKC", t)

def load(split):
    d = pd.read_csv(f"{DATA_DIR}/{split}.csv.gz")
    d["headline"] = d["headline"].fillna("")
    d["raw_text"] = d["headline"] + " । " + d["content"].fillna("")
    return d

df = {s: load(s) for s in ["train", "val", "test"]}
if TRAIN_SUBSET:
    df["train"] = df["train"].sample(TRAIN_SUBSET, random_state=SEED)
if SMOKE_TEST:
    df["val"], df["test"] = df["val"].head(32), df["test"].head(32)

for s in df:
    df[s]["text"] = [normalize(t) for t in df[s]["raw_text"]]
    print(f"{s:5s} {len(df[s]):6,d} articles | fake {df[s].label.mean():.1%}")
""")

md("## 4. How long are the articles in BanglaBERT tokens?\nBERT-style models read at most 512 tokens; anything longer is cut off.")
code(r"""
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

REAL, FAKE, INK2, GRID = "#257de0", "#f47230", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "legend.frameon": False})

sample = df["train"].sample(min(3000, len(df["train"])), random_state=SEED)
n_tok = np.array([len(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in sample["text"]])
token_stats = {"median_tokens": int(np.median(n_tok)), "p90_tokens": int(np.percentile(n_tok, 90)),
               "pct_over_512": round(100 * float((n_tok > 512).mean()), 1),
               "pct_over_256": round(100 * float((n_tok > 256).mean()), 1)}
print(token_stats)

fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.hist(np.clip(n_tok, 0, 2000), bins=60, color=REAL)
ax.axvline(512, color="#191919", linestyle="--", linewidth=1)
ax.text(520, ax.get_ylim()[1] * 0.9, f"512-token limit\n{token_stats['pct_over_512']}% of articles are longer",
        fontsize=9, color=INK2, va="top")
ax.set_xlabel("BanglaBERT tokens per article (clipped at 2,000)"); ax.set_ylabel("Articles")
ax.set_title(f"Article length in BanglaBERT tokens ({len(sample):,}-article sample)", loc="left", fontweight="bold")
fig.savefig(f"{FIG_DIR}/fig11_token_lengths.png"); plt.show()
""")

md("## 5. Tokenise")
code(r"""
from datasets import Dataset
from transformers import DataCollatorWithPadding

def to_ds(d):
    ds = Dataset.from_pandas(d[["text", "label"]].reset_index(drop=True))
    ds = ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN), batched=True,
                remove_columns=["text"])
    return ds.rename_column("label", "labels")

ds = {s: to_ds(df[s]) for s in df}
collator = DataCollatorWithPadding(tokenizer)
print(ds["train"])
""")

md("## 6. Model, class-weighted loss and metrics\nOnly ~16% of articles are fake, so the loss gives fake articles more weight (same idea as `class_weight='balanced'` in the baselines).")
code(r"""
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

counts = np.bincount(df["train"]["label"], minlength=2)
CLASS_WEIGHTS = torch.tensor(len(df["train"]) / (2 * counts), dtype=torch.float)
print("class weights (Real, Fake):", CLASS_WEIGHTS.tolist())

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label={0: "Real", 1: "Fake"}, label2id={"Real": 0, "Fake": 1})

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels,
                                                 weight=CLASS_WEIGHTS.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss

def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def all_metrics(y, prob_fake, threshold=0.5):
    pred = (prob_fake >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision_fake": precision_score(y, pred, zero_division=0),
            "recall_fake": recall_score(y, pred), "f1_fake": f1_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "roc_auc": roc_auc_score(y, prob_fake) if len(set(y)) > 1 else float("nan")}

def compute_metrics(p):
    return all_metrics(p.label_ids, softmax(p.predictions)[:, 1])

steps_per_epoch = int(np.ceil(len(ds["train"]) / (BATCH * GRAD_ACCUM)))
args = TrainingArguments(
    output_dir=f"{RUN_DIR}/checkpoints", eval_strategy="epoch", save_strategy="epoch",
    save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="macro_f1",
    greater_is_better=True, learning_rate=LR, num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH * 2,
    gradient_accumulation_steps=GRAD_ACCUM, weight_decay=WEIGHT_DECAY,
    warmup_steps=int(WARMUP_FRAC * steps_per_epoch * EPOCHS), lr_scheduler_type="linear",
    fp16=torch.cuda.is_available(), logging_steps=100, report_to="none", seed=SEED,
    dataloader_num_workers=2 if IN_COLAB else 0)

trainer = WeightedTrainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["val"],
                          data_collator=collator, compute_metrics=compute_metrics)
""")

md("## 7. Train\nResumes automatically from the last checkpoint on Drive if the session was interrupted.")
code(r"""
last = get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None
print("Resuming from", last) if last else print("Starting fresh")
t0 = time.time()
trainer.train(resume_from_checkpoint=last)
train_minutes = round((time.time() - t0) / 60, 1)

trainer.save_model(f"{RUN_DIR}/best_model"); tokenizer.save_pretrained(f"{RUN_DIR}/best_model")
history = pd.DataFrame([h for h in trainer.state.log_history if "eval_macro_f1" in h])
history.to_csv(f"{RES_DIR}/training_history.csv", index=False)
print(f"Training time: {train_minutes} min"); history[["epoch", "eval_loss", "eval_macro_f1", "eval_f1_fake"]]
""")

md("## 8. Evaluate on the held-out test set")
code(r"""
pred_val  = trainer.predict(ds["val"]);  logits_val  = pred_val.predictions
pred_test = trainer.predict(ds["test"]); logits_test = pred_test.predictions
y_val, y_test = df["val"]["label"].values, df["test"]["label"].values
prob_test = softmax(logits_test)[:, 1]
test_m = all_metrics(y_test, prob_test)
print(json.dumps({k: round(v, 4) for k, v in test_m.items()}, indent=2))

# confusion matrix
cm = confusion_matrix(y_test, (prob_test >= 0.5).astype(int))
fig, ax = plt.subplots(figsize=(3.6, 3.2))
ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1); ax.grid(False)
for i in range(2):
    for j in range(2):
        f = cm[i, j] / cm[i].sum()
        ax.text(j, i, f"{cm[i, j]:,}\n({f:.1%})", ha="center", va="center", color="white" if f > .5 else "#191919")
ax.set_xticks([0, 1], ["Real", "Fake"]); ax.set_yticks([0, 1], ["Real", "Fake"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("BanglaBERT — test confusion matrix", loc="left", fontweight="bold", fontsize=10)
fig.savefig(f"{FIG_DIR}/fig12_banglabert_confusion.png"); plt.show()

# comparison with the TF-IDF baselines from Step 3
base = pd.read_csv(f"{DATA_DIR}/baseline_results.csv")
base = base[(base.experiment == "A_full_text") & (base.split == "test")].set_index("model")
cols = ["accuracy", "precision_fake", "recall_fake", "f1_fake", "macro_f1", "roc_auc"]
comparison = pd.concat([base[cols], pd.DataFrame([test_m], index=["BanglaBERT"])[cols]])
comparison.round(4).to_csv(f"{RES_DIR}/model_comparison.csv")
display(comparison.round(4)) if IN_COLAB else print(comparison.round(4))

order = comparison["macro_f1"].sort_values().index
fig, ax = plt.subplots(figsize=(7, 3))
bars = ax.barh(order, comparison.loc[order, "macro_f1"],
               color=[REAL if m == "BanglaBERT" else "#9aa5b1" for m in order], height=0.55)
for b in bars:
    ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {b.get_width():.3f}", va="center", fontsize=9)
ax.set_xlim(0, 1.08); ax.set_xlabel("Test macro-F1"); ax.grid(axis="y", visible=False)
ax.set_title("BanglaBERT vs TF-IDF baselines (same test set)", loc="left", fontweight="bold")
fig.savefig(f"{FIG_DIR}/fig13_banglabert_vs_baselines.png"); plt.show()
""")

md("## 9. Reliability check 1 — calibration\nWhen the model says *90% fake*, is it right about 90% of the time? We measure the **Expected Calibration Error (ECE)** and fix over-confidence with **temperature scaling** fitted on the validation set.")
code(r"""
def ece(y, prob_fake, bins=15):
    conf = np.maximum(prob_fake, 1 - prob_fake); pred = (prob_fake >= 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins + 1); e = 0.0; rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.sum():
            acc = (pred[m] == y[m]).mean(); e += m.mean() * abs(acc - conf[m].mean())
            rows.append((conf[m].mean(), acc, m.sum()))
    return e, rows

# temperature scaling: find T > 0 that minimises validation log-loss
lv = torch.tensor(logits_val, dtype=torch.float); yv = torch.tensor(y_val)
log_t = torch.zeros(1, requires_grad=True)
opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
def closure():
    opt.zero_grad(); loss = torch.nn.functional.cross_entropy(lv / log_t.exp(), yv); loss.backward(); return loss
opt.step(closure)
T = float(np.clip(log_t.exp().item(), 0.05, 20.0))   # keep T in a sensible range
prob_test_cal = softmax(logits_test / T)[:, 1]

ece_before, rows_b = ece(y_test, prob_test)
ece_after,  rows_a = ece(y_test, prob_test_cal)
calib = {"temperature": round(T, 3), "ece_before": round(float(ece_before), 4), "ece_after": round(float(ece_after), 4)}
print(calib)

fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0.5, 1], [0.5, 1], "--", color="#9aa5b1", linewidth=1, label="Perfect calibration")
for rows, col, lab in [(rows_b, FAKE, f"Before (ECE {ece_before:.3f})"), (rows_a, REAL, f"After T={T:.2f} (ECE {ece_after:.3f})")]:
    if rows:
        c, a, _ = zip(*rows); ax.plot(c, a, "-o", color=col, linewidth=2, markersize=6, label=lab)
ax.set_xlabel("Model confidence"); ax.set_ylabel("Actual accuracy"); ax.legend(loc="lower right", fontsize=8)
ax.set_title("Reliability diagram (test set)", loc="left", fontweight="bold")
fig.savefig(f"{FIG_DIR}/fig14_calibration.png"); plt.show()
""")

md("## 10. Reliability check 2 — shortcut test\nSame masking as Step 3: news-source names, slash-joined agency bylines (e.g. `(ঢাকাটাইমস/২১সেপ্টেম্বর/প্রতিনিধি/এলএ)`), reporter initials, dates and numbers are removed from the **test** articles. If BanglaBERT relied on *where/when* an article came from, its score would collapse.")
code(r"""
BN = "\u0980-\u09E5\u09F0-\u09FF"
SOURCE_NAMES = ["মতিকণ্ঠ", "মতিকন্ঠ", "মতিবেদক", "মতিচুর", "ঢাকাটাইমস", "বাসস", "বিডিনিউজ", "জাগোনিউজ",
                "রাইজিংবিডি", "আরটিএনএন", "বাংলানিউজ", "বাংলাট্রিবিউন", "ইউএনবি", "ইত্তেফাক", "বিডিলাইভ",
                "স্বাধীনবাংলা", "বিডি লাইভ"]
REPORTER_TAGS = ["জেআইএম", "এএইচ", "এইচকে", "আরআইপি", "এমএএস", "এমআরএম", "এসআর", "এমএস", "এমএইচ", "এএস", "আরএস"]
DATE_WORDS = ["জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর", "অক্টোবর",
              "নভেম্বর", "ডিসেম্বর", "শনিবার", "রবিবার", "রোববার", "সোমবার", "মঙ্গলবার", "বুধবার",
              "বৃহস্পতিবার", "শুক্রবার", "ঘণ্টা", "সময়"]
BYLINE_RE = re.compile(r"\(?[\u0980-\u09FF0-9A-Za-z.]+(?:\s?/\s?[\u0980-\u09FF0-9A-Za-z.]+)+\)?")
SOURCE_RE = re.compile("(?<![" + BN + "])(?:" + "|".join(map(re.escape, SOURCE_NAMES)) + ")[" + BN + "]*"
                       "|(?<![" + BN + "])(?:" + "|".join(map(re.escape, REPORTER_TAGS)) + ")(?![" + BN + "])")
DATE_RE = re.compile("(?<![" + BN + "])(?:" + "|".join(map(re.escape, DATE_WORDS)) + ")(?![" + BN + "])"
                     "|[\u09E6-\u09EF0-9]+")
mask = lambda t: DATE_RE.sub(" ", SOURCE_RE.sub(" ", BYLINE_RE.sub(" ", t)))

masked = df["test"].copy()
masked["text"] = [normalize(mask(t)) for t in masked["raw_text"]]
prob_masked = softmax(trainer.predict(to_ds(masked)).predictions)[:, 1]
masked_m = all_metrics(y_test, prob_masked)
shortcut = {"macro_f1_original": round(test_m["macro_f1"], 4), "macro_f1_masked": round(masked_m["macro_f1"], 4),
            "drop": round(test_m["macro_f1"] - masked_m["macro_f1"], 4)}
print(shortcut)
""")

md("## 11. Save predictions, errors and a results summary")
code(r"""
out = df["test"][["headline", "label", "fake_subtype"]].copy()
out["prob_fake"] = prob_test; out["prob_fake_calibrated"] = prob_test_cal
out["prob_fake_masked"] = prob_masked; out["pred"] = (prob_test >= 0.5).astype(int)
out.to_csv(f"{RES_DIR}/banglabert_test_predictions.csv", index=False, encoding="utf-8-sig")

errors = out[out.pred != out.label].assign(conf=lambda d: np.abs(d.prob_fake - 0.5))
errors.sort_values("conf", ascending=False).head(30).to_csv(
    f"{RES_DIR}/banglabert_most_confident_errors.csv", index=False, encoding="utf-8-sig")
per_subtype = out[out.label == 1].groupby("fake_subtype").apply(lambda d: (d.pred == 1).mean()).round(4).to_dict()

summary = {"model": MODEL_NAME, "max_len": MAX_LEN, "epochs": EPOCHS, "lr": LR, "batch": BATCH * GRAD_ACCUM,
           "train_articles": len(df["train"]), "train_minutes": train_minutes,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "token_stats": token_stats, "test_metrics": {k: round(v, 4) for k, v in test_m.items()},
           "test_metrics_masked": {k: round(v, 4) for k, v in masked_m.items()}, "shortcut_test": shortcut,
           "calibration": calib, "recall_by_fake_subtype": {int(k): v for k, v in per_subtype.items()},
           "best_checkpoint": trainer.state.best_model_checkpoint, "smoke_test": SMOKE_TEST}
with open(f"{RES_DIR}/banglabert_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
""")

md("## 12. Download the results\nUnzip `banglabert_results.zip` into `D:\\BanglaFake\\results\\`. The trained model itself stays on Drive in `MyDrive/BanglaFake/banglabert_run/best_model` (~420 MB) — Step 5 (SHAP/LIME) loads it from there.")
code(r"""
import shutil
zip_path = shutil.make_archive(f"{RUN_DIR}/banglabert_results", "zip", RES_DIR)
print("Saved", zip_path)
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
""")


def to_nb(cells):
    nb_cells = []
    for kind, src in cells:
        lines = src.split("\n")
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        c = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        nb_cells.append(c)
    return {"cells": nb_cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(to_nb(cells), ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT, "-", len(cells), "cells")
