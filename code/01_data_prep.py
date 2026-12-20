"""
Step 1 - Data preparation for Bangla Fake News Detection.

What this script does
  1. Loads BanFakeNews-2.0 (archive/) and the secondary Bengali-Fake-News dataset (archive (1)/).
  2. Audits both: size, labels, empty rows, duplicates, train/val/test leakage,
     overlap and label conflicts between the two datasets.
  3. Cleans Bangla text (Unicode NFC, URLs, e-mails, HTML, site tags, extra spaces)
     and drops articles that are mostly not written in Bangla (e.g. English).
  4. Converts the 4-class labels to binary:  3 -> Real (0),  0/1/2 -> Fake (1).
  5. Removes exact duplicates and texts that appear with conflicting labels.
  6. Creates a fresh, leakage-free, stratified 70/15/15 train/val/test split.

Outputs
  data/processed/train.csv, val.csv, test.csv
  results/data_audit.json
"""
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW1 = ROOT / "archive"
RAW2 = ROOT / "archive (1)" / "Bengali-Fake-News-Dataset 2" / "bengali_fake_news.csv"
OUT = ROOT / "data" / "processed"
RES = ROOT / "results"
SEED = 42

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
HTML_RE = re.compile(r"<[^>]+>|&[a-z]+;")
# site/brand tags appended to headlines, e.g. "... - Bengal Beats"
SITE_TAG_RE = re.compile(r"\s[-|]\s*[A-Za-z][A-Za-z .]{2,30}$")
REPEAT_PUNCT_RE = re.compile(r"([!?.*।])\1{1,}")
SPACE_RE = re.compile(r"\s+")
BANGLA_RE = re.compile(r"[ঀ-৿]")
LETTER_RE = re.compile(r"[ঀ-৿A-Za-z]")
MIN_BANGLA_RATIO = 0.5


def bangla_ratio(text: str) -> float:
    letters = len(LETTER_RE.findall(text))
    return len(BANGLA_RE.findall(text)) / letters if letters else 0.0


def clean(text: str, is_headline: bool = False) -> str:
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFC", text)
    t = t.replace("‌", "").replace("‍", "").replace("﻿", "")
    t = URL_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = HTML_RE.sub(" ", t)
    t = t.replace("***", " ")
    t = REPEAT_PUNCT_RE.sub(r"\1", t)
    t = SPACE_RE.sub(" ", t).strip()
    if is_headline:
        t = SITE_TAG_RE.sub("", t).strip()
    return t


def key(text: str) -> str:
    """Normalised key used for duplicate detection."""
    return SPACE_RE.sub(" ", str(text)).strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    audit = {}

    # ---------------- Load dataset 1 (BanFakeNews-2.0) ----------------
    parts = []
    for split in ["train", "val", "test"]:
        d = pd.read_csv(RAW1 / f"{split}_cleaned.csv", encoding="utf-8")
        d["orig_split"] = split
        parts.append(d)
    ds1 = pd.concat(parts, ignore_index=True)
    ds1 = ds1.rename(columns={"Headline": "headline", "Content": "content", "Label": "orig_label"})

    audit["ds1_raw"] = {
        "rows": int(len(ds1)),
        "rows_per_split": ds1["orig_split"].value_counts().to_dict(),
        "orig_label_counts": {int(k): int(v) for k, v in ds1["orig_label"].value_counts().sort_index().items()},
        "empty_content": int(ds1["content"].fillna("").str.strip().eq("").sum()),
    }

    # leakage between the provided splits (identical article body)
    ds1["_k"] = ds1["content"].map(key)
    sets = {s: set(ds1.loc[ds1.orig_split == s, "_k"]) for s in ["train", "val", "test"]}
    audit["ds1_provided_split_leakage"] = {
        "train_test_shared_articles": len(sets["train"] & sets["test"]),
        "train_val_shared_articles": len(sets["train"] & sets["val"]),
        "val_test_shared_articles": len(sets["val"] & sets["test"]),
    }
    audit["ds1_raw"]["duplicate_articles"] = int(ds1.duplicated("_k").sum())

    # ---------------- Load dataset 2 (audit only) ----------------
    ds2 = pd.read_csv(RAW2, encoding="utf-8")
    ds2["category"] = ds2["category"].str.strip()
    h2l = dict(zip(ds1["headline"].map(key), ds1["orig_label"]))
    ds2["ds1_label"] = ds2["headline"].map(key).map(h2l)
    ds2_bin = ds2["label"].map({1: 0, 0: 1})                      # ds2: 1 = real, 0 = fake
    ds1_bin = ds2["ds1_label"].map(lambda x: None if pd.isna(x) else (0 if x == 3 else 1))
    matched = ds2["ds1_label"].notna()
    audit["ds2"] = {
        "rows": int(len(ds2)),
        "label_counts (1=real,0=fake)": {int(k): int(v) for k, v in ds2["label"].value_counts().items()},
        "categories": ds2["category"].value_counts().to_dict(),
        "headlines_also_in_ds1": int(matched.sum()),
        "label_conflicts_with_ds1": int((ds2_bin[matched] != ds1_bin[matched]).sum()),
        "decision": "Not merged: almost entirely a re-labelled subset of BanFakeNews-2.0 with conflicting labels.",
    }

    # ---------------- Clean + binary labels ----------------
    df = ds1.copy()
    df["headline"] = df["headline"].map(lambda x: clean(x, is_headline=True))
    df["content"] = df["content"].map(clean)
    df = df[df["content"].str.len() > 0]
    df["label"] = (df["orig_label"] != 3).astype(int)          # 1 = Fake, 0 = Real
    df["fake_subtype"] = df["orig_label"].where(df["label"] == 1, -1)
    is_bangla = df["content"].map(bangla_ratio) >= MIN_BANGLA_RATIO
    n_non_bangla = int((~is_bangla).sum())
    non_bangla_by_label = {int(k): int(v) for k, v in df.loc[~is_bangla, "label"].value_counts().items()}
    df = df[is_bangla]

    # ---------------- Duplicates and label conflicts ----------------
    df["_k"] = df["content"].map(key)
    conflict_keys = df.groupby("_k")["label"].nunique()
    conflict_keys = set(conflict_keys[conflict_keys > 1].index)
    n_conflict_rows = int(df["_k"].isin(conflict_keys).sum())
    df = df[~df["_k"].isin(conflict_keys)]
    n_before = len(df)
    df = df.drop_duplicates("_k")
    audit["cleaning"] = {
        "removed_empty": int(audit["ds1_raw"]["empty_content"]),
        "removed_non_bangla": n_non_bangla,
        "removed_non_bangla_by_label (0=Real,1=Fake)": non_bangla_by_label,
        "removed_conflicting_label_rows": n_conflict_rows,
        "removed_duplicates": int(n_before - len(df)),
        "final_rows": int(len(df)),
        "final_label_counts (0=Real,1=Fake)": {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "fake_subtype_counts": {int(k): int(v) for k, v in df.loc[df.label == 1, "fake_subtype"].value_counts().sort_index().items()},
    }

    # ---------------- New stratified split 70/15/15 ----------------
    df = df[["headline", "content", "label", "fake_subtype", "orig_label"]].reset_index(drop=True)
    train, tmp = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(tmp, test_size=0.50, stratify=tmp["label"], random_state=SEED)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
    audit["new_split"] = {
        name: {"rows": int(len(p)), "fake": int(p.label.sum()), "real": int((p.label == 0).sum()),
               "fake_pct": round(100 * p.label.mean(), 2)}
        for name, p in [("train", train), ("val", val), ("test", test)]
    }
    k = lambda p: set(p["content"].map(key))
    audit["new_split"]["leakage_check"] = {
        "train_test": len(k(train) & k(test)), "train_val": len(k(train) & k(val)), "val_test": len(k(val) & k(test)),
    }

    (RES / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
