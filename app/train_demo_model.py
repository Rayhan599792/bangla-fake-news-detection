"""
Trains the Phase-I demo model for the Streamlit app (TF-IDF + Logistic Regression, the best
baseline from Step 3) and picks example articles from the held-out TEST set.

Run once:  .venv/Scripts/python app/train_demo_model.py
Outputs:   models/tfidf_lr.joblib, app/examples_candidates.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
TOKEN_PATTERN = r"[ঀ-৥ৰ-৿]{2,}"   # Bangla-aware (see Step 3)


def text_of(d):
    return d["headline"].fillna("") + " । " + d["content"].fillna("")


def main():
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    vec = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=3, max_df=0.9,
                          max_features=200_000, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform(text_of(tr))
    lr = LogisticRegression(C=10, class_weight="balanced", max_iter=2000, solver="liblinear").fit(X, tr.label)

    p = lr.predict_proba(vec.transform(text_of(te)))[:, 1]
    macro = f1_score(te.label, (p >= 0.5).astype(int), average="macro")
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "model": lr, "test_macro_f1": round(float(macro), 4),
                 "name": "TF-IDF + Logistic Regression"}, ROOT / "models" / "tfidf_lr.joblib", compress=3)
    print("saved models/tfidf_lr.joblib | test macro-F1", round(macro, 4))

    # example candidates: correctly classified, confident, medium length
    te = te.assign(prob_fake=p, n_words=te.content.str.split().str.len())
    ok = te[((te.label == 1) & (te.prob_fake > 0.85)) | ((te.label == 0) & (te.prob_fake < 0.15))]
    ok = ok[(ok.n_words.between(90, 220)) & (ok.headline.str.len() > 15)]
    cands = pd.concat([ok[ok.label == 1].sample(12, random_state=7), ok[ok.label == 0].sample(12, random_state=7)])
    out = [{"headline": r.headline, "content": r.content, "label": int(r.label), "prob_fake": round(float(r.prob_fake), 3)}
           for r in cands.itertuples()]
    (ROOT / "app" / "examples_candidates.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", len(out), "example candidates")


if __name__ == "__main__":
    main()
