"""
Step 4b - analyse the BanglaBERT results returned from Colab (banglabert_results/).

1. Like-for-like shortcut test. In Colab, BanglaBERT was trained on normal text and tested on
   MASKED test articles (no retraining). Step 3 retrained LR on masked text, so the two numbers
   are not comparable. Here LR is trained on normal text and tested on the same masked test set.
2. Where does the masked drop come from? Articles with vs without source/byline cues;
   real articles that flip to "fake" after masking.
3. BanglaBERT on natural text vs stopword-stripped articles (data artifact found in Step 2/3).

Output: results/banglabert_analysis.json
"""
import importlib.util
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
BB = ROOT / "banglabert_results"
spec = importlib.util.spec_from_file_location("bl", ROOT / "code" / "03_baselines.py")
bl = importlib.util.module_from_spec(spec); spec.loader.exec_module(bl)

d = bl.load()
te = d["test"].reset_index(drop=True)
pred = pd.read_csv(BB / "banglabert_test_predictions.csv", encoding="utf-8-sig")
assert len(pred) == len(te) and (pred.label.values == te.label.values).all()
assert (pred.headline.fillna("").values == te.headline.values).mean() > 0.99
y = te.label.values


def m(yt, p):
    return {"articles": int(len(yt)), "fake": int(yt.sum()),
            "macro_f1": round(f1_score(yt, p, average="macro"), 4),
            "precision_fake": round(precision_score(yt, p, zero_division=0), 4),
            "recall_fake": round(recall_score(yt, p, zero_division=0), 4)}


mask = lambda t: bl.DATE_RE.sub(" ", bl.SOURCE_RE.sub(" ", bl.BYLINE_RE.sub(" ", t)))
mask_src = lambda t: bl.SOURCE_RE.sub(" ", bl.BYLINE_RE.sub(" ", t))

# ---- 1. LR trained on normal text, tested on masked test text ----
vec = bl.vectorizer()
Xtr = vec.fit_transform(d["train"].text)
lr = LogisticRegression(C=10, class_weight="balanced", max_iter=2000, solver="liblinear").fit(Xtr, d["train"].label)
lr_orig = lr.predict(vec.transform(te.text))
lr_mask = lr.predict(vec.transform(te.text.map(mask)))
lr_mask_src = lr.predict(vec.transform(te.text.map(mask_src)))

bb_orig = (pred.prob_fake.values >= 0.5).astype(int)
bb_mask = (pred.prob_fake_masked.values >= 0.5).astype(int)

like_for_like = {
    "LR original": m(y, lr_orig),
    "LR masked test only (sources+bylines+dates)": m(y, lr_mask),
    "LR masked test only (sources+bylines, no dates)": m(y, lr_mask_src),
    "BanglaBERT original": m(y, bb_orig),
    "BanglaBERT masked test only (sources+bylines+dates)": m(y, bb_mask),
}

# ---- 2. where the drop comes from ----
has_cue = (te.text.map(mask_src) != te.text).values
n_digits = te.text.str.count(r"[০-৯0-9]").values
flip_real = (y == 0) & (bb_orig == 0) & (bb_mask == 1)
breakdown = {
    "articles_with_source_or_byline_cue_pct": round(100 * has_cue.mean(), 1),
    "BanglaBERT original | with cue": m(y[has_cue], bb_orig[has_cue]),
    "BanglaBERT masked | with cue": m(y[has_cue], bb_mask[has_cue]),
    "BanglaBERT original | no cue": m(y[~has_cue], bb_orig[~has_cue]),
    "BanglaBERT masked | no cue (only dates/numbers removed)": m(y[~has_cue], bb_mask[~has_cue]),
    "real_articles_flipped_to_fake": int(flip_real.sum()),
    "real_articles_total": int((y == 0).sum()),
    "flipped_real_with_source_cue_pct": round(100 * has_cue[flip_real].mean(), 1),
    "median_digits_flipped_real": float(np.median(n_digits[flip_real])),
    "median_digits_all_real": float(np.median(n_digits[y == 0])),
}

# ---- 3. stopword-stripped vs natural text ----
STOP = {unicodedata.normalize("NFC", w) for w in ["ও", "এবং", "করে", "হয়", "এই", "থেকে", "একটি", "তার", "এর", "না",
        "করা", "হয়েছে", "জন্য", "সঙ্গে", "সাথে", "বলে", "যে", "তিনি", "কিন্তু", "করেন"]}
BN_WORD = re.compile(r"[ঀ-৥ৰ-৿]+")
stop_rate = lambda t: (lambda w: sum(x in STOP for x in w) / max(len(w), 1))(BN_WORD.findall(str(t)))
stripped = (te.content.map(stop_rate) < .01).values
artifact = {
    "BanglaBERT natural text only": m(y[~stripped], bb_orig[~stripped]),
    "BanglaBERT stripped only": m(y[stripped], bb_orig[stripped]),
    "LR natural text only": m(y[~stripped], lr_orig[~stripped]),
}

out = {"like_for_like_shortcut_test": like_for_like, "masked_drop_breakdown": breakdown,
       "stopword_artifact": artifact}
(ROOT / "results" / "banglabert_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=2, ensure_ascii=False))
