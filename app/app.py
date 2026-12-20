"""
Bangla Fake News Detector - Phase-I prototype (Streamlit).

Run:  .venv/Scripts/streamlit run app/app.py
Needs models/tfidf_lr.joblib (create it with: .venv/Scripts/python app/train_demo_model.py)

Phase I : TF-IDF + Logistic Regression, explained with exact per-word contributions
          (TF-IDF value x model weight).
Phase II: the same interface will run the fine-tuned BanglaBERT with SHAP / LIME explanations.
"""
import html
import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "tfidf_lr.joblib"
EXAMPLES = json.loads((ROOT / "app" / "examples.json").read_text(encoding="utf-8"))

TOKEN_RE = re.compile(r"[ঀ-৥ৰ-৿]{2,}")
BANGLA_RE = re.compile(r"[ঀ-৿]")
LETTER_RE = re.compile(r"[ঀ-৿A-Za-z]")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
FAKE_RGB, REAL_RGB = (244, 114, 48), (37, 125, 224)
MIN_WORDS = 15

st.set_page_config(page_title="Bangla Fake News Detector", page_icon="🔎", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1200px;}
  .verdict {border-radius: 10px; padding: 18px 22px; border: 2px solid; margin-bottom: 8px;}
  /* colours inherit from the active Streamlit theme so the page works in light AND dark mode */
  .verdict .lab {font-size: 13px; letter-spacing: .08em; text-transform: uppercase; opacity: .7;}
  .verdict .big {font-size: 34px; font-weight: 700; line-height: 1.2;}
  .verdict .sub {font-size: 15px;}
  .hl {line-height: 2.05; font-size: 17px; font-family: 'Nirmala UI', 'Noto Sans Bengali', sans-serif;
       border: 1px solid rgba(128,128,128,.35); border-radius: 8px; padding: 14px 16px;
       background: transparent; color: inherit;}
  .hl span.w {border-radius: 3px; padding: 1px 2px;}
  .bar-row {display: flex; align-items: center; gap: 8px; margin: 3px 0; font-size: 15px;}
  .bar-row .lbl {width: 150px; text-align: right; font-family: 'Nirmala UI', sans-serif; white-space: nowrap;
                 overflow: hidden; text-overflow: ellipsis;}
  .bar-row .bar {height: 14px; border-radius: 0 4px 4px 0;}
  .bar-row .val {font-size: 12px; opacity: .7;}
  .legend span {display: inline-block; padding: 1px 8px; border-radius: 3px; margin-right: 8px; font-size: 13px;}
  .muted {opacity: .7; font-size: 13px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def clean(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("‌", "").replace("‍", "")
    t = URL_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def bangla_ratio(text: str) -> float:
    letters = len(LETTER_RE.findall(text))
    return len(BANGLA_RE.findall(text)) / letters if letters else 0.0


def explain(bundle, text):
    """Exact explanation for a linear model: contribution = TF-IDF value x LR weight."""
    vec, lr = bundle["vectorizer"], bundle["model"]
    x = vec.transform([text])
    prob_fake = float(lr.predict_proba(x)[0, 1])
    names = vec.get_feature_names_out()
    coef = lr.coef_[0]
    idx = x.indices
    contrib = {names[j]: float(x[0, j] * coef[j]) for j in idx}
    # word-level score: unigram contribution + half of each bigram it belongs to
    word_score = {}
    for feat, c in contrib.items():
        parts = feat.split(" ")
        for p in parts:
            word_score[p] = word_score.get(p, 0.0) + c / len(parts)
    return prob_fake, contrib, word_score


def highlight_html(text, word_score):
    if not word_score:
        return html.escape(text)
    scale = max(abs(v) for v in word_score.values()) or 1.0
    out, last = [], 0
    for m in TOKEN_RE.finditer(text):
        out.append(html.escape(text[last:m.start()]))
        w = m.group(0)
        s = word_score.get(w.lower(), 0.0)
        a = min(1.0, abs(s) / scale) * 0.85
        if a < 0.06:
            out.append(html.escape(w))
        else:
            r, g, b = FAKE_RGB if s > 0 else REAL_RGB
            out.append(f'<span class="w" style="background: rgba({r},{g},{b},{a:.2f})" '
                       f'title="{s:+.3f}">{html.escape(w)}</span>')
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def bars_html(items, rgb, scale):
    rows = []
    for feat, c in items:
        width = max(2, int(220 * abs(c) / scale))
        rows.append(f'<div class="bar-row"><div class="lbl" title="{html.escape(feat)}">{html.escape(feat)}</div>'
                    f'<div class="bar" style="width:{width}px;background:rgb{rgb}"></div>'
                    f'<div class="val">{abs(c):.3f}</div></div>')
    return "".join(rows) or '<div class="muted">none</div>'


def load_example():
    name = st.session_state.example
    ex = next((e for e in EXAMPLES if e["name"] == name), None)
    st.session_state.headline = ex["headline"] if ex else ""
    st.session_state.content = ex["content"] if ex else ""
    st.session_state.pop("result", None)


# ---------------- Sidebar ----------------
bundle = load_model()
with st.sidebar:
    st.markdown("### About")
    st.write("Detects whether a Bangla news article is **fake or real** and shows **which words** "
             "pushed the decision.")
    st.markdown("### Model")
    st.markdown(f"**{bundle['name']}**  \nPhase-I prototype")
    c1, c2 = st.columns(2)
    c1.metric("Test accuracy", "94.7%")
    c2.metric("Macro-F1", f"{bundle['test_macro_f1']:.3f}")
    st.caption("Trained on 38,778 articles from a cleaned, leakage-free split of BanFakeNews-2.0; "
               "evaluated on 8,310 unseen articles.")
    st.markdown("### Coming in Phase II")
    st.caption("Fine-tuned **BanglaBERT** with **SHAP** and **LIME** explanations and calibrated confidence.")
    st.markdown("---")
    st.caption("⚠️ This is a research prototype. It learns patterns from past data and can be wrong — "
               "always verify important news with fact-checkers.")

# ---------------- Main ----------------
st.markdown("## 🔎 Bangla Fake News Detector")
st.markdown('<div class="muted">Reliable and Explainable Deep Learning for Bangla Fake News Detection · '
            'FYDP Phase-I prototype</div>', unsafe_allow_html=True)
st.write("")

st.selectbox("Start from an example article (from the unseen test set) or write your own",
             ["— Write my own —"] + [e["name"] for e in EXAMPLES], key="example", on_change=load_example)
st.text_input("Headline (শিরোনাম)", key="headline", placeholder="সংবাদের শিরোনাম লিখুন…")
st.text_area("News text (সংবাদ)", key="content", height=180, placeholder="সংবাদের মূল অংশ এখানে পেস্ট করুন…")

if st.button("Analyze", type="primary"):
    headline, content = clean(st.session_state.headline), clean(st.session_state.content)
    full = (headline + " । " + content).strip(" ।")
    n_words = len(TOKEN_RE.findall(full))
    if not content:
        st.error("Please enter the news text.")
    elif bangla_ratio(full) < 0.5:
        st.error("The text does not look like Bangla. This model only works on Bangla news.")
    elif n_words < MIN_WORDS:
        st.error(f"The text is too short ({n_words} Bangla words). Please enter at least {MIN_WORDS} words.")
    else:
        st.session_state.result = {"text": full, **dict(zip(["prob", "contrib", "words"], explain(bundle, full)))}

res = st.session_state.get("result")
if res:
    prob = res["prob"]
    is_fake = prob >= 0.5
    conf = prob if is_fake else 1 - prob
    color = "rgb(244,114,48)" if is_fake else "rgb(37,125,224)"
    st.write("")
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.markdown(f'<div class="verdict" style="border-color:{color}; background:{color.replace("rgb", "rgba").replace(")", ",0.07)")}">'
                    f'<div class="lab">Verdict</div>'
                    f'<div class="big" style="color:{color}">{"FAKE" if is_fake else "REAL"}</div>'
                    f'<div class="sub">Model confidence: <b>{conf:.0%}</b></div></div>', unsafe_allow_html=True)
        st.progress(prob, text=f"Probability of being fake: {prob:.1%}")
        ex = next((e for e in EXAMPLES if e["name"] == st.session_state.example), None)
        if ex:
            truth = "Fake" if ex["label"] == 1 else "Real"
            agree = (ex["label"] == 1) == is_fake
            st.caption(f"Dataset label for this example: **{truth}** — "
                       f"{'model agrees ✅' if agree else 'model disagrees ❌'}")
        st.markdown("#### Words that influenced the decision")
        items = sorted(res["contrib"].items(), key=lambda kv: kv[1])
        fake_items = [kv for kv in items[::-1] if kv[1] > 0][:8]
        real_items = [kv for kv in items if kv[1] < 0][:8]
        scale = max([abs(c) for _, c in fake_items + real_items] or [1])
        st.markdown(f"**Towards FAKE**{bars_html(fake_items, FAKE_RGB, scale)}", unsafe_allow_html=True)
        st.markdown(f"**Towards REAL**{bars_html(real_items, REAL_RGB, scale)}", unsafe_allow_html=True)
    with right:
        st.markdown("#### Why? Highlighted article")
        st.markdown('<div class="legend"><span style="background:rgba(244,114,48,.55)">pushes towards FAKE</span>'
                    '<span style="background:rgba(37,125,224,.55)">pushes towards REAL</span>'
                    '<span class="muted">darker = stronger</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="hl">{highlight_html(res["text"], res["words"])}</div>', unsafe_allow_html=True)
        st.caption("Explanation method (Phase I): each word's contribution = its TF-IDF weight × the model's "
                   "learned coefficient. Phase II replaces this with SHAP/LIME on BanglaBERT.")
