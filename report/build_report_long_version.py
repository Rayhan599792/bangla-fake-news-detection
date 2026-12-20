"""
Fills the DIU FYDP Phase-I Progress Report template with this project's content.

Run:   .venv/Scripts/python report/build_report.py
Output: report/FYDP_Phase-I_Progress_Report_Rayhan_Bhuyan.docx

All numbers come from the results/ files produced by code/01-03 and the app; re-run this script
after updating results (e.g. when the BanglaBERT numbers arrive) to regenerate the report.
"""
import copy
import json
import re
from pathlib import Path

import docx
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "2. Phase-I Progress Report Tamplate. (1).docx"
OUT = ROOT / "report" / "FYDP_Phase-I_Progress_Report_Rayhan_Bhuyan.docx"
TMP = ROOT / "report" / "_img"
FIG, DIA, RES = ROOT / "results" / "figures", ROOT / "diagrams", ROOT / "results"

TITLE = "Reliable and Explainable Deep Learning for Bangla Fake News Detection"
REPORTING_PERIOD = "reporting period- fall 2026"            # TODO confirm semester
FONT = "Times New Roman"

d = docx.Document(str(TEMPLATE))
W = lambda tag: qn("w:" + tag)


# ------------------------------------------------------------------ low-level helpers
def rpr(size=24, bold=False, italic=False, color=None):
    r = OxmlElement("w:rPr")
    f = OxmlElement("w:rFonts")
    for a in ("ascii", "hAnsi", "cs"):
        f.set(W(a), FONT)
    r.append(f)
    if bold:
        r.append(OxmlElement("w:b")); r.append(OxmlElement("w:bCs"))
    if italic:
        r.append(OxmlElement("w:i")); r.append(OxmlElement("w:iCs"))
    if color:
        c = OxmlElement("w:color"); c.set(W("val"), color); r.append(c)
    for t in ("sz", "szCs"):
        s = OxmlElement("w:" + t); s.set(W("val"), str(size)); r.append(s)
    return r


def add_runs(p_el, text, size=24, italic=False, bold_all=False, highlight=False):
    """Adds runs to a w:p; **bold** segments are bolded."""
    for i, seg in enumerate(re.split(r"\*\*", text)):
        if not seg:
            continue
        r = OxmlElement("w:r")
        rp = rpr(size, bold=bold_all or i % 2 == 1, italic=italic)
        if highlight:
            h = OxmlElement("w:highlight"); h.set(W("val"), "yellow"); rp.append(h)
        r.append(rp)
        t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = seg
        r.append(t)
        p_el.append(r)


def ppr(jc="both", after=120, before=0, line=276, ind_left=None, hanging=None, num=None, keep_next=False,
        first_line=None):
    p = OxmlElement("w:pPr")
    if keep_next:
        p.append(OxmlElement("w:keepNext"))
    if num is not None:
        n = OxmlElement("w:numPr")
        il = OxmlElement("w:ilvl"); il.set(W("val"), "0"); n.append(il)
        ni = OxmlElement("w:numId"); ni.set(W("val"), str(num)); n.append(ni)
        p.append(n)
    sp = OxmlElement("w:spacing"); sp.set(W("before"), str(before)); sp.set(W("after"), str(after))
    sp.set(W("line"), str(line)); sp.set(W("lineRule"), "auto"); p.append(sp)
    if ind_left is not None or first_line is not None:
        ind = OxmlElement("w:ind")
        if ind_left is not None:
            ind.set(W("left"), str(ind_left))
        if hanging is not None:
            ind.set(W("hanging"), str(hanging))
        if first_line is not None:
            ind.set(W("firstLine"), str(first_line))
        p.append(ind)
    j = OxmlElement("w:jc"); j.set(W("val"), jc); p.append(j)
    return p


class Cursor:
    """Inserts new block elements one after another, starting after an anchor element."""

    def __init__(self, anchor):
        self.el = anchor

    def put(self, el):
        self.el.addnext(el)
        self.el = el
        return el

    def para(self, text, **kw):
        size = kw.pop("size", 24); italic = kw.pop("italic", False); bold = kw.pop("bold", False)
        hl = kw.pop("highlight", False)
        p = OxmlElement("w:p"); p.append(ppr(**kw)); add_runs(p, text, size, italic, bold, hl)
        return self.put(p)

    def body(self, text, **kw):
        return self.para(text, **kw)

    def sub(self, text):
        return self.para(text, bold=True, jc="left", before=120, after=60, keep_next=True)

    def bullets(self, items, num=None):
        num = num or BULLET
        for it in items:
            self.para(it, num=num, ind_left=720, hanging=360, after=60)

    def numbered(self, items):
        n = new_num(DECIMAL_ABS)
        for it in items:
            self.para(it, num=n, ind_left=720, hanging=360, after=60)

    def caption(self, text):
        is_table = text.startswith("Table")          # table captions sit above their table
        return self.para(text, jc="center", italic=True, size=21, after=80 if is_table else 200,
                         keep_next=is_table)

    def picture(self, path, caption=None, max_w=6.3, max_h=7.6):
        w, h = Image.open(path).size
        width = min(max_w, max_h * w / h)
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(4)
        p.add_run().add_picture(str(path), width=Inches(width))
        self.put(p._p)
        if caption:
            self.caption(caption)

    def table(self, rows, widths, header=True, size=20, align=None):
        t = d.add_table(rows=len(rows), cols=len(rows[0]))
        style_table(t, widths)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = t.cell(i, j)
                p = c.paragraphs[0]._p
                for child in list(p):
                    p.remove(child)
                jc = "center" if (align and align[j] == "c") else "left"
                p.append(ppr(jc=jc, after=0, line=240))
                add_runs(p, str(val), size, bold_all=(header and i == 0))
                if header and i == 0:
                    shade(c, "D9E2F3")
        for row in t.rows[:-1]:                          # keep small tables on one page
            for cell in row.cells:
                for p_ in cell.paragraphs:
                    p_.paragraph_format.keep_with_next = True
        self.put(t._tbl)
        self.para("", after=0, line=200, size=12)        # small gap after every table
        return t


def style_table(t, widths_in):
    tbl = t._tbl
    tblPr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement("w:" + side)
        e.set(W("val"), "single"); e.set(W("sz"), "4"); e.set(W("space"), "0"); e.set(W("color"), "808080")
        b.append(e)
    # schema order inside tblPr: tblStyle, tblW, jc, ..., tblBorders, ..., tblLook
    jc = OxmlElement("w:jc"); jc.set(W("val"), "center")
    tblW = tblPr.find(W("tblW"))
    (tblW.addnext(jc) if tblW is not None else tblPr.insert(0, jc))
    look = tblPr.find(W("tblLook"))
    (look.addprevious(b) if look is not None else tblPr.append(b))
    for row in t.rows:
        for j, c in enumerate(row.cells):
            c.width = Inches(widths_in[j])


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(W("shd")):
        tcPr.remove(old)
    s = OxmlElement("w:shd"); s.set(W("val"), "clear"); s.set(W("color"), "auto"); s.set(W("fill"), fill)
    tcPr.append(s)


def strip_ids(el):
    """Removes Word paragraph IDs from a copied element so IDs stay unique."""
    for node in el.iter():
        for a in (qn("w14:paraId"), qn("w14:textId")):
            if a in node.attrib:
                del node.attrib[a]
    return el


def clear_shade(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(W("shd")):
        tcPr.remove(old)


# numbering: one bullet list + decimal lists that restart
numbering = d.part.numbering_part.element


def _abstract(fmt, text, abs_id):
    a = OxmlElement("w:abstractNum"); a.set(W("abstractNumId"), str(abs_id))
    lvl = OxmlElement("w:lvl"); lvl.set(W("ilvl"), "0")
    s = OxmlElement("w:start"); s.set(W("val"), "1"); lvl.append(s)
    f = OxmlElement("w:numFmt"); f.set(W("val"), fmt); lvl.append(f)
    t = OxmlElement("w:lvlText"); t.set(W("val"), text); lvl.append(t)
    j = OxmlElement("w:lvlJc"); j.set(W("val"), "left"); lvl.append(j)
    lp = OxmlElement("w:pPr"); ind = OxmlElement("w:ind"); ind.set(W("left"), "720"); ind.set(W("hanging"), "360")
    lp.append(ind); lvl.append(lp)
    rp = OxmlElement("w:rPr"); rf = OxmlElement("w:rFonts")
    if fmt == "bullet":
        rf.set(W("ascii"), "Symbol"); rf.set(W("hAnsi"), "Symbol"); rf.set(W("hint"), "default")
    else:
        rf.set(W("ascii"), FONT); rf.set(W("hAnsi"), FONT); rf.set(W("cs"), FONT)
    rp.append(rf)
    if fmt != "bullet":
        for t_ in ("sz", "szCs"):
            z = OxmlElement("w:" + t_); z.set(W("val"), "24"); rp.append(z)
    lvl.append(rp)
    a.append(lvl)
    first_num = numbering.find(W("num"))
    first_num.addprevious(a)          # abstractNums must precede nums
    return abs_id


def new_num(abs_id):
    ids = [int(n.get(W("numId"))) for n in numbering.findall(W("num"))]
    nid = max(ids) + 1
    n = OxmlElement("w:num"); n.set(W("numId"), str(nid))
    a = OxmlElement("w:abstractNumId"); a.set(W("val"), str(abs_id)); n.append(a)
    ov = OxmlElement("w:lvlOverride"); ov.set(W("ilvl"), "0")          # restart each list at 1
    so = OxmlElement("w:startOverride"); so.set(W("val"), "1"); ov.append(so); n.append(ov)
    numbering.append(n)
    return nid


BULLET_ABS = _abstract("bullet", "", 90)
DECIMAL_ABS = _abstract("decimal", "%1.", 91)
ROMAN_ABS = _abstract("lowerRoman", "%1.", 92)
BULLET = new_num(BULLET_ABS)


# ------------------------------------------------------------------ locate template parts
paras = lambda: list(d.paragraphs)
ptext = lambda el: docx.text.paragraph.Paragraph(el, d).text.strip()


def heading(text):
    for p in paras():
        if p.text.strip() == text:
            return p
    raise KeyError(text)


def replace_instruction(head_text, startswith=None):
    """Removes the grey instruction paragraph after a heading; returns a Cursor after the heading."""
    h = heading(head_text)
    nxt = h._p.getnext()
    while nxt is not None and nxt.tag == W("p"):
        txt = ptext(nxt)
        if txt and (startswith is None or txt.startswith(startswith)):
            nxt.getparent().remove(nxt)
            break
        if txt:
            break
        nxt = nxt.getnext()
    return Cursor(h._p)


def set_par_text(p, text, keep_color=False):
    runs = p.runs
    if not runs:
        p.add_run(text); return
    first = runs[0]
    first.text = text
    if not keep_color:
        rp = first._r.rPr
        if rp is not None:
            for c in rp.findall(W("color")):
                rp.remove(c)
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


# ------------------------------------------------------------------ data
res = pd.read_csv(RES / "baseline_results.csv")
audit = json.loads((RES / "data_audit.json").read_text(encoding="utf-8"))
tok = json.loads((RES / "banglabert_token_stats.json").read_text(encoding="utf-8"))
stop = json.loads((RES / "stopword_artifact.json").read_text(encoding="utf-8"))
A = res[(res.experiment == "A_full_text") & (res.split == "test")].set_index("model")
LR = A.loc["Logistic Regression"]
lr_t = res[(res.model == "Logistic Regression") & (res.split == "test")].set_index("experiment")
pct = lambda x: f"{100 * x:.1f}%"
f3 = lambda x: f"{x:.3f}"
c = audit["cleaning"]
nat = stop["lr_test_breakdown"]["natural text only"]["macro_f1"]
BBD = ROOT / "banglabert_results"
bb = json.loads((BBD / "banglabert_summary.json").read_text(encoding="utf-8"))
bba = json.loads((RES / "banglabert_analysis.json").read_text(encoding="utf-8"))
BT = bb["test_metrics"]
L4 = bba["like_for_like_shortcut_test"]
BK = bba["masked_drop_breakdown"]
bb_nat = bba["stopword_artifact"]["BanglaBERT natural text only"]["macro_f1"]


# crop app screenshots to their content (drop empty space at the bottom)
def crop_app(src, name):
    TMP.mkdir(exist_ok=True)
    im = Image.open(src).convert("RGB")
    w, h = im.size
    main = im.crop((int(w * 0.24), 0, w, h)).convert("L")
    bottom = h
    px = main.load()
    for y in range(h - 1, 0, -4):
        if any(px[x, y] < 235 for x in range(0, main.size[0], 6)):
            bottom = min(h, y + 40)
            break
    out = TMP / name
    im.crop((0, 0, w, bottom)).save(out)
    return out


app_home = crop_app(DIA / "app_1_home.png", "app_home.png")
app_fake = crop_app(DIA / "app_2_fake_result.png", "app_fake.png")
app_real = crop_app(DIA / "app_3_real_result.png", "app_real.png")
app_err = crop_app(DIA / "app_4_validation_error.png", "app_err.png")

# ================================================================== COVER + IDENTIFICATION
for p in paras():
    if p.text.strip().lower().startswith("reporting period"):
        set_par_text(p, REPORTING_PERIOD, keep_color=True)
        break

T = d.tables
ident = T[0]


def cell_par(cell, idx):
    return cell.paragraphs[idx]


tp = ident.rows[0].cells[1].paragraphs[0]
for r in list(tp.runs):
    r._r.getparent().remove(r._r)
add_runs(tp._p, TITLE, 24, bold_all=True)
gm = ident.rows[1].cells[1]
set_par_text(gm.paragraphs[0], "Name: Rayhan Bhuyan\tStudent ID: 0242220005101352")
for extra in gm.paragraphs[1:]:
    extra._p.getparent().remove(extra._p)
for row_i, (name, desig) in [(2, ("Muhammed Masum Bakaul", "Senior Lecturer, Dept. of CSE, DIU")),
                             (3, ("Tapasy Rabeya", "Lecturer, Dept. of CSE, DIU"))]:
    cell = ident.rows[row_i].cells[1]
    set_par_text(cell.paragraphs[0], f"Name: {name}")
    set_par_text(cell.paragraphs[1], f"Designation: {desig}")

# ================================================================== PROJECT INSIGHTS (checkboxes)
CHECK = {"Artificial Intelligence and Machine Learning", "Deep Learning", "Natural Language Processing (NLP)"}
for tr in T[1]._tbl.findall(W("tr")):
    label = "".join(tr.itertext())
    sdt = tr.find(W("sdt"))
    if sdt is None:
        continue
    if any(k in label for k in CHECK):
        ch = sdt.find(".//" + qn("w14:checked"))
        ch.set(qn("w14:val"), "1")
        for t in sdt.iter(W("t")):
            t.text = t.text.replace("☐", "☒")

for tr in T[1].rows:
    txt = tr.cells[-1].text
    if txt.startswith("Others"):
        p = tr.cells[-1].paragraphs[0]
        add_runs(p._p, " Explainable AI (XAI), Trustworthy / Reliable AI", 22)
    if txt.startswith("[list down"):
        cell = tr.cells[-1]
        p0 = cell.paragraphs[0]
        lines = [
            "**Language:** Python 3",
            "**Deep learning:** PyTorch, Hugging Face Transformers & Datasets, BanglaBERT (csebuetnlp/banglabert), "
            "BanglaBERT normalizer",
            "**Machine learning & data:** scikit-learn, pandas, NumPy",
            "**Explainability (XAI):** SHAP, LIME",
            "**Visualisation:** Matplotlib, Mermaid (diagrams)",
            "**Web application:** Streamlit",
            "**Environments:** Google Colab (NVIDIA T4 GPU), Jupyter Notebook, VS Code",
        ]
        cur = Cursor(p0._p)
        for ln in lines:
            cur.para(ln, jc="left", after=20, line=240, size=22)
        p0._p.getparent().remove(p0._p)

# ================================================================== CO table
for row in T[2].rows:
    for p in row.cells[1].paragraphs:
        if "Crop Disease" in p.text:
            set_par_text(p, p.text.replace("AI-Based Crop Disease Detection System", TITLE))

# ================================================================== 1. PROJECT OVERVIEW
cur = replace_instruction("Introduction")
cur.body("Fake news spreads quickly through Bangla online news portals and social media, and it can cause real "
         "social, political and economic harm [1]. Detecting it automatically in Bangla is difficult: the language "
         "is morphologically rich, has many spelling variations and has far fewer NLP resources than English [2]. "
         "Moreover, most existing detectors only output a label such as “fake” or “real”, without "
         "any reason, which makes it hard for readers, journalists and fact-checkers to trust or verify them.")
cur.body(f"This project, “{TITLE}”, aims to build a system that (i) classifies Bangla news articles as "
         "fake or real with a fine-tuned **BanglaBERT** model [7], (ii) explains every prediction at word level "
         "with **SHAP** and **LIME** [9], [10], and (iii) is **reliable**: its accuracy is measured without data "
         "leakage, its confidence scores are calibrated, and it is checked for shortcuts such as publisher names "
         "or dates. The final product will be a web application that shows the verdict, its confidence and the "
         "words that drove the decision.")

cur = replace_instruction("Background Study")
cur.body("Early work on Bangla fake news used classical machine learning on hand-crafted features. Hossain et al. "
         "[2] released BanFakeNews, a dataset of about 50,000 Bangla news articles, and reported baselines with "
         "SVM, Logistic Regression, Random Forest and neural networks. Hussain et al. [3] applied Multinomial "
         "Naive Bayes and SVM with TF-IDF features, while Adib et al. [4] combined CNN and LSTM layers in a "
         "hybrid deep model. Rohman et al. [8] later proposed an improved dataset (IBFND) and compared several "
         "baseline models.")
cur.body("Transformer models changed the field. BERT [5] introduced deep bidirectional pre-training and ELECTRA "
         "[6] made pre-training more sample-efficient. **BanglaBERT** [7] is an ELECTRA-based model pre-trained on "
         "a large Bangla corpus; it achieved state-of-the-art results on a Bangla language-understanding benchmark "
         "and is therefore a strong choice for Bangla fake news detection.")
cur.body("Explainable AI (XAI) methods make such models transparent. LIME [9] explains a single prediction by "
         "fitting a simple local model around it, and SHAP [10] assigns each input word a contribution based on "
         "Shapley values from game theory. Szczepański et al. [11] proposed an explainability method for "
         "BERT-based fake news detection in English, and Dua et al. [12] built an interpretable fake news detector "
         "with LIME and SHAP. For Bangla, Naeen et al. [13] compared explainability methods for transformer, ML "
         "and DL models on news-title classification.")
cur.body("Finally, reliability matters as much as accuracy. Geirhos et al. [14] showed that deep networks often "
         "learn “shortcuts” — spurious cues that work on a benchmark but not in the real world — "
         "and Guo et al. [15] showed that modern neural networks are often over-confident and proposed temperature "
         "scaling to calibrate them.")

cur = replace_instruction("Gap Analysis")
cur.body("From the background study, the following gaps were identified:")
cur.bullets([
    "**Accuracy-only focus:** most Bangla fake news studies report accuracy or F1-score only and give no "
    "explanation for individual predictions [2]–[4], [8].",
    "**Little BanglaBERT + XAI research:** to the best of our knowledge, very few studies combine BanglaBERT with "
    "SHAP and LIME for Bangla fake news detection, and none compares the two explanation methods on this task; "
    "existing Bangla XAI work addresses other tasks [13].",
    "**Unchecked evaluation reliability:** our audit of the public BanFakeNews-2.0 release found articles shared "
    "between the official training and test splits, contradictory labels and strong source/date cues (Section "
    "3.2). Results reported on such splits can over-estimate real performance [14].",
    "**No confidence calibration:** Bangla fake news studies rarely check whether the model’s confidence "
    "can be trusted [15].",
])
cur.body("This project addresses these gaps by combining BanglaBERT with SHAP and LIME, and by making "
         "leakage-free evaluation, calibration and shortcut testing part of the method.")

cur = replace_instruction("Objectives")
cur.body("The overall objectives of the project are:")
cur.numbered([
    "To collect, audit and clean a Bangla fake news dataset and create a leakage-free training, validation and "
    "test split.",
    "To build classical machine-learning baselines and a fine-tuned BanglaBERT classifier, evaluated with "
    "metrics suitable for an imbalanced dataset.",
    "To explain each prediction at word level with SHAP and LIME and compare the two methods.",
    "To check the reliability of the model through calibration analysis and shortcut (source-masking) tests.",
    "To deliver a web application that shows the verdict, its confidence and the influential words.",
])
cur.body("**Phase-I objectives (this reporting period):** objectives 1 and 2 (baselines and a validated BanglaBERT "
         "training pipeline), the first part of objective 4 (shortcut tests on the baselines), and a working "
         "prototype of the web application (objective 5) with system design diagrams.")

# ================================================================== 3. METHODOLOGY
cur = replace_instruction("Research Design/ Prototype Design")
cur.body("The project follows a quantitative, experimental research design. Models are trained on the training "
         "set, all choices (model type, hyper-parameters) are made on the validation set, and the test set is used "
         "only once for the final numbers. The complete pipeline has eight stages (Fig. 1); stages coloured blue "
         "are completed, orange stages are in progress and grey stages are planned for Phase II.")
cur.picture(DIA / "workflow.png", "Fig. 1: Workflow diagram of the proposed system", max_h=7.3)
cur.body("Fig. 2 shows how a user interacts with the system: the input is validated, normalised and passed to the "
         "model, and the verdict is shown together with a word-level explanation.")
cur.picture(DIA / "activity.png", "Fig. 2: Activity diagram of the web application", max_h=7.5)
cur.body("Fig. 3 shows the use cases of the two actors: a general user (reader or journalist) and a researcher / "
         "administrator who evaluates and retrains the model.")
cur.picture(DIA / "usecase.png", "Fig. 3: Use case diagram")
cur.sub("Use Case Description")
for k, v in [
    ("Use case:", "Bangla Fake News Detection"),
    ("Primary actors:", "User (reader / journalist), Researcher / Admin"),
    ("Pre-condition:", "The trained model is loaded; the user has a Bangla news headline and text."),
    ("Post-condition:", "The verdict (Fake / Real), its confidence and a word-level explanation are displayed."),
]:
    cur.para(f"**{k}** {v}", jc="left", after=40)
cur.para("**Main flow:**", jc="left", after=40)
cur.numbered([
    "The user opens the web application and pastes a news article or selects an example.",
    "The user clicks Analyze; the system validates the input (not empty, mostly Bangla, at least 15 words).",
    "The system cleans and normalises the text and runs the model.",
    "The system displays the verdict, the confidence and the highlighted words.",
    "The researcher/admin evaluates model performance, compares SHAP and LIME, and retrains the model with an "
    "updated dataset when needed.",
])
cur.sub("Prototype Design")
cur.body("A working prototype of the web application was built with Streamlit (Figs. 4–6). In Phase I it runs "
         "the best baseline model (TF-IDF + Logistic Regression) and explains each prediction exactly: the "
         "contribution of a word is its TF-IDF weight multiplied by the model’s learned coefficient. Words that "
         "push towards Fake are highlighted in orange and words that push towards Real in blue. In Phase II the same "
         "interface will use BanglaBERT with SHAP and LIME.")
cur.picture(app_home, "Fig. 4: Prototype – home page (input form)", max_h=5.2)
cur.picture(app_fake, "Fig. 5: Prototype – result for a fake article with word-level explanation", max_h=7.6)
cur.picture(app_real, "Fig. 6: Prototype – result for a real article", max_h=7.6)

cur = replace_instruction("Data Collection/ Need Assessment")
cur.sub("Data sources")
cur.bullets([
    f"**BanFakeNews-2.0** [2], [19] – the main dataset: {audit['ds1_raw']['rows']:,} Bangla news articles "
    "(headline, content and label), provided as train/validation/test files. Label 3 marks authentic news "
    "(48,678 articles) and labels 0, 1 and 2 mark three sub-types of fake news.",
    f"**Bengali Fake News dataset** (secondary) – {audit['ds2']['rows']:,} articles in 12 categories. "
    f"The audit showed that {audit['ds2']['headlines_also_in_ds1']:,} of its headlines are already in "
    f"BanFakeNews-2.0 and {audit['ds2']['label_conflicts_with_ds1']:,} of them carry a different label, so it was "
    "used only for the audit and was not merged.",
])
cur.sub("Data audit and cleaning")
cur.body("The data were processed with Python (pandas and regular expressions). The text was normalised to "
         "Unicode NFC, URLs, e-mail addresses and HTML were removed, and the four labels were mapped to a binary "
         "task (Fake = 1, Real = 0). Table 1 and Fig. 7 summarise the cleaning steps.")
raw = audit["ds1_raw"]["rows"]
r1 = raw - c["removed_empty"]; r2 = r1 - c["removed_non_bangla"]; r3 = r2 - c["removed_conflicting_label_rows"]
cur.caption("Table 1: Data audit and cleaning of BanFakeNews-2.0")
cur.table([["Step", "Articles removed", "Articles remaining"],
           ["Raw BanFakeNews-2.0", "–", f"{raw:,}"],
           ["Empty articles", f"{c['removed_empty']:,}", f"{r1:,}"],
           ["Non-Bangla (mostly English) articles", f"{c['removed_non_bangla']:,}", f"{r2:,}"],
           ["Identical articles with contradictory labels", f"{c['removed_conflicting_label_rows']:,}", f"{r3:,}"],
           ["Duplicate articles", f"{c['removed_duplicates']:,}", f"{c['final_rows']:,}"],
           ["**Final dataset**", "", f"**{c['final_rows']:,}** (Real {c['final_label_counts (0=Real,1=Fake)']['0']:,}"
            f" / Fake {c['final_label_counts (0=Real,1=Fake)']['1']:,})"]],
          [3.0, 1.3, 2.2], align="lcc")
cur.picture(FIG / "fig1_cleaning_pipeline.png", "Fig. 7: Articles remaining after each cleaning step", max_w=5.6)
leak = audit["ds1_provided_split_leakage"]
cur.body(f"The audit also showed **data leakage** in the provided split: {leak['train_test_shared_articles']} "
         f"identical articles appear in both the training and the test file and {leak['train_val_shared_articles']} "
         "in both training and validation (Fig. 8). A model evaluated on that split would score higher than it "
         "deserves. Therefore a new **stratified 70/15/15 split** was created after de-duplication; it has no "
         "shared articles and the same fake ratio (15.7%) in every part (Fig. 9).")
cur.picture(FIG / "fig2_split_leakage.png", "Fig. 8: Identical articles shared between splits – provided "
            "split vs. new split", max_w=4.8)
ns = audit["new_split"]
cur.picture(FIG / "fig3_class_balance.png", f"Fig. 9: Class balance of the new split (train {ns['train']['rows']:,}"
            f" / validation {ns['val']['rows']:,} / test {ns['test']['rows']:,} articles)", max_w=5.6)

cur = replace_instruction("Analysis Techniques")
cur.bullets([
    "**Exploratory analysis:** class balance, article length, fake sub-types and the most distinctive words per "
    "class (smoothed log-odds ratio); see Appendix.",
    "**Feature extraction:** TF-IDF on word unigrams and bigrams (200,000 features). The default scikit-learn "
    "tokenizer splits Bangla words at vowel signs, so a Bangla-aware tokenizer was written.",
    "**Baseline classifiers:** Logistic Regression, Linear SVM, Complement Naive Bayes and Random Forest [16], "
    "all with class weights because only 15.7% of the articles are fake.",
    f"**BanglaBERT fine-tuning:** csebuetnlp/banglabert [7] with its official text normaliser, maximum length "
    f"512 tokens (the median article has {tok['median_tokens']} tokens and {tok['pct_over_512']}% are longer), "
    "learning rate 2e-5, 3 epochs, batch size 16, class-weighted cross-entropy loss and mixed-precision training "
    "on a Google Colab T4 GPU, using PyTorch [18] and Hugging Face Transformers [17]. The best epoch is chosen by "
    "validation macro-F1.",
    "**Evaluation metrics:** accuracy, precision, recall and F1-score for the fake class, macro-F1 (main metric, "
    "because accuracy is misleading on imbalanced data), ROC-AUC and the confusion matrix.",
    "**Reliability analysis:** (a) a shortcut test that masks publisher names, agency bylines, reporter initials "
    "and dates and measures the drop in performance; (b) calibration measured with the Expected Calibration Error "
    "(ECE) and corrected with temperature scaling [15].",
    "**Explainability:** exact word contributions for the linear baseline (Phase I); SHAP [10] and LIME [9] for "
    "BanglaBERT, compared by how well they agree and how much the prediction changes when the top words are "
    "removed (Phase II).",
])

# ================================================================== 4. PROGRESS
cur = replace_instruction("Completed Tasks")
cur.numbered([
    "**Literature review:** studied Bangla fake news datasets and models, transformer models (BERT, ELECTRA, "
    "BanglaBERT), XAI methods (SHAP, LIME) and reliability (shortcut learning, calibration).",
    "**Dataset acquisition and audit:** obtained BanFakeNews-2.0 and a secondary dataset; found duplicate and "
    "leaked articles, contradictory labels and a re-labelled copy of the same data.",
    "**Data cleaning and leakage-free split:** produced a clean dataset of 55,398 articles and a stratified "
    "70/15/15 split with zero shared articles.",
    "**Exploratory data analysis:** produced report-ready figures on class balance, length, fake sub-types and "
    "distinctive words.",
    "**Baseline models:** trained and evaluated four TF-IDF classifiers on the held-out test set.",
    "**Reliability (shortcut) tests:** measured how much the baseline depends on headlines, news-source names, "
    "bylines, dates and a text-formatting artefact.",
    f"**BanglaBERT:** fine-tuned on a Google Colab T4 GPU ({bb['train_minutes']:.0f} minutes for 3 epochs) and "
    "evaluated on the same test set as the baselines, including calibration and the shortcut test.",
    "**System design:** workflow, activity and use case diagrams (Figs. 1–3).",
    "**Web prototype:** a working Streamlit application with input validation, verdict, confidence and word-level "
    "explanation (Figs. 4–6).",
])

cur = replace_instruction("Results Obtained")
cur.body(f"Table 2 compares the four baseline models and BanglaBERT on the held-out test set of "
         f"{ns['test']['rows']:,} articles. Among the baselines, **Logistic Regression** performed best, with "
         f"{pct(LR.accuracy)} accuracy, a macro-F1 of {f3(LR.macro_f1)} and a ROC-AUC of {f3(LR.roc_auc)}. Random "
         f"Forest had the highest baseline precision but missed {pct(1 - A.loc['Random Forest'].recall_fake)} of "
         f"fake articles (Fig. 10). **BanglaBERT** is clearly the best model: {pct(BT['accuracy'])} accuracy, a "
         f"macro-F1 of {f3(BT['macro_f1'])} (+{BT['macro_f1'] - LR.macro_f1:.3f} over Logistic Regression) and a "
         f"ROC-AUC of {f3(BT['roc_auc'])}. It wrongly flags only 45 of 7,006 real articles and finds "
         f"{pct(BT['recall_fake'])} of the fake ones (Fig. 11). Note that a model that labels everything as "
         "“Real” would already reach about 84% accuracy, which is why macro-F1 is the main metric.")
cur.caption(f"Table 2: Results on the test set ({ns['test']['rows']:,} articles, 15.7% fake)")
rows = [["Model", "Accuracy", "Precision (Fake)", "Recall (Fake)", "F1 (Fake)", "Macro-F1", "ROC-AUC"]]
for m in ["Logistic Regression", "Linear SVM", "Random Forest", "Complement Naive Bayes"]:
    r = A.loc[m]
    rows.append([m, pct(r.accuracy), pct(r.precision_fake), pct(r.recall_fake), f3(r.f1_fake), f3(r.macro_f1),
                 f3(r.roc_auc)])
rows.append(["**BanglaBERT**", f"**{pct(BT['accuracy'])}**", f"**{pct(BT['precision_fake'])}**",
             f"**{pct(BT['recall_fake'])}**", f"**{f3(BT['f1_fake'])}**", f"**{f3(BT['macro_f1'])}**",
             f"**{f3(BT['roc_auc'])}**"])
cur.table(rows, [1.75, 0.75, 0.8, 0.75, 0.65, 0.7, 0.7], align="lcccccc", size=19)
cur.picture(FIG / "fig8_confusion_matrices.png", "Fig. 10: Confusion matrices of the baseline models on the test set")
cur.picture(BBD / "figures" / "fig12_banglabert_confusion.png", "Fig. 11: Confusion matrix of BanglaBERT on the "
            "test set", max_w=3.4)
cur.body("**Reliability findings.** The strongest features of the Logistic Regression model (Fig. 12) include "
         "publisher names (e.g. ইত্তেফাক, "
         "ঢাকাটাইমস), month names and a news-agency timestamp "
         "format — cues that say where or when an article was published, not whether it is true. Table 3 "
         "shows the shortcut tests:")
cur.picture(FIG / "fig9_lr_top_features.png", "Fig. 12: Strongest TF-IDF features of the Logistic Regression model",
            max_w=4.9)
cur.caption("Table 3: Shortcut tests with Logistic Regression, retrained on each input (test macro-F1)")
cur.table([["Input / test condition", "Macro-F1"],
           ["Headline + content (default)", f3(lr_t.loc['A_full_text'].macro_f1)],
           ["Headline only", f3(lr_t.loc['B_headline_only'].macro_f1)],
           ["Content only", f3(lr_t.loc['B_content_only'].macro_f1)],
           ["Source names and bylines masked", f3(lr_t.loc['C_source_cues_masked'].macro_f1)],
           ["Source names, bylines and dates masked", f3(lr_t.loc['D_source_and_date_masked'].macro_f1)],
           ["Natural-text articles only (see finding 4)", f3(nat)]],
          [3.6, 1.2], align="lc")
lo, lm = L4["LR original"], L4["LR masked test only (sources+bylines+dates)"]
bo, bm = L4["BanglaBERT original"], L4["BanglaBERT masked test only (sources+bylines+dates)"]
cw, cwm = BK["BanglaBERT original | with cue"], BK["BanglaBERT masked | with cue"]
nc, ncm = BK["BanglaBERT original | no cue"], BK["BanglaBERT masked | no cue (only dates/numbers removed)"]
cur.body("To compare the two model types fairly, both were also trained on normal text and then tested on the "
         "same masked test articles (source names, bylines and dates removed). Table 4 shows the result.")
cur.caption("Table 4: Shortcut test without retraining – trained on normal text, tested on masked text "
            "(test macro-F1)")
cur.table([["Model / test articles", "Original", "Masked", "Drop"],
           ["Logistic Regression – all articles", f3(lo["macro_f1"]), f3(lm["macro_f1"]),
            f3(round(lo["macro_f1"], 3) - round(lm["macro_f1"], 3))],
           ["BanglaBERT – all articles", f3(bo["macro_f1"]), f3(bm["macro_f1"]), f3(round(bo["macro_f1"], 3) - round(bm["macro_f1"], 3))],
           [f"BanglaBERT – articles with a source/byline cue ({BK['articles_with_source_or_byline_cue_pct']}%)",
            f3(cw["macro_f1"]), f3(cwm["macro_f1"]), f3(round(cw["macro_f1"], 3) - round(cwm["macro_f1"], 3))],
           ["BanglaBERT – articles without such a cue", f3(nc["macro_f1"]), f3(ncm["macro_f1"]),
            f3(round(nc["macro_f1"], 3) - round(ncm["macro_f1"], 3))]],
          [3.6, 0.8, 0.8, 0.7], align="lccc")
cal = bb["calibration"]
cur.body("The main findings are:")
cur.numbered([
    "Source and date cues appear in 44% of the articles, but masking all of them lowers the Logistic Regression "
    f"macro-F1 only from {f3(lr_t.loc['A_full_text'].macro_f1)} to "
    f"{f3(lr_t.loc['D_source_and_date_masked'].macro_f1)} (Table 3), and to {f3(lm['macro_f1'])} without "
    "retraining (Table 4); this model mostly relies on writing style (e.g. informal vs. formal word choice, "
    "click-bait phrases).",
    f"**BanglaBERT depends strongly on source cues.** When they are masked, its macro-F1 falls from "
    f"{f3(bo['macro_f1'])} to {f3(bm['macro_f1'])}, below Logistic Regression. The drop is almost entirely on "
    f"articles that contain a publisher name or agency byline ({f3(cw['macro_f1'])} → {f3(cwm['macro_f1'])}); "
    f"articles without one barely change ({f3(nc['macro_f1'])} → {f3(ncm['macro_f1'])}). Masking turns "
    f"{BK['real_articles_flipped_to_fake']:,} real articles into “fake” predictions, and "
    f"{BK['flipped_real_with_source_cue_pct']}% of them had such a cue. BanglaBERT has therefore learned that "
    "“a news-agency byline means real”, so part of its advantage comes from where an article was published. "
    "Reducing this shortcut is the first task of Phase II.",
    "The article body carries most of the signal: the headline alone reaches only "
    f"{f3(lr_t.loc['B_headline_only'].macro_f1)} macro-F1.",
    "About 13–16% of the fake articles (but only 0.4% of real ones) are stored with their function words "
    "removed. Both models recognise these trivially; on natural-text articles only, macro-F1 is "
    f"{f3(nat)} for Logistic Regression and {f3(bb_nat)} for BanglaBERT. These are the more honest figures "
    "for real-world use.",
    f"BanglaBERT is already well calibrated: its Expected Calibration Error is {cal['ece_before']:.3f}, and "
    f"temperature scaling (T = {cal['temperature']}) lowers it to {cal['ece_after']:.3f} (Appendix, Fig. 18), "
    "so its confidence scores can be shown to users.",
    "Fact-checking articles that debunk a rumour are labelled Fake in the dataset, and the baseline has learned "
    "regional cues (e.g. the district name নোয়াখালীর) as signs "
    "of fake news (Fig. 5). The word-level explanation made these problems visible, which confirms the value of "
    "explainability for this task.",
    f"{tok['pct_over_512']}% of the articles are longer than BanglaBERT’s 512-token limit, so a long-text "
    "strategy will be studied in Phase II.",
])

# ================================================================== 5. CHALLENGES (fill + extend table)
ch = [
    ("Duplicate articles and data leakage between the provided train and test splits (660 shared articles).",
     "Removed duplicates and created a new stratified split; verified zero overlap between splits."),
    ("Noisy labels: about 1,700 identical articles with both labels; a secondary dataset with 1,818 label "
     "conflicts; debunking articles labelled Fake.",
     "Removed contradictory pairs, used the secondary dataset only for the audit, and documented the label issues "
     "for review in Phase II."),
    ("Class imbalance: only 15.7% of the articles are fake.",
     "Class-weighted training; macro-F1 and fake-class recall used as main metrics."),
    ("Bangla text processing: the default tokenizer splits Bangla words; Unicode variants of the same character.",
     "Wrote a Bangla-aware tokenizer; applied Unicode NFC and the official BanglaBERT normaliser."),
    ("Shortcut cues (publisher names, bylines, dates, function-word-stripped text) can inflate scores.",
     "Masking tests, separate reporting on natural-text articles, and word-level explanations to monitor them."),
    ("Limited GPU resources for fine-tuning BanglaBERT.",
     "Google Colab T4 GPU with mixed precision and automatic checkpoint/resume; pipeline first tested locally. "
     "Training took under one hour."),
    ("BanglaBERT learned to treat news-agency bylines as a sign of real news.",
     "Detected with the masking test; Phase II will retrain with these cues masked and check the explanations "
     "with SHAP and LIME."),
]
replace_instruction("Challenges Faced:").body(
    "The main challenges of this phase and the strategies used to overcome them are listed below.")
tch = T[3]
while len(tch.rows) - 1 < len(ch):
    new_tr = strip_ids(copy.deepcopy(tch.rows[-1]._tr))
    tch._tbl.append(new_tr)
for i, (issue, plan) in enumerate(ch, start=1):
    cells = tch.rows[i].cells
    for j, txt in enumerate([str(i), issue, plan]):
        p = cells[j].paragraphs[0]
        for extra in cells[j].paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        add_runs(p._p, txt, 22)

# ================================================================== 6. NEXT STEPS
nxt = [
    ("Retrain BanglaBERT with source names, bylines and dates masked to remove the source shortcut; compare "
     "long-text strategies (head-and-tail truncation, chunking).", "12-26"),
    ("Apply SHAP and LIME to BanglaBERT and compare the explanations (agreement and faithfulness).", "01-27"),
    ("Reliability: test on recent articles from Bangladeshi fact-checking websites and review the labels of "
     "debunking articles.", "02-27"),
    ("Integrate BanglaBERT with SHAP/LIME into the web application and deploy it.", "03-27"),
    ("Final evaluation, documentation and report / paper writing.", "04-27"),
]
replace_instruction("Next Steps:").body("The tasks and milestones planned for Phase II are:")
tn = T[4]
while len(tn.rows) - 1 < len(nxt):
    tn._tbl.append(strip_ids(copy.deepcopy(tn.rows[-1]._tr)))
for i, (task, when) in enumerate(nxt, start=1):
    cells = tn.rows[i].cells
    for j, txt in enumerate([str(i), task, when]):
        p = cells[j].paragraphs[0]
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        add_runs(p._p, txt, 22)
        if j == 2:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

# ================================================================== 7. TIMELINE
cur = replace_instruction("Updated Timeline:")
cur.body("Task-1: Data collection, audit and preprocessing; Task-2: Modelling (baselines and BanglaBERT); "
         "Task-3: Reliability and explainability (shortcut tests, calibration, SHAP and LIME); Task-4: Web "
         "application, integration and final report. Task-1 took one week longer than planned because of the "
         "data-quality problems found in the audit; Task-3 and Task-4 were started early (shortcut tests and the "
         "prototype).")
EST, ACT = "0070C0", "70AD47"
plan = {  # task: (estimated weeks, actual weeks so far)
    1: ((6, 8), (6, 9)),
    2: ((8, 13), (9, 12)),
    3: ((12, 19), (11, 12)),
    4: ((16, 23), (11, 12)),
}
tl = T[5]
for row in tl.rows[:-1]:                     # keep the whole timeline on one page
    for tc in row._tr.findall(W("tc")):
        for p_el in tc.findall(W("p")):
            docx.text.paragraph.Paragraph(p_el, d).paragraph_format.keep_with_next = True
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(W("cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))
for task, (est, act) in plan.items():
    r_est, r_act = tl.rows[2 * task], tl.rows[2 * task + 1]
    for wk in range(6, 24):
        ci = wk - 5
        clear_shade(r_est.cells[ci]); clear_shade(r_act.cells[ci])
        if est[0] <= wk <= est[1]:
            shade(r_est.cells[ci], EST)
        if act[0] <= wk <= act[1]:
            shade(r_act.cells[ci], ACT)

# ================================================================== 8. RESOURCES
cur = replace_instruction("Resources Utilized:")
cur.sub("Hardware")
cur.bullets(["Personal laptop (Windows 11) – data processing, baseline training and the web prototype.",
             "Google Colab with an NVIDIA T4 GPU (free tier) – BanglaBERT fine-tuning."])
cur.sub("Software and platforms")
cur.bullets(["Python 3, pandas, NumPy, scikit-learn, Matplotlib",
             "PyTorch, Hugging Face Transformers and Datasets, BanglaBERT and its normaliser",
             "SHAP and LIME (explainability), Streamlit (web application)",
             "Jupyter Notebook, Google Colab, VS Code; Mermaid for diagrams"])
cur.sub("Data and models")
cur.bullets(["BanFakeNews-2.0 (60,544 articles) and the Bengali Fake News dataset (11,839 articles, audit only)",
             "Pre-trained model: csebuetnlp/banglabert (Hugging Face Hub)"])
cur.sub("Team role")
cur.bullets(["Rayhan Bhuyan (single member): literature review, data collection and cleaning, modelling, "
             "evaluation, web application and documentation, under the guidance of the supervisor and "
             "co-supervisor."])

# ================================================================== 9. PM & FINANCE
cur = replace_instruction("Project Management and Financial Analysis:")
cur.body("The project mainly uses free and open-source software, public datasets and free cloud GPUs, so the cost "
         "is low. Table 5 gives the estimated cost for the whole project.")
cur.caption("Table 5: Estimated project cost")
cur.table([["Category", "Estimated cost (BDT)"],
           ["Laptop (already owned)", "0"],
           ["Software, libraries and datasets (open source / public)", "0"],
           ["Google Colab GPU – free tier", "0"],
           ["Google Colab Pro (optional, ~2 months if the free GPU quota is not enough)", "2,500"],
           ["Internet (4 months × BDT 800)", "3,200"],
           ["Printing and binding of reports", "600"],
           ["**Total**", "**6,300** (3,800 without Colab Pro)"]],
          [4.4, 1.7], align="lc")
cur.sub("Project management approach")
cur.bullets(["Work is divided into four tasks with weekly milestones (Section 7) and reviewed with the supervisor.",
             "Every step is a separate, reproducible script or notebook with a fixed random seed (42), so all "
             "results can be regenerated.",
             "Risks are tracked with their mitigation plans (Section 5); for example, GPU training uses automatic "
             "checkpoints so an interrupted Colab session can resume."])

# ================================================================== 10. FUTURE CONSIDERATIONS
cur = replace_instruction("Future Considerations:")
cur.bullets([
    "**GPU limits:** free Colab sessions are time-limited; longer experiments may need Colab Pro or a "
    "university GPU.",
    "**Label definition:** debunking articles labelled Fake may need a manual review or re-labelling of a subset.",
    "**Generalisation:** the dataset may not reflect recent news topics; a small test set of recent fact-checked "
    "articles will be collected to measure real-world performance.",
    f"**Long articles:** {tok['pct_over_512']}% of the articles exceed 512 tokens; head-and-tail truncation or "
    "chunking will be compared.",
    "**Cost of explanations:** SHAP is slow on long texts; caching and sampling will be needed in the web "
    "application.",
    "**Ethics and fairness:** a wrong “Fake” label can harm a person’s or a publisher’s "
    "reputation, and the model has learned regional cues. The application will present its output as decision "
    "support with explanations and a clear disclaimer, not as a final judgement.",
])

# ================================================================== 11. CONCLUSION
cur = replace_instruction("Conclusion:")
cur.body("Phase I of the project “" + TITLE + "” has built a solid foundation. A public Bangla fake news "
         "dataset was audited in depth: duplicates, data leakage between the official splits and contradictory "
         "labels were found and removed, giving a clean, leakage-free dataset of 55,398 articles. Four classical "
         f"baselines were trained; the best, TF-IDF with Logistic Regression, reached {pct(LR.accuracy)} accuracy "
         f"and a macro-F1 of {f3(LR.macro_f1)} on unseen test data. Shortcut tests showed that publisher and date "
         "cues are present but are not the main source of performance, while a text-formatting artefact and "
         "debunking articles labelled Fake were identified as important reliability issues. The fine-tuned "
         f"BanglaBERT model reached {pct(BT['accuracy'])} accuracy and a macro-F1 of {f3(BT['macro_f1'])}, and its "
         "confidence scores are well calibrated; however, the shortcut test showed that it relies heavily on "
         "news-agency bylines, which Phase II will address. The system has been designed with workflow, activity and use case diagrams, and a working web prototype already explains "
         "every prediction at word level. In Phase II, BanglaBERT will be retrained without source cues and "
         "explained with SHAP and LIME, its reliability will be evaluated, and the final application will be deployed.")

# ================================================================== REFERENCES
refs = [
    "K. Shu, A. Sliva, S. Wang, J. Tang, and H. Liu, “Fake news detection on social media: A data mining "
    "perspective,” ACM SIGKDD Explorations Newsletter, vol. 19, no. 1, pp. 22–36, 2017, "
    "doi: 10.1145/3137597.3137600.",
    "Z. Hossain, A. Rahman, M. S. Islam, and S. Kar, “BanFakeNews: A dataset for detecting fake news in "
    "Bangla,” in Proc. 12th Language Resources and Evaluation Conf. (LREC), Marseille, France, 2020, "
    "pp. 2862–2871.",
    "M. G. Hussain, R. Hasan, M. Rahman, J. Protim, and S. A. Hasan, “Detection of Bangla fake news using MNB "
    "and SVM classifier,” in Proc. Int. Conf. Computing, Electronics & Communications Engineering (iCCECE), "
    "2020, doi: 10.1109/iCCECE49321.2020.9231167.",
    "Q. A. R. Adib, M. H. K. Mehedi, M. S. Sakib, K. K. Patwary, M. S. Hossain, and A. A. Rasel, “A deep "
    "hybrid learning approach to detect Bangla fake news,” in Proc. Int. Symp. Multidisciplinary Studies and "
    "Innovative Technologies (ISMSIT), 2021, doi: 10.1109/ISMSIT52890.2021.9604712.",
    "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers "
    "for language understanding,” in Proc. NAACL-HLT, 2019, pp. 4171–4186, doi: 10.18653/v1/N19-1423.",
    "K. Clark, M.-T. Luong, Q. V. Le, and C. D. Manning, “ELECTRA: Pre-training text encoders as "
    "discriminators rather than generators,” in Proc. Int. Conf. Learning Representations (ICLR), 2020.",
    "A. Bhattacharjee, T. Hasan, W. Ahmad, K. S. Mubasshir, M. S. Islam, A. Iqbal, M. S. Rahman, and "
    "R. Shahriyar, “BanglaBERT: Language model pretraining and benchmarks for low-resource language "
    "understanding evaluation in Bangla,” in Findings of the Association for Computational Linguistics: "
    "NAACL 2022, pp. 1318–1327, doi: 10.18653/v1/2022.findings-naacl.98.",
    "S. Rohman, J. Ferdous, S. M. R. Ullah, and M. A. Rahman, “IBFND: An improved dataset for Bangla fake "
    "news detection and comparative analysis of performance of baseline models,” in Proc. Int. Conf. "
    "Next-Generation Computing, IoT and Machine Learning (NCIM), 2023, doi: 10.1109/NCIM59001.2023.10212799.",
    "M. T. Ribeiro, S. Singh, and C. Guestrin, “‘Why should I trust you?’: Explaining the "
    "predictions of any classifier,” in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data "
    "Mining, 2016, pp. 1135–1144, doi: 10.1145/2939672.2939778.",
    "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in Advances "
    "in Neural Information Processing Systems 30 (NeurIPS), 2017, pp. 4765–4774.",
    "M. Szczepański, M. Pawlicki, R. Kozik, and M. Choraś, “New explainability method for "
    "BERT-based model in fake news detection,” Scientific Reports, vol. 11, 2021, "
    "doi: 10.1038/s41598-021-03100-6.",
    "V. Dua, A. Rajpal, S. Rajpal, M. Agarwal, and N. Kumar, “I-FLASH: Interpretable fake news detector "
    "using LIME and SHAP,” Wireless Personal Communications, 2023, doi: 10.1007/s11277-023-10582-2.",
    "M. J. Naeen, S. K. Das, S. A. Jisan, S. A. Khushbu, N. C. Saha, and O. Ohidujjaman, “Explainable "
    "detection: A transformer-based language modeling approach for Bengali news title classification with "
    "comparative explainability analysis using ML and DL,” Frontiers in Artificial Intelligence, vol. 8, "
    "2025, doi: 10.3389/frai.2025.1537432.",
    "R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, and F. A. Wichmann, "
    "“Shortcut learning in deep neural networks,” Nature Machine Intelligence, vol. 2, no. 11, "
    "pp. 665–673, 2020, doi: 10.1038/s42256-020-00257-z.",
    "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in "
    "Proc. 34th Int. Conf. Machine Learning (ICML), 2017, pp. 1321–1330.",
    "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” Journal of Machine Learning "
    "Research, vol. 12, pp. 2825–2830, 2011.",
    "T. Wolf et al., “Transformers: State-of-the-art natural language processing,” in Proc. 2020 Conf. "
    "Empirical Methods in Natural Language Processing: System Demonstrations, 2020, pp. 38–45, "
    "doi: 10.18653/v1/2020.emnlp-demos.6.",
    "A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in "
    "Advances in Neural Information Processing Systems 32 (NeurIPS), 2019, pp. 8024–8035.",
    "BanFakeNews-2.0 dataset (cleaned train/validation/test release), Kaggle. [Online]. Available: "
    "[ADD DATASET LINK]",
]
h = heading("References")
node = h._p.getnext()
while node is not None and ptext(node) != "Appendix":
    nn = node.getnext()
    if node.tag == W("p"):
        node.getparent().remove(node)
    node = nn
cur = Cursor(h._p)
for i, ref in enumerate(refs, start=1):
    p = cur.para("", jc="left", after=80, line=240, ind_left=540, hanging=540, size=22)
    add_runs(p, f"[{i}]\t", 22)
    add_runs(p, ref.replace(" [ADD DATASET LINK]", ""), 22)
    if "[ADD DATASET LINK]" in ref:
        add_runs(p, " [ADD DATASET LINK]", 22, highlight=True)

# ================================================================== APPENDIX
cur = replace_instruction("Appendix")
cur.sub("A. Additional exploratory analysis")
cur.picture(FIG / "fig4_fake_subtypes.png", "Fig. 13: Fake articles by original sub-type label", max_w=4.6)
cur.picture(FIG / "fig5_length_distribution.png", "Fig. 14: Article length by class", max_w=5.6)
cur.picture(FIG / "fig6_distinctive_words.png", "Fig. 15: Most distinctive words per class (two offensive slang "
            "words are hidden)", max_w=5.8)
cur.sub("B. Baseline comparison and shortcut test")
cur.picture(FIG / "fig7_baseline_comparison.png", "Fig. 16: Baseline models on the test set", max_w=5.8)
cur.picture(FIG / "fig10_shortcut_test.png", "Fig. 17: Shortcut test – what does the model rely on?",
            max_w=5.8)
cur.sub("C. BanglaBERT calibration")
cur.picture(BBD / "figures" / "fig14_calibration.png", "Fig. 18: Reliability diagram of BanglaBERT before and "
            "after temperature scaling (bins with few articles are noisy)", max_w=4.2)
cur.sub("D. Input validation in the prototype")
cur.picture(app_err, "Fig. 19: The prototype rejects text that is not Bangla", max_h=4.5)
cur.sub("E. Project files")
cur.bullets(["code/01_data_prep.py – data audit, cleaning and leakage-free split",
             "code/02_eda.py – exploratory analysis figures",
             "code/03_baselines.py – TF-IDF baselines and shortcut tests",
             "notebooks/04_banglabert_colab.ipynb – BanglaBERT fine-tuning, calibration and shortcut test",
             "code/05_banglabert_analysis.py – like-for-like shortcut test and BanglaBERT error analysis",
             "notebooks/BanglaFake_Full_Pipeline.ipynb – all Phase-I results in one notebook",
             "app/app.py – Streamlit web application",
             "results/ – all metrics (CSV/JSON) and figures"])

OUT.parent.mkdir(exist_ok=True)
d.save(str(OUT))
print("saved", OUT)
