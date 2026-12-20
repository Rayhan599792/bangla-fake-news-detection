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
BOX_FONT = "Wingdings 2"        # "R" = box with the tick inside it, "£" = matching empty box
ON, OFF = "R", "\u00a3"
for tr in T[1]._tbl.findall(W("tr")):
    label = "".join(tr.itertext())
    sdt = tr.find(W("sdt"))
    if sdt is None:
        continue
    on = any(k in label for k in CHECK)
    sdt.find(".//" + qn("w14:checked")).set(qn("w14:val"), "1" if on else "0")
    cs = sdt.find(".//" + qn("w14:checkedState"))
    cs.set(qn("w14:val"), "0052"); cs.set(qn("w14:font"), BOX_FONT)
    us = sdt.find(".//" + qn("w14:uncheckedState"))
    us.set(qn("w14:val"), "00A3"); us.set(qn("w14:font"), BOX_FONT)
    for r in sdt.iter(W("r")):
        for t in r.iter(W("t")):
            t.text = ON if on else OFF
        for f in r.iter(W("rFonts")):
            for a_ in ("ascii", "hAnsi", "eastAsia", "cs"):
                f.set(W(a_), BOX_FONT)
            f.set(W("hint"), "default")
        rp = r.find(W("rPr"))
        for tag in ("sz", "szCs"):
            for old in rp.findall(W(tag)):
                rp.remove(old)
            z = OxmlElement("w:" + tag); z.set(W("val"), "26"); rp.append(z)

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
TICK = "✓"


def ticks(cur, items, left=1080):
    for it in items:
        p = cur.para("", jc="left", after=40, ind_left=left, hanging=360)
        add_runs(p, TICK + "\t", 22)
        add_runs(p, it, 24)


def numbered_ticks(cur, groups):
    n = new_num(DECIMAL_ABS)
    for title, items in groups:
        cur.para(f"**{title}**", num=n, ind_left=720, hanging=360, after=40, jc="left", keep_next=True)
        ticks(cur, items)


cur = replace_instruction("Introduction")
cur.body("Fake news spreads quickly through Bangla online news portals and social media and can cause real "
         "social, political and economic harm [1]. Detecting it automatically in Bangla is difficult because the "
         "language has rich morphology, many spelling variations and few NLP resources [2]. Most existing "
         "detectors also give only a “fake” or “real” label without any reason, so readers and fact-checkers "
         "cannot verify them.")
cur.body(f"This project, “{TITLE}”, builds a system that classifies Bangla news articles as fake or real with "
         "a fine-tuned **BanglaBERT** model [7], explains every prediction at word level with **SHAP** and "
         "**LIME** [9], [10], and checks that the model is **reliable** (leakage-free evaluation, calibrated "
         "confidence and no shortcut cues). The result will be a web application that shows the verdict, its "
         "confidence and the words behind the decision.")

cur = replace_instruction("Background Study")
cur.body("Early Bangla fake news studies used classical machine learning. Hossain et al. [2] released the "
         "BanFakeNews dataset with SVM, Logistic Regression and neural baselines; Hussain et al. [3] used Naive "
         "Bayes and SVM with TF-IDF features, Adib et al. [4] a hybrid CNN-LSTM model, and Rohman et al. [8] an "
         "improved dataset (IBFND). Transformer models such as BERT [5] and ELECTRA [6] later improved text "
         "classification, and **BanglaBERT** [7], an ELECTRA model pre-trained on a large Bangla corpus, gives "
         "state-of-the-art results on Bangla language tasks.")
cur.body("Explainable AI methods make such models transparent: LIME [9] fits a simple local model around one "
         "prediction and SHAP [10] gives each word a contribution based on Shapley values. They have been used for "
         "English fake news [11], [12] and for Bangla news titles [13]. Reliability is equally important: deep "
         "models often learn “shortcuts” that only work on the benchmark [14], and their confidence is often too "
         "high unless it is calibrated [15].")

cur = replace_instruction("Gap Analysis")
cur.bullets([
    "Most Bangla fake news studies report accuracy only and do not explain individual predictions [2]–[4], [8].",
    "Very few studies combine BanglaBERT with SHAP and LIME for Bangla fake news detection or compare the two "
    "methods [13].",
    "Data leakage, shortcut cues and confidence calibration are rarely checked, so reported results can be "
    "over-estimated [14], [15].",
])

cur = replace_instruction("Objectives")
cur.body("The following objectives have been set for the project:")
n_obj = new_num(ROMAN_ABS)
for it in [
    "Collect, audit and clean a Bangla fake news dataset and create a leakage-free train/validation/test split.",
    "Build classical machine-learning baselines and a fine-tuned BanglaBERT classifier.",
    "Explain each prediction at word level with SHAP and LIME and compare the two methods.",
    "Check the reliability of the model with calibration and shortcut (source-masking) tests.",
    "Deliver a web application that shows the verdict, its confidence and the influential words.",
]:
    cur.para(it, num=n_obj, ind_left=720, hanging=360, after=60)

# ================================================================== 3. METHODOLOGY
cur = replace_instruction("Research Design/ Prototype Design")
cur.sub("Workflow Diagram")
cur.picture(DIA / "workflow.png", "Fig. 1: Workflow diagram", max_h=7.0)
cur.sub("Activity Diagram")
cur.picture(DIA / "activity.png", "Fig. 2: Activity diagram", max_h=7.3)
cur.sub("Use Case Diagram")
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
cur.bullets([
    "The user pastes a news article (or selects an example) and clicks Analyze.",
    "The system validates the input (not empty, mostly Bangla, at least 15 words).",
    "The system cleans the text, runs the model and shows the verdict, confidence and highlighted words.",
    "The researcher/admin evaluates the model and retrains it when the dataset is updated.",
])
cur.sub("Prototype Design")
cur.picture(app_home, "Fig. 4: Home page (input form)", max_h=5.0)
cur.picture(app_fake, "Fig. 5: Result page with word-level explanation", max_h=7.3)

cur = replace_instruction("Data Collection/ Need Assessment")
cur.bullets([
    f"**BanFakeNews-2.0** [2], [19]: {audit['ds1_raw']['rows']:,} Bangla news articles (headline, content, "
    "label). Label 3 is authentic news and labels 0, 1 and 2 are fake; they were mapped to Real (0) and Fake (1).",
    f"**Bengali Fake News dataset** ({audit['ds2']['rows']:,} articles): "
    f"{audit['ds2']['headlines_also_in_ds1']:,} of its headlines are already in BanFakeNews-2.0, so it was used "
    "only for checking labels and was not merged.",
    "**Cleaning:** Unicode NFC normalisation; removal of URLs, e-mails, HTML, empty and non-Bangla articles, "
    "identical articles with contradictory labels and duplicates (Table 1).",
])
raw = audit["ds1_raw"]["rows"]
r1 = raw - c["removed_empty"]; r2 = r1 - c["removed_non_bangla"]; r3 = r2 - c["removed_conflicting_label_rows"]
cur.caption("Table 1: Data cleaning of BanFakeNews-2.0")
cur.table([["Step", "Removed", "Remaining"],
           ["Raw BanFakeNews-2.0", "–", f"{raw:,}"],
           ["Empty and non-Bangla articles", f"{c['removed_empty'] + c['removed_non_bangla']:,}", f"{r2:,}"],
           ["Identical articles with contradictory labels", f"{c['removed_conflicting_label_rows']:,}", f"{r3:,}"],
           ["Duplicate articles", f"{c['removed_duplicates']:,}", f"{c['final_rows']:,}"],
           ["**Final dataset**", "", f"**{c['final_rows']:,}** (Real {c['final_label_counts (0=Real,1=Fake)']['0']:,}"
            f" / Fake {c['final_label_counts (0=Real,1=Fake)']['1']:,})"]],
          [3.0, 1.0, 2.2], align="lcc")
leak = audit["ds1_provided_split_leakage"]
ns = audit["new_split"]
cur.bullets([
    f"**Leakage-free split:** the provided split had {leak['train_test_shared_articles']} identical articles in "
    f"both train and test, so a new stratified 70/15/15 split was made (train {ns['train']['rows']:,}, validation "
    f"{ns['val']['rows']:,}, test {ns['test']['rows']:,}; 15.7% fake in each, no shared articles).",
])

cur = replace_instruction("Analysis Techniques")
cur.sub("Phase I")
cur.bullets([
    "**Baselines:** TF-IDF (word uni- and bigrams, Bangla-aware tokenizer) with Logistic Regression, Linear SVM, "
    "Complement Naive Bayes and Random Forest [16], using class weights.",
    "**BanglaBERT:** fine-tuned on a Google Colab T4 GPU (max 512 tokens, learning rate 2e-5, 3 epochs, "
    "class-weighted loss) with PyTorch [18] and Hugging Face Transformers [17].",
    "**Evaluation:** accuracy, precision, recall, F1, macro-F1 (main metric, as the data is imbalanced) and "
    "ROC-AUC on the unseen test set.",
    "**Reliability:** a shortcut test that masks publisher names, bylines and dates, and calibration with the "
    "Expected Calibration Error and temperature scaling [15].",
])
cur.sub("Phase II")
cur.bullets([
    "SHAP [10] and LIME [9] explanations for BanglaBERT, compared by agreement and faithfulness; retraining "
    "without source cues; integration into the web application.",
])

# ================================================================== 4. PROGRESS
cur = replace_instruction("Completed Tasks")
numbered_ticks(cur, [
    ("Literature Review", ["Studied Bangla fake news datasets and models, BanglaBERT, SHAP/LIME and reliability "
                           "methods."]),
    ("Data Collection and Cleaning", ["Audited two datasets; removed duplicates, contradictory labels and "
                                      "leaked articles.",
                                      "Created a clean, leakage-free split of 55,398 articles."]),
    ("Model Development", ["Trained four TF-IDF baseline models.",
                           "Fine-tuned BanglaBERT on a Colab T4 GPU (56 minutes)."]),
    ("Reliability Tests", ["Ran shortcut (masking) tests and calibration analysis."]),
    ("System Design and Prototype", ["Drew the workflow, activity and use case diagrams.",
                                     "Built a Streamlit prototype with verdict, confidence and word highlights."]),
])

cur = replace_instruction("Results Obtained")
cur.caption(f"Table 2: Results on the test set ({ns['test']['rows']:,} unseen articles)")
rows = [["Model", "Accuracy", "Precision (Fake)", "Recall (Fake)", "Macro-F1", "ROC-AUC"]]
for m in ["Logistic Regression", "Linear SVM", "Random Forest", "Complement Naive Bayes"]:
    r = A.loc[m]
    rows.append([m, pct(r.accuracy), pct(r.precision_fake), pct(r.recall_fake), f3(r.macro_f1), f3(r.roc_auc)])
rows.append(["**BanglaBERT**", f"**{pct(BT['accuracy'])}**", f"**{pct(BT['precision_fake'])}**",
             f"**{pct(BT['recall_fake'])}**", f"**{f3(BT['macro_f1'])}**", f"**{f3(BT['roc_auc'])}**"])
cur.table(rows, [1.9, 0.85, 0.9, 0.85, 0.8, 0.8], align="lccccc", size=20)
lo, lm = L4["LR original"], L4["LR masked test only (sources+bylines+dates)"]
bo, bm = L4["BanglaBERT original"], L4["BanglaBERT masked test only (sources+bylines+dates)"]
cal = bb["calibration"]
ticks(cur, [
    f"BanglaBERT is the best model: {pct(BT['accuracy'])} accuracy and {f3(BT['macro_f1'])} macro-F1, compared "
    f"with {f3(LR.macro_f1)} for the best baseline (Logistic Regression).",
    f"BanglaBERT’s confidence is well calibrated (ECE {cal['ece_before']:.3f}, and {cal['ece_after']:.3f} after "
    "temperature scaling).",
    f"Shortcut test: when publisher names, bylines and dates are masked, BanglaBERT drops from {f3(bo['macro_f1'])} "
    f"to {f3(bm['macro_f1'])} macro-F1, while Logistic Regression only drops from {f3(lo['macro_f1'])} to "
    f"{f3(lm['macro_f1'])}. BanglaBERT partly relies on news-agency bylines; this will be fixed in Phase II.",
    "The prototype runs in real time and highlights the words that push a prediction towards Fake or Real.",
], left=720)

# ================================================================== 5. CHALLENGES (fill + extend table)
ch = [
    ("Duplicate and leaked articles between the provided train and test splits.",
     "Removed duplicates and made a new split with zero overlap."),
    ("Noisy labels (identical articles with both labels).",
     "Removed contradictory articles; secondary dataset used only for checking."),
    ("Class imbalance (only 15.7% fake).",
     "Class-weighted training; macro-F1 as the main metric."),
    ("The default tokenizer splits Bangla words.",
     "Wrote a Bangla-aware tokenizer and used the BanglaBERT normaliser."),
    ("Limited GPU for BanglaBERT training.",
     "Used Colab T4 GPU with mixed precision and checkpoints."),
]
replace_instruction("Challenges Faced:")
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
    ("Retrain BanglaBERT without source names, bylines and dates.", "12-26"),
    ("Apply SHAP and LIME to BanglaBERT and compare them.", "01-27"),
    ("Test the model on recent fact-checked Bangla news.", "02-27"),
    ("Integrate BanglaBERT with SHAP/LIME into the web app and deploy it.", "03-27"),
    ("Final evaluation and report writing.", "04-27"),
]
replace_instruction("Next Steps:")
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
replace_instruction("Updated Timeline:")
EST, ACT = "0070C0", "70AD47"
plan = {  # task: (estimated weeks, actual weeks so far)
    1: ((6, 8), (6, 9)),
    2: ((8, 13), (9, 12)),
    3: ((12, 19), (11, 12)),
    4: ((16, 23), (11, 12)),
}
TASK_NAMES = {1: "Data Preparation", 2: "Model Development", 3: "Reliability & XAI", 4: "Web App & Report"}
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
    p = r_est.cells[0].paragraphs[-1]
    if TASK_NAMES[task] not in r_est.cells[0].text:
        nb = OxmlElement("w:br"); rr = OxmlElement("w:r"); rr.append(rpr(18)); rr.append(nb); p._p.append(rr)
        add_runs(p._p, TASK_NAMES[task], 18)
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
cur.bullets(["Personal laptop (Windows 11)", "Google Colab NVIDIA T4 GPU (free tier) for BanglaBERT"])
cur.sub("Software and Platforms")
cur.bullets(["Python, pandas, NumPy, scikit-learn, Matplotlib (data processing and baselines)",
             "PyTorch, Hugging Face Transformers, BanglaBERT (deep learning)",
             "SHAP, LIME (explainability)",
             "Streamlit (web application)",
             "Google Colab, Jupyter Notebook, VS Code (development)"])
cur.sub("Team Role")
cur.bullets(["Rayhan Bhuyan (single member): data preparation, modelling, evaluation, web application and "
             "documentation."])

# ================================================================== 9. PM & FINANCE
cur = replace_instruction("Project Management and Financial Analysis:")
cur.table([["Category", "Estimated Cost (BDT)"],
           ["Laptop (already owned)", "0"],
           ["Software, libraries and datasets (open source)", "0"],
           ["Google Colab GPU (free tier)", "0"],
           ["Internet (4 months)", "3,200"],
           ["Printing and binding", "600"],
           ["**Total**", "**3,800**"]],
          [4.0, 1.8], align="lc")
cur.sub("Project Management Approach")
cur.bullets(["Weekly planning and progress review with the supervisor",
             "Separate, reproducible scripts and notebooks with a fixed random seed",
             "Model checkpoints so that interrupted Colab sessions can resume"])

# ================================================================== 10. FUTURE CONSIDERATIONS
cur = replace_instruction("Future Considerations:")
cur.bullets([
    "Long articles (19% exceed 512 tokens) may be handled with head-and-tail truncation or chunking.",
    "A manual review of some labels (e.g. debunking articles labelled Fake) may improve data quality.",
    "A Bangla mobile app or browser extension could be explored.",
    "Outputs will be shown as decision support with a disclaimer, since a wrong “Fake” label can harm a "
    "publisher’s reputation.",
])

# ================================================================== 11. CONCLUSION
cur = replace_instruction("Conclusion:")
cur.body("Phase I of the project “" + TITLE + "” has built a working foundation for the system. A public Bangla "
         "fake news dataset was audited and cleaned, and a leakage-free split of 55,398 articles was created. Four "
         f"TF-IDF baselines were trained, the best reaching {pct(LR.accuracy)} accuracy, and BanglaBERT was "
         f"fine-tuned, reaching {pct(BT['accuracy'])} accuracy and a macro-F1 of {f3(BT['macro_f1'])} with well "
         "calibrated confidence. A shortcut test showed that BanglaBERT partly depends on news-agency bylines, "
         "which gives a clear direction for Phase II. The workflow, activity and use case diagrams were designed, "
         "and a web prototype already shows the verdict, its confidence and the words that influenced it. In "
         "Phase II, BanglaBERT will be retrained without source cues, explained with SHAP and LIME, and "
         "integrated into the final web application.")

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
    "H. M. Shibu, S. Datta, M. S. Miah, N. Sami, M. S. Chowdhury, and M. S. Islam, “From scarcity to "
    "capability: Empowering fake news detection in low-resource languages with LLMs,” in Proc. 1st Workshop on "
    "Natural Language Processing for Indo-Aryan and Dravidian Languages (IndoNLP), 2025. Dataset "
    "(BanFakeNews-2.0): Mendeley Data, doi: 10.17632/kjh887ct4j.1.",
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
cur.bullets(["Source code: code/01_data_prep.py, code/02_eda.py, code/03_baselines.py, "
             "code/05_banglabert_analysis.py",
             "Notebook with all Phase-I results: notebooks/BanglaFake_Full_Pipeline.ipynb",
             "Web prototype: app/app.py"])

heading("Research Design/ Prototype Design").paragraph_format.keep_with_next = True
# template back page: drop the empty lines / breaks before it and start it on a new page
back = heading("FINAL YEAR DESIGN PROJECT")._p
prev = back.getprevious()
while prev is not None and prev.tag == W("p") and not ptext(prev) and not prev.findall(".//" + W("drawing")):
    pp = prev.getprevious(); prev.getparent().remove(prev); prev = pp
docx.text.paragraph.Paragraph(back, d).paragraph_format.page_break_before = True

OUT.parent.mkdir(exist_ok=True)
d.save(str(OUT))
print("saved", OUT)
