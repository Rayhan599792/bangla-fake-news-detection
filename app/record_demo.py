"""
Records a captioned demo video of the live web app (no voice; on-screen captions explain each step).

Run:    .venv/Scripts/python app/record_demo.py
Output: report/demo_video.webm  (about 2 minutes, 1280x800)
"""
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "https://bangla-fake-news-detection.streamlit.app/"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "demo_video.webm"   # converted to demo_video.mp4 for upload
TMP = ROOT / "report" / "_video_tmp"
W, H = 1280, 800

CAPTION_JS = """
([title, text]) => {
  let box = document.getElementById('demo-caption');
  if (!box) {
    box = document.createElement('div');
    box.id = 'demo-caption';
    box.style.cssText = 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);z-index:2147483647;' +
      'max-width:900px;width:max-content;background:rgba(20,24,33,.92);color:#fff;border-radius:12px;' +
      'padding:14px 24px;font:500 20px/1.4 "Segoe UI",Arial,sans-serif;box-shadow:0 6px 24px rgba(0,0,0,.35);' +
      'text-align:center;transition:opacity .3s';
    document.body.appendChild(box);
  }
  if (!text && !title) { box.style.opacity = 0; return; }
  box.style.opacity = 1;
  box.innerHTML = (title ? '<div style="font-size:13px;letter-spacing:.12em;text-transform:uppercase;' +
    'color:#f9a26c;margin-bottom:4px">' + title + '</div>' : '') + text;
}
"""

TITLE_JS = """
([show]) => {
  let s = document.getElementById('demo-title');
  if (!show) { if (s) s.remove(); return; }
  s = document.createElement('div'); s.id = 'demo-title';
  s.style.cssText = 'position:fixed;inset:0;z-index:2147483647;background:#141821;color:#fff;display:flex;' +
    'flex-direction:column;align-items:center;justify-content:center;font-family:"Segoe UI",Arial,sans-serif;' +
    'text-align:center;padding:40px';
  s.innerHTML = show;
  document.body.appendChild(s);
}
"""

INTRO = ('<div style="font-size:16px;letter-spacing:.14em;color:#f9a26c;text-transform:uppercase">'
         'FYDP Phase-I Demo</div>'
         '<div style="font-size:40px;font-weight:700;margin:14px 0 18px;max-width:900px;line-height:1.25">'
         'Reliable and Explainable Deep Learning for Bangla Fake News Detection</div>'
         '<div style="font-size:20px;opacity:.85">Rayhan Bhuyan &middot; Dept. of CSE, Daffodil International '
         'University</div>'
         '<div style="font-size:17px;opacity:.65;margin-top:8px">Supervisor: Muhammed Masum Bakaul &middot; '
         'Co-supervisor: Tapasy Rabeya</div>')

OUTRO = ('<div style="font-size:34px;font-weight:700;margin-bottom:22px">Thank you</div>'
         '<div style="font-size:19px;line-height:1.9;opacity:.9">'
         'Live demo: bangla-fake-news-detection.streamlit.app<br>'
         'Code: github.com/Rayhan599792/bangla-fake-news-detection<br>'
         '<span style="opacity:.75">Phase II: BanglaBERT with SHAP &amp; LIME explanations</span></div>')

ENGLISH = ("Scientists have discovered a new planet made entirely of chocolate, according to a viral post "
           "shared on social media yesterday by thousands of users around the world.")


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        ctx = b.new_context(viewport={"width": W, "height": H}, record_video_dir=str(TMP),
                            record_video_size={"width": W, "height": H})
        pg = ctx.new_page()
        pg.goto(URL, timeout=180000)

        def caption(text="", title=""):
            pg.evaluate(CAPTION_JS, [title, text])

        def card(html):
            pg.evaluate(TITLE_JS, [html])

        card(INTRO)
        # wait for the app (wake it if it is sleeping) while the title card is shown
        fr = None
        for _ in range(120):
            wake = pg.get_by_role("button", name="Yes, get this app back up!")
            if wake.count():
                wake.click()
            for f in pg.frames:
                try:
                    if f.get_by_role("button", name="Analyze").count():
                        fr = f
                        break
                except Exception:
                    pass
            if fr:
                break
            pg.wait_for_timeout(2000)
        assert fr, "app did not load"
        pg.wait_for_timeout(5000)
        card("")

        def wait(ms):
            pg.wait_for_timeout(ms)

        def scroll(dy, steps=12):
            pg.mouse.move(W * 0.62, H * 0.5)
            for _ in range(steps):
                pg.mouse.wheel(0, dy / steps)
                wait(70)

        def top():
            scroll(-4000, 20)

        def choose(name):
            fr.locator("[data-testid='stSelectbox']").click()
            wait(600)
            pg.keyboard.type(name, delay=60)
            wait(500)
            pg.keyboard.press("Enter")
            wait(1500)

        def analyze():
            fr.get_by_role("button", name="Analyze").click()
            wait(3000)

        # 1. overview
        caption("A web app that tells whether a Bangla news article is <b>fake or real</b> "
                "and shows <b>which words</b> pushed the decision.", "Overview")
        wait(5500)
        caption("Phase-I model: TF-IDF + Logistic Regression, trained on 38,778 articles of a cleaned, "
                "leakage-free BanFakeNews-2.0 split (test macro-F1 0.899).", "Model")
        wait(6000)

        # 2. fake example
        caption("Step 1: choose a <b>fake</b> article from the unseen test set.", "Fake news example")
        wait(2500)
        choose("Example B")
        wait(2500)
        caption("Click <b>Analyze</b>. The input is checked first: not empty, mostly Bangla, at least 15 words.",
                "Fake news example")
        wait(3500)
        analyze()
        scroll(430)
        caption("Verdict: <b style='color:#f9a26c'>FAKE</b> with 96% confidence. "
                "The dataset label is also Fake, so the model is correct.", "Result")
        wait(6500)
        caption("Each word is coloured by its contribution: <b style='color:#f9a26c'>orange</b> pushes towards "
                "Fake, <b style='color:#7fb5f0'>blue</b> towards Real. Darker means stronger.", "Explanation")
        wait(7000)
        scroll(330)
        caption("Words like ‘troll’, ‘viral’ and ‘no truth’ are typical of hoax stories. "
                "The district name ‘Noakhali’ also gets a high weight, a regional bias that "
                "explainability helps us find.", "What the model learned")
        wait(8500)

        # 3. real example
        top()
        caption("Step 2: now a <b>real</b> news article.", "Real news example")
        wait(2500)
        choose("Example A")
        wait(2000)
        analyze()
        scroll(430)
        caption("Verdict: <b style='color:#7fb5f0'>REAL</b>. Mostly blue words: formal, factual news language.",
                "Result")
        wait(7000)

        # 4. input validation
        top()
        caption("Step 3: the model only works on Bangla, so other text is rejected.", "Input validation")
        wait(2500)
        choose("Write my own")
        fr.get_by_label("Headline").fill("A planet made of chocolate")
        wait(400)
        fr.get_by_label("News text").click()
        pg.keyboard.type(ENGLISH, delay=8)
        wait(1000)
        analyze()
        caption("The app explains the problem instead of giving a wrong answer.", "Input validation")
        wait(5500)

        # 5. next phase
        caption("Phase II: fine-tuned <b>BanglaBERT</b> (97.5% accuracy, 0.952 macro-F1) with <b>SHAP</b> and "
                "<b>LIME</b> explanations will replace this model.", "Next")
        wait(7000)
        caption("")
        card(OUTRO)
        wait(6000)

        video = pg.video
        ctx.close()
        b.close()
        OUT.parent.mkdir(exist_ok=True)
        shutil.move(video.path(), OUT)
    shutil.rmtree(TMP, ignore_errors=True)
    print("saved", OUT)


if __name__ == "__main__":
    main()
