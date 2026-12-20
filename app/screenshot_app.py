"""
Takes report screenshots of the running Streamlit app (uses the installed Microsoft Edge).
Start the app first:  .venv/Scripts/streamlit run app/app.py --server.port 8599 --server.headless true
Then run:             .venv/Scripts/python app/screenshot_app.py
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "diagrams"
URL = "http://localhost:8599"


def analyze(page, example):
    page.goto(URL)
    page.get_by_text("Analyze").wait_for(timeout=60000)
    page.locator("[data-testid='stSelectbox']").click()
    page.get_by_role("option", name=example).click()
    page.wait_for_timeout(1500)
    page.get_by_role("button", name="Analyze").click()
    page.get_by_text("Verdict", exact=True).wait_for(timeout=30000)
    page.wait_for_timeout(1500)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1400, "height": 1750}, device_scale_factor=1.5)

    page.goto(URL)
    page.get_by_text("Analyze").wait_for(timeout=60000)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / "app_1_home.png"), full_page=True)

    analyze(page, "Example B")
    page.screenshot(path=str(OUT / "app_2_fake_result.png"), full_page=True)

    analyze(page, "Example A")
    page.screenshot(path=str(OUT / "app_3_real_result.png"), full_page=True)

    page.goto(URL)
    page.get_by_text("Analyze").wait_for(timeout=60000)
    page.get_by_label("News text (সংবাদ)").fill("This is an English sentence, not Bangla news.")
    page.get_by_role("button", name="Analyze").click()
    page.get_by_text("does not look like Bangla").wait_for(timeout=30000)
    page.screenshot(path=str(OUT / "app_4_validation_error.png"), full_page=False)
    browser.close()
print("screenshots saved to", OUT)
