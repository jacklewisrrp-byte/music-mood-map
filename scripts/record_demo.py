"""Record a short demo video. Start the API first: uvicorn src.api:app --port 8000"""
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "reports"
SIZE = {"width": 960, "height": 900}

with sync_playwright() as p:
    browser = p.chromium.launch()
    context = browser.new_context(viewport=SIZE, record_video_dir=str(OUT / "tmp"),
                                  record_video_size=SIZE)
    page = context.new_page()
    page.goto("http://127.0.0.1:8000/")
    page.wait_for_timeout(5000)
    for name in ("Calm", "Intense", "Instrumental", "Happy"):
        page.get_by_role("button", name=name).click()
        page.wait_for_timeout(3000)
        page.mouse.wheel(0, 500)
        page.wait_for_timeout(4000)
        page.mouse.wheel(0, -500)
        page.wait_for_timeout(1000)
    page.locator("#niche_quota").fill("0")
    page.locator("#niche_quota").dispatch_event("change")
    page.wait_for_timeout(2000)
    page.mouse.wheel(0, 500)
    page.wait_for_timeout(6000)
    for url in ("/health",):
        page.goto("http://127.0.0.1:8000" + url)
        page.wait_for_timeout(5000)
    video = page.video.path()
    context.close()
    browser.close()
    shutil.move(video, OUT / "demo.webm")
    shutil.rmtree(OUT / "tmp")
