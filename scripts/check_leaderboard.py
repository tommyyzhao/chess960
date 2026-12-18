"""Offline smoke check with a local Chrome installation and Playwright."""

import json
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1] / "leaderboard"
payload = json.loads((root / "data.json").read_text())
rated = [m for m in payload["models"] if m["elo"] is not None]
with sync_playwright() as api:
    browser = api.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("https://**/*", lambda route: route.abort())
    page.goto((root / "index.html").as_uri())
    page.wait_for_selector("#models-table .model-row")
    rows = page.locator("#models-table .model-row:not(.is-engine)")
    assert rows.count() == len(rated)
    leader = max(rated, key=lambda r: r["elo"])
    games = [
        e["game"]
        for e in payload["games"]
        if e["game"]["position_id"] != 518
        and leader["name"] in (e["game"]["white_name"], e["game"]["black_name"])
    ]
    starts = {g["position_id"] for g in games}
    provisional = len(games) < 20 or len(starts) < 4
    assert rows.first.locator(".col-rank").inner_text() == (
        "1*" if provisional else "1"
    )
    rows.first.click()
    assert "Shuffled starts" in page.locator("#models-table").inner_text()
    assert "Officially rated" not in page.locator("body").inner_text()
    page.locator("#models-table [data-col=name]").click()
    page.locator("#provider-filters button").nth(1).click()
    assert 0 < rows.count() < len(rated)
    page.set_viewport_size({"width": 375, "height": 780})
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    assert not errors, errors
    browser.close()
print("Leaderboard checks passed")
