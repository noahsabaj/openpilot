"""Exercise only the local Drive Lab server through an isolated Playwright context."""

from __future__ import annotations

import argparse
import http.server
import importlib.util
import json
import os
import threading
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

from .review import EXPERIMENTS, OUT


def validate(ok, reason):
    if not ok:
        raise ValueError(reason)


# The page tests an imported forecast itself. On the built-in forecasts it must agree with the stored Python result.
OVERLAP_PARITY = """()=>{
  const rows=STUDIES.E.cases.filter(r=>r.actors);
  const tests=rows.flatMap(r=>Object.entries(r.forecasts).map(([n,p])=>
    [r.case+' '+n, progress(p,r.observed)&&noOverlap(p,r.actors), r.diagnostics[n].clear_and_progress]));
  return {cases:rows.length, checked:tests.length, wrong:tests.filter(([,a,b])=>a!==b).map(t=>t[0])};
}"""


def check(base, profile):
    evidence = EXPERIMENTS / "viewer"
    evidence.mkdir(exist_ok=True, parents=True)
    issues = []
    requests = []
    stats = {}
    local = base + "results/review/index.html"
    with sync_playwright() as p:
        path = Path(os.getenv("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"))
        browser = p.chromium.launch(
            executable_path=str(path) if path.exists() else None,
            headless=True,
            args=["--disable-background-networking", "--disable-default-apps"],
        )
        try:
            tab = browser.new_page(viewport={"width": 1440, "height": 980}, device_scale_factor=1)
            tab.set_default_timeout(45000)
            tab.on("pageerror", lambda ex: issues.append(str(ex)))
            tab.on(
                "requestfailed",
                lambda req: issues.append("request failed " + req.url) if (req.failure or "") != "net::ERR_ABORTED" else None,
            )
            tab.on("request", lambda req: requests.append(req.url))
            tab.on("response", lambda r: issues.append(str(r.status) + " " + r.url) if r.status >= 400 else None)
            tab.goto(local)
            tab.locator("#activeCam").get_by_text("REAR LEFT").wait_for()
            validate(not tab.locator("#issue").is_visible(), "error banner")
            tab.screenshot(path=evidence / "wide.png")
            stats["recordings"] = tab.locator("#recording option").count()
            stats["camera_views"] = tab.locator("#views button").count()
            validate(stats["recordings"] == 3 and stats["camera_views"] == 7, "incorrect recording counts")
            for i in range(3):
                tab.select_option("#recording", index=i)
                tab.wait_for_function(
                    "() => document.querySelector('#caption').textContent.startsWith(document.querySelector('#recording').value)"
                )
                for n in range(7):
                    b = tab.locator("#views button").nth(n)
                    b.click()
                    tab.wait_for_function(
                        "i=>document.querySelectorAll('#views button')[i].getAttribute('aria-pressed')==='true'", arg=n
                    )
            tab.select_option("#range", "15")
            tab.select_option("#track", index=1)
            validate("m away" in tab.locator("#trackInfo").inner_text(), "missing track detail")
            tab.select_option("#range", "35")
            for name in ("boxes", "truth", "uncertainty"):
                tab.locator("#" + name).click()
            tab.focus("#timeline")
            tab.keyboard.press("Home")
            tab.wait_for_function("()=>document.querySelector('#stamp').textContent.startsWith('0.0')")
            tab.select_option("#rate", "10")
            tab.click("#play")
            tab.wait_for_function("()=>Number(document.querySelector('#timeline').value)>=3")
            tab.click("#play")
            for id in ("zone", "category", "compare"):
                field = tab.locator("#" + id)
                for j in range(field.locator("option").count()):
                    field.select_option(index=j)
            tab.locator("#depth").screenshot(path=evidence / "coverage.png")
            stats["scenarios"] = tab.locator("#matrix button").count()
            validate(stats["scenarios"] == (2 if profile == "draft" else 140), "incomplete simulation results")
            tab.locator("#matrix button").last.click()
            validate(int(tab.locator("#case").input_value()) == stats["scenarios"] - 1, "case selection")
            tab.select_option("#case", index=0)
            tab.focus("#inspectTime")
            tab.keyboard.press("Home")
            validate(tab.locator("#inspectValue").inner_text() == "0.0 s", "simulation timeline")
            tab.keyboard.press("End")
            validate(tab.locator("#inspectValue").inner_text() != "0.0 s", "simulation endpoint")
            tab.locator("#forecastPanel summary").click()
            validate(tab.locator("#paths tr").count() == 6, "original forecast rows")
            if tab.locator("#newRoads").is_visible():
                validate(tab.locator("#additional tr").count() == 6, "additional forecast rows")
            tab.locator("#forecastPanel summary").click()
            if profile != "draft":
                tab.select_option("#compare", "sim")
                stats["case_shortcuts"] = tab.locator("#focusCases button").count()
                validate(stats["case_shortcuts"] == 3, "missing failures")
                for reason in ("Stop duration", "Turn timeout", "Pedestrian crossing"):
                    tab.get_by_role("button", name=reason, exact=True).click()
                    validate(tab.locator("#outcomes .miss").count() == 1, "wrong failure selection")
                if tab.locator("#conditionStudy").is_visible():
                    tab.locator("#conditionStudy summary").click()
                    validate(tab.locator("#sensitivity tr").count() == 4, "wrong sensitivity cells")
                    tab.locator("#conditionStudy").screenshot(path=evidence / "matched-conditions.png")
                    tab.locator("#conditionStudy summary").click()
            tab.locator("#sim").screenshot(path=evidence / "simulation.png")
            if profile != "draft":
                stats["videos"] = tab.locator('#clip option:not([value="incident"])').count()
                stats["diagnostic_videos"] = tab.locator('#clip option[value="incident"]').count()
                if stats["diagnostic_videos"]:
                    tab.select_option("#clip", "incident")
                    tab.wait_for_function(
                        "()=>document.querySelector('#film').currentTime>=4.19 && document.querySelector('#film').readyState>=2"
                    )
                    tab.wait_for_function("()=>document.querySelector('#trackMoment').textContent.includes('Pedestrian')")
                    tab.wait_for_function(
                        "()=>!document.querySelector('#film').seeking && document.querySelector('#inspectValue').textContent.includes('4.2')"
                    )
                    tab.locator("#film").evaluate(
                        "e => e.requestVideoFrameCallback ? new Promise(resolve => { const done=()=>resolve(true); e.requestVideoFrameCallback(done); e.currentTime=4.251; setTimeout(done,1000); }) : true"
                    )
                    tab.locator("#film").evaluate("async el => { el.currentTime=3.8; await el.play() }")
                    tab.wait_for_function("()=>document.querySelector('#film').currentTime>4.3")
                    tab.locator("#film").evaluate("el => {el.pause();el.currentTime=4.25}")
                    tab.wait_for_function(
                        "()=>!document.querySelector('#film').seeking && document.querySelector('#film').readyState>=3"
                    )
                    tab.wait_for_function(
                        "()=>document.querySelector('#trackMoment').textContent.includes('4.2 s') && document.querySelector('#inspectValue').textContent.includes('4.2 s')"
                    )
                    tab.locator(".scenario").screenshot(path=evidence / "crossing.png")
                validate(stats["videos"] == 7, "missing trials")
                for v in range(stats["videos"]):
                    tab.select_option("#clip", index=v)
                    tab.wait_for_function('()=>document.querySelector("#film").readyState>=1')
                    duration = tab.locator("#film").evaluate("el=>el.duration")
                    validate(duration > 0, "video cannot play")
                    tab.locator("#film").evaluate("el=>el.currentTime=el.duration/2")
                    tab.wait_for_function('()=>document.querySelector("#film").readyState>=2')
                    tab.locator("#film").evaluate("el => el.play()")
                    tab.wait_for_function("v=>document.querySelector('#film').currentTime > v", arg=duration / 2 + 0.08)
                    tab.locator("#film").evaluate("el => el.pause()")
            links = tab.locator("a").evaluate_all("els=>els.map(a=>a.href)")
            stats["local_links"] = len([x for x in links if x.startswith(base)])
            for link in set(links):
                if link.startswith(base) and "#" not in link:
                    with urllib.request.urlopen(urllib.request.Request(link, method="HEAD"), timeout=6) as r:
                        validate(r.status == 200, "broken report link")
            for w, h in [(1280, 800), (960, 820), (768, 1024), (390, 860), (360, 740)]:
                tab.set_viewport_size({"width": w, "height": h})
                tab.evaluate("window.scrollTo(0,0)")
                validate(tab.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), f"overflow at {w}")
                if w in (390, 960):
                    tab.screenshot(path=evidence / ("width-" + str(w) + ".png"))
            if (OUT / "research.js").is_file():
                tab.set_viewport_size({"width": 1440, "height": 980})
                tab.goto(base)
                tab.locator('a[href="results/review/index.html"]').first.wait_for()
                tab.wait_for_function('()=>document.querySelectorAll(".research-card").length>=10')
                stats["prior_reports"] = tab.locator(".research-card").count()
                tab.locator('nav a[href="#method"]').click()
                tab.locator("#researchSection").wait_for()
                stats["source_links"] = tab.locator("#researchSection a").count()
                for href in tab.locator("#researchSection a").evaluate_all("els=>els.map(a=>a.href)"):
                    if href.startswith(base):
                        with urllib.request.urlopen(urllib.request.Request(href, method="HEAD"), timeout=6) as r:
                            validate(r.status == 200, "existing evidence link failed")
                tab.locator('nav a[href="#surround"]').click()
                tab.locator("#surround").wait_for()
                tab.wait_for_function('()=>document.querySelector("#rigVideo").readyState>=2')
                tab.screenshot(path=evidence / "surround.png")
                overlap = tab.evaluate(OVERLAP_PARITY)
                stats["overlap_checks"] = overlap["checked"]
                validate(overlap["cases"] == 20 and not overlap["wrong"], f"viewer overlap test differs from the scorer: {overlap}")
                for width in (1440, 848, 600, 390, 360):
                    tab.set_viewport_size({"width": width, "height": 900})
                    validate(
                        tab.evaluate('document.querySelector("header").scrollWidth<=innerWidth+1'), f"header overflow at {width}"
                    )
                tab.locator('nav a[href="results/review/index.html"]').click()
                tab.locator("#activeCam").get_by_text("REAR LEFT").wait_for()
                validate(not tab.locator("#issue").is_visible(), "review returned an error")
            validate(all(s.startswith(base) or s.startswith("data:") for s in requests), "external network request")
            validate(not issues, issues)
            stats["issues"] = issues
            stats["profile"] = profile
            (evidence / ("qa-" + profile + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
            print(stats)
        finally:
            browser.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("local_preview", OUT / "launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), module.Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            check("http://127.0.0.1:" + str(httpd.server_port) + "/", "draft" if args.draft else "final")
        finally:
            httpd.shutdown()
            thread.join()
