"""Exercise the sample and an optional pinned DVC output in offline browsers."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

import plots

ROOT = Path(__file__).resolve().parent
REVISION = "0339d6c309ffcc40c02b1a79460996a2e20e391e"
NAMES = ["loss.png", "validation.svg", "changes.pdf"]


def exercise(browser, path, originals, revision, width):
    files = [originals / name for name in NAMES]
    expected = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    context = browser.new_context(
        viewport={"width": width, "height": 850}, offline=True, accept_downloads=True
    )
    errors = []
    page = context.new_page()
    page.set_default_timeout(6000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            errors.append(r.url[:120])
            if r.url.startswith(("http:", "https:", "ws:", "wss:"))
            else None
        ),
    )
    page.on(
        "console", lambda m: errors.append(m.text[:240]) if m.type == "error" else None
    )
    page.goto(path.as_uri())
    loc = page.locator
    cards = loc(".file")
    note = loc("#note")
    export = loc("#export")

    def selected(i):
        assert loc("#filename").inner_text() == NAMES[i]
        assert cards.nth(i).get_attribute("aria-pressed") == "true"
        assert loc("#digest").text_content() == expected[NAMES[i]]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        loc("#image").evaluate("img => img.decode()")
        assert loc("#image").evaluate("img => img.naturalWidth > 1000")

    assert cards.count() == 3 and export.is_disabled(), errors
    assert loc("#revision").text_content() == revision
    selected(0)
    loc("#zoom").click()
    assert loc("#viewer").evaluate("v => v.scrollWidth > v.clientWidth")
    loc("#zoom").click()
    comments = ["Check epoch 6.", "F1 rose again.\nWhy?", "Both pages 📊"]
    note.fill("x" * 2001)
    cards.first.press("ArrowRight")
    selected(1)
    assert export.is_disabled() and note.input_value() == ""
    note.fill(comments[1])
    cards.nth(1).press("Home")
    assert note.input_value() == "x" * 2001 and export.is_disabled()
    note.fill(comments[0])
    cards.last.click()
    selected(2)
    assert loc("#prev").is_disabled()
    first = loc("#image").get_attribute("src")
    note.fill(comments[2])
    loc("#next").click()
    selected(2)
    assert loc("#next").is_disabled() and loc("#page").inner_text() == "Page 2 of 2"
    assert (
        first != loc("#image").get_attribute("src")
        and note.input_value() == comments[2]
    )
    loc("#prev").click()
    assert note.input_value() == comments[2]
    cards.nth(1).click()
    assert note.input_value() == comments[1] and loc("#paging").is_hidden()
    note.fill("")
    assert loc("#note-count").text_content() == "2 notes"
    note.fill(comments[1])
    with page.expect_download() as download:
        export.click()
    with TemporaryDirectory() as tmp:
        result = Path(tmp) / "notes.json"
        download.value.save_as(result)
        assert json.loads(result.read_bytes()) == {
            "format": "dvc-plots/1",
            "revision": revision,
            "plots": expected,
            "notes": [
                {"id": name, "note": text} for name, text in zip(NAMES, comments)
            ],
        }
        assert plots.check_notes(files, revision, result) == 3
    assert not errors, errors
    context.close()
    print(browser.browser_type.name, width, path.name, "3 file notes verified offline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium-only", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    if bool(args.snapshot) != bool(args.revision):
        parser.error("Pass --snapshot and --revision together.")
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        for engine in (
            [pw.chromium] if args.chromium_only else [pw.chromium, pw.firefox]
        ):
            browser = engine.launch()
            exercise(browser, ROOT / "plots.html", ROOT / "plots", REVISION, 1280)
            exercise(browser, ROOT / "plots.html", ROOT / "plots", REVISION, 375)
            if args.snapshot:
                target = Path(tmp) / (engine.name + ".html")
                paths = [str(args.snapshot / name) for name in NAMES]
                plots.main(
                    [
                        "build",
                        *paths,
                        "--revision",
                        args.revision,
                        "--output",
                        str(target),
                    ]
                )
                exercise(browser, target, args.snapshot, args.revision, 1024)
            browser.close()


if __name__ == "__main__":
    main()
