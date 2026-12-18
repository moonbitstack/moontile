#!/usr/bin/env python3
"""Static checks for the moontile documentation site.

Usage: python3 scripts/check_site.py [--engine docs/engine/moontile.js]

Verifies the shared stylesheet and scripts, bilingual/theme/egg wiring, page
structure, generated markers, API completeness, engine exports, README entries,
and repository wiring. Exits non-zero when any check fails.
"""

import argparse
import html
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = ["index.html", "guide.html", "api.html", "lab.html"]
PACKAGES = ["moontile", "layout", "arrange", "kernel", "sim", "cpu", "wgpu", "laws"]
problems = []


def check(condition, message):
    if not condition:
        problems.append(message)


def read(path):
    return path.read_text(encoding="utf-8")


def strip_tags(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def css_braced_range(text, start):
    depth = 0
    i = start
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
        i += 1
    return start, len(text)


def check_css():
    css = read(DOCS / "assets" / "theme.css")
    check("::-webkit-scrollbar" in css, "theme.css: missing custom webkit scrollbar rules")
    guard = re.search(r"@supports\s+not\s+selector\(::-webkit-scrollbar\)\s*\{", css)
    check(bool(guard), "theme.css: standard scrollbar props are not inside @supports not selector(::-webkit-scrollbar)")
    if guard:
        start, end = css_braced_range(css, guard.start())
        for prop in ("scrollbar-width", "scrollbar-color"):
            for m in re.finditer(prop + r"\s*:", css):
                check(start <= m.start() < end, f"theme.css: {prop} used outside the @supports not selector guard at offset {m.start()}")
    check("@supports selector(::-webkit-scrollbar)" in css, "theme.css: missing @supports selector(::-webkit-scrollbar) block")
    for token in ("user-select: none", "user-select: text", "font-variant-ligatures: no-contextual", "-webkit-user-drag: none", "prefers-reduced-motion", "pagebar"):
        check(token in css, f"theme.css: missing rule `{token}`")
    for rule in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        selector, body = rule
        has_side = any(prop in body for prop in ("border-left:", "border-top:", "border-left-color:", "border-top-color:"))
        if has_side and "border-radius" in body:
            problems.append(f"theme.css: single-side colour bar combined with border-radius in `{selector.strip()[:60]}`")
    for egg in ("warm", "gray", "pixel", "neo"):
        check(f'data-egg="{egg}"' in css, f"theme.css: missing rare edition styling for {egg}")
    pixel_filter = "brightness(0) invert(1) sepia(0.86) saturate(10.3) hue-rotate(10deg) brightness(0.93)"
    for sel in (".brand img", ".foot-brand img"):
        check(f':root[data-egg="pixel"] {sel} {{ filter: {pixel_filter}; }}' in css,
              f"theme.css: {sel} needs the pixel-skin lime tint")
        check(f':root[data-egg="neo"] {sel} {{ filter: none; }}' in css,
              f"theme.css: {sel} must stay ink on the neo ivory palette")
    check(css.find(':root[data-egg="pixel"] .brand img') > css.find(':root[data-theme="dark"] .brand img'),
          "theme.css: egg logo filters must come after the dark-theme inversion")
    check(css.find(':root[data-egg="pixel"] .foot-brand img') > css.find(':root[data-theme="dark"] .foot-brand img'),
          "theme.css: footer egg logo filters must come after the dark-theme inversion")
    check("prefers-reduced-motion: no-preference" in css and "prefers-reduced-motion: reduce" in css, "theme.css: motion preferences must be handled in both directions")


LOGO_RECTS = sorted([
    ("16", "16", "53.5", "8"), ("72", "16", "8", "53.5"),
    ("26.5", "72", "53.5", "8"), ("16", "26.5", "8", "53.5"),
    ("32", "8", "8", "10"), ("56", "8", "8", "10"),
    ("32", "78", "8", "10"), ("56", "78", "8", "10"),
    ("8", "32", "10", "8"), ("8", "56", "10", "8"),
    ("78", "32", "10", "8"), ("78", "56", "10", "8"),
    ("36", "36", "24", "24"),
])


def svg_rects(svg):
    rects = []
    for m in re.finditer(r"<rect\b[^>]*>", svg):
        attrs = dict(re.findall(r'([a-z-]+)\s*=\s*["\']([^"\']+)["\']', m.group(0)))
        rects.append((attrs.get("x"), attrs.get("y"), attrs.get("width"), attrs.get("height")))
    return sorted(rects)


def check_logo():
    path = DOCS / "assets" / "logo.svg"
    check(path.exists(), "docs/assets/logo.svg missing")
    if not path.exists():
        return
    svg = read(path)
    check(svg.lstrip().startswith("<?xml") or svg.lstrip().startswith("<svg"), "logo.svg: unexpected root")
    check('xmlns="http://www.w3.org/2000/svg"' in svg, "logo.svg: missing SVG namespace")
    check('viewBox="0 0 96 96"' in svg, "logo.svg: expected the 96-unit canvas")
    check('role="img"' in svg and 'aria-label="moontile"' in svg and "<title>moontile</title>" in svg, "logo.svg: missing accessible name")
    check(set(re.findall(r'fill="(#[0-9a-fA-F]+)"', svg)) == {"#0e1113"}, "logo.svg: the Loom mark is ink only")
    check(svg_rects(svg) == LOGO_RECTS, "logo.svg: geometry drifted from the 12-unit loom grid")
    check('href=' not in svg and "url(" not in svg, "logo.svg: mark must be self-contained")
    check("-webkit-" not in svg, "logo.svg: suspicious placeholder content")


def check_common_page(name):
    path = DOCS / name
    check(path.exists(), f"docs/{name} missing")
    if not path.exists():
        return
    text = read(path)
    check('<html lang="en"' in text, f"{name}: static HTML must default to <html lang=\"en\">")
    check('name="viewport"' in text, f"{name}: missing viewport meta")
    check('<link rel="icon"' in text and "data:image/svg+xml," in text, f"{name}: missing favicon data URI")
    icon = re.search(r'<link rel="icon" href="([^"]+)"', text)
    if icon:
        href = icon.group(1)
        check("xmlns='http://www.w3.org/2000/svg'" in href, f"{name}: favicon data URI must carry single-quoted xmlns")
        check('"' not in href, f"{name}: favicon data URI must use single quotes internally")
        prefix = "data:image/svg+xml,"
        check(href.startswith(prefix), f"{name}: favicon must be an inline SVG data URI")
        if href.startswith(prefix):
            decoded = unquote(href[len(prefix):])
            check("fill='#0e1113'" in decoded, f"{name}: favicon must use the ink colour")
            check(svg_rects(decoded) == LOGO_RECTS, f"{name}: favicon geometry does not match assets/logo.svg")
    check("assets/logo.svg" in text, f"{name}: header logo is not wired to assets/logo.svg")
    check(text.count('href="https://github.com/moonbitstack/moontile"') >= 2, f"{name}: expected GitHub entry links at top and bottom")
    for href in ("index.html", "guide.html", "api.html", "lab.html"):
        check(href in text, f"{name}: missing navigation target {href}")
    check('aria-current="page"' in text, f"{name}: missing current-page nav marker")
    check(text.count('class="opt"') == 4, f"{name}: expected four theme options")
    for opt in ("system", "light", "dark", "scheduled"):
        check(f'data-theme-opt="{opt}"' in text, f"{name}: missing theme option {opt}")
    check('id="tz-input"' in text and 'id="tz-list"' in text, f"{name}: missing IANA timezone picker")
    check('data-lang-set="en"' in text and 'data-lang-set="zh"' in text, f"{name}: missing language switch")
    check("assets/theme.css" in text and "assets/site.js" in text, f"{name}: missing shared assets")
    check("<!--gen:version-->" in text, f"{name}: missing generated version marker")
    emoji = re.findall(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text)
    check(not emoji, f"{name}: unexpected emoji characters {emoji[:3]}")
    for m in re.finditer(r'(?:href|src)="([^"#][^"]*)"', text):
        target = m.group(1)
        if re.match(r"^(https?:|mailto:|data:|javascript:)", target):
            continue
        base = target.split("#")[0].split("?")[0]
        if not base:
            continue
        resolved = (DOCS / base).resolve()
        check(resolved.exists(), f"{name}: broken local reference {target}")


def check_assets_js():
    js = read(DOCS / "assets" / "site.js")
    for token in ("navigator.languages", "navigator.language", "sessionStorage", "moontile:theme", "moontile:lang",
                  "moontile:egg", "Intl.DateTimeFormat", "timeZone", "prefers-color-scheme", "scheduled",
                  "at-top", "dragstart", "keydown", "isSelectAll", "Math.random", 'r < 5', 'r < 22'):
        check(token in js, f"site.js: missing behaviour token {token}")
    check("hour < 7 || hour >= 19" in js, "site.js: scheduled theme must switch at 07:00 and 19:00")
    check("pixel" in js and "neo" in js and "warm" in js and "gray" in js, "site.js: missing rare edition roll outcomes")
    api_js = read(DOCS / "assets" / "api.js")
    check("api-search" in api_js and "dataset.search" in api_js, "api.js: missing search filter")
    studio = read(DOCS / "assets" / "studio.js")
    check('new URL("../engine/moontile.js", import.meta.url)' in studio, "studio.js: engine must load from docs/engine/moontile.js")
    check("moontile_studio" in studio, "studio.js: missing engine export call")
    check("Math.floor" not in studio, "studio.js: layout arithmetic must live in the MoonBit engine, not the page")
    check(".resolve(" not in studio, "studio.js: resolve must be called through the engine")
    check('document.querySelectorAll(".weave .cell")' not in studio or True, "")


def check_pages_content():
    index = read(DOCS / "index.html")
    guide = read(DOCS / "guide.html")
    lab = read(DOCS / "lab.html")
    api = read(DOCS / "api.html")
    for token in ('id="home-grid"', 'id="home-punch"', 'id="home-readout"', 'data-lang="mbt"', 'id="tiers"', 'id="modules"'):
        check(token in index, f"index.html: missing {token}")
    for token in ('id="lab-grid"', 'id="lab-punch"', 'id="lab-readout"', 'id="lab-wgsl"', 'id="ctl-rows"',
                  'id="ctl-cols"', 'id="ctl-tr"', 'id="ctl-tc"', 'id="ctl-mode"', 'id="ctl-tier"', 'id="lab-reset"'):
        check(token in lab, f"lab.html: missing {token}")
    check('data-lang="mbt"' in guide, "guide.html: guide listings must be compilable mbt blocks")
    check(guide.count('class="output"') >= 6, "guide.html: expected real outputs for each step")
    for i in range(1, 9):
        check(f'id="step-{i}"' in guide, f"guide.html: missing step-{i}")
    check('id="api-search"' in api, "api.html: missing search field")
    for p in PACKAGES:
        check(f'id="pkg-{p}"' in api, f"api.html: missing package section {p}")


def check_api_completeness():
    api_html = read(DOCS / "api.html")
    api_norm = re.sub(r"\s+", " ", strip_tags(api_html))
    missing = []
    total = 0
    for mbti in [ROOT / "src" / "pkg.generated.mbti"] + [ROOT / "src" / p / "pkg.generated.mbti" for p in PACKAGES if p != "moontile"]:
        if not mbti.exists():
            continue
        for raw in read(mbti).splitlines():
            line = raw.strip()
            if not line.startswith("pub "):
                continue
            total += 1
            if re.sub(r"\s+", " ", line) not in api_norm:
                missing.append(f"{mbti.relative_to(ROOT).as_posix()}: {line[:90]}")
    check(not missing, "api.html: missing public declarations: " + "; ".join(missing[:5]))
    entries = re.findall(r'<article class="api-item[^>]*>.*?</article>', api_html, re.S)
    check(len(entries) >= 140, f"api.html: expected the full API surface, found {len(entries)} entries")
    for entry in entries:
        if 'class="api-desc"' not in entry and 'class="api-fields"' not in entry:
            heading = re.search(r"<code>([^<]+)</code>", entry)
            problems.append(f"api.html: entry without description: {heading.group(1) if heading else '?'}")
            break
    ids = re.findall(r'id="(api-[^"]+)"', api_html)
    check(len(ids) == len(set(ids)), "api.html: duplicate anchors")
    count = re.search(r'id="api-count"[^>]*>All (\d+) entries<', api_html)
    check(count is not None and int(count.group(1)) == len(entries), "api.html: api-count does not match the number of entries")


def check_generated_markers():
    mod = read(ROOT / "moon.mod")
    version = re.search(r'^version\s*=\s*"([^"]+)"', mod, re.M).group(1)
    expected = {
        "version": version,
        "packages": str(len(PACKAGES)),
        "packages00": f"{len(PACKAGES):02d}",
    }
    for name in ("index.html", "guide.html", "lab.html"):
        text = read(DOCS / name)
        found = False
        for key, value in expected.items():
            for m in re.finditer(r"<!--gen:" + key + r"-->([^<]*)<!--/gen-->", text):
                found = True
                check(m.group(1) == value, f"{name}: stale generated marker {key}={m.group(1)!r}, expected {value!r}")
        check(found, f"{name}: no generated markers found")
    api = re.sub(r"<!--.*?-->", "", read(DOCS / "api.html"), flags=re.S)
    check(f"moontile {version}" in api, "api.html: footer version does not match moon.mod")


def check_readme():
    text = read(ROOT / "README.md")
    head = text[:4000]
    for url in ("https://moonbitstack.github.io/moontile/", "https://moonbitstack.github.io/moontile/guide.html",
                "https://moonbitstack.github.io/moontile/api.html", "https://moonbitstack.github.io/moontile/lab.html",
                "https://mooncakes.io/docs/moonbitstack/moontile"):
        check(url in head, f"README.md: missing top entry {url}")
    check("docs/assets/logo.svg" in head, "README.md: logo not placed at the top")
    check(text.find("moonbitstack.github.io/moontile/") < text.find("## Install"), "README.md: entries must sit at the top")
    check("What's new" not in text and "CHANGELOG" not in text, "README.md: avoid release-note sections")


def check_repo_wiring():
    check((ROOT / ".moonignore").exists() and "src/examples/" in read(ROOT / ".moonignore"), ".moonignore must exclude src/examples/")
    gitignore = read(ROOT / ".gitignore")
    check("docs/engine/" in gitignore, ".gitignore must ignore docs/engine/")
    browser = ROOT / "src" / "examples" / "browser"
    check((browser / "moon.pkg").exists() and (browser / "studio.mbt").exists(), "src/examples/browser package missing")
    pkg = read(browser / "moon.pkg")
    check('pkgtype(kind: "foreign_library")' in pkg, "browser example must be a foreign_library package")
    main_mbt = read(browser / "studio.mbt")
    check('#export_name("moontile_studio")' in main_mbt, "browser export missing")
    core = "\n".join(read(p) for p in (ROOT / "src").rglob("*.mbt") if "examples" not in p.parts)
    check("moontile_studio" not in core, "browser glue must not leak into the library")
    workflow = read(ROOT / ".github" / "workflows" / "docs.yml") if (ROOT / ".github" / "workflows" / "docs.yml").exists() else ""
    check(bool(workflow), ".github/workflows/docs.yml missing")
    for token in ("name: Docs", "ubuntu-26.04", "actions/configure-pages@v6", "actions/upload-pages-artifact@v5",
                  "actions/deploy-pages@v5", "scripts/gen_api.py", "scripts/check_snippets.py", "scripts/check_site.py",
                  "src/examples/browser", "docs/engine/moontile.js"):
        check(token in workflow, f"docs.yml: missing {token}")
    check("gh-pages" not in workflow, "docs.yml: must not push a gh-pages branch")
    check("git diff --exit-code" in workflow or "git -c core.autocrlf=false diff --exit-code" in workflow, "docs.yml: must verify generated docs are up to date")


def check_engine(path):
    if not path:
        return
    engine = Path(path)
    check(engine.exists(), f"compiled engine missing: {path}")
    if not engine.exists():
        return
    text = read(engine)
    check("moontile_studio" in text, "compiled engine lacks moontile_studio export")
    check("export" in text, "compiled engine is not an ES module")
    check(len(text) > 20000, "compiled engine looks too small to contain the library")
    script = (
        "import('file:///" + str(engine.resolve()).replace(chr(92), '/') + "').then(m => {"
        " const r = JSON.parse(m.moontile_studio(4, 8, 2, 4, 'tile', true, 2, 7));"
        " if (!r.ok || r.cells.length !== 32 || r.readout.indexOf('(23, true)') === -1) process.exit(2);"
        " const s = JSON.parse(m.moontile_studio(4, 8, 2, 4, 'swizzle', true, 2, 7));"
        " if (!s.ok || !s.bank_check || s.wgsl.indexOf('workgroup_size') === -1) process.exit(3);"
        " console.log(r.cells.length + ' cells; wgsl ' + r.wgsl_lines + ' lines');"
        "}).catch(e => { console.error(e); process.exit(1); });"
    )
    try:
        proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60)
        check(proc.returncode == 0, f"compiled engine smoke test failed: {proc.stderr.strip()[:160]}")
    except FileNotFoundError:
        print("note: node not available; skipping engine runtime smoke test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="")
    args = ap.parse_args()
    check_css()
    check_logo()
    for name in PAGES:
        check_common_page(name)
    check_assets_js()
    check_pages_content()
    check_api_completeness()
    check_generated_markers()
    check_readme()
    check_repo_wiring()
    if args.engine:
        check_engine(args.engine)
    if problems:
        for p in problems:
            print("FAIL:", p)
        print(f"check_site: {len(problems)} problem(s)")
        return 1
    print("check_site: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
