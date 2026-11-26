"""Render repository Markdown docs into a dark, syntax-highlighted HTML page.

Two outputs are produced by default:

* one HTML per Markdown file (``docs/architecture.md`` -> ``docs/architecture.html``)
* one merged single-page reader (``docs/labscribe.html``) that stitches the
  architecture, SOP-graph proposal, occlusion calibration and related-work
  docs together with a table of contents and in-page cross-links.

Usage:
    python scripts/build_docs.py                       # all pages + merged page
    python scripts/build_docs.py docs/architecture.md  # specific pages only
    python scripts/build_docs.py --merge-only          # only docs/labscribe.html
"""

from __future__ import annotations

import html
import re
import sys
from datetime import date
from pathlib import Path

import markdown
from markdown.extensions.toc import slugify_unicode
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parents[1]

PAGE_TITLES = {
    "architecture.md": "LabScribe 原理与链路详解",
    "related-work.md": "相关方案调研",
    "README.md": "LabScribe",
}

TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'><rect width='64' height='64' rx='14' fill='%230d1117'/><text x='32' y='44' font-size='28' font-family='Arial' font-weight='bold' text-anchor='middle' fill='%2337d0b0'>LS</text></svg>" />
<title>{title}</title>
<style>
{css}
</style>
</head>
<body>
<main>
{body}
<footer>由 <code>scripts/build_docs.py</code> 从 <code>{source}</code> 生成</footer>
</main>
</body>
</html>
"""

CSS = """
:root { color-scheme: dark; }
body {
  margin: 0;
  padding: 32px 20px 64px;
  background: #0d1117;
  color: #c9d5e2;
  font: 16px/1.78 -apple-system, "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
  -webkit-font-smoothing: antialiased;
}
main { max-width: 880px; margin: 0 auto; }
h1, h2, h3, h4 { line-height: 1.35; color: #eef4fb; }
h1 { font-size: 29px; margin: 0 0 20px; }
h2 { font-size: 21px; margin: 38px 0 12px; padding-bottom: 6px; border-bottom: 1px solid #24303d; }
h3 { font-size: 17px; margin: 26px 0 8px; }
h4 { font-size: 15px; margin: 18px 0 6px; color: #9fb0c3; }
p { margin: 10px 0; }
a { color: #6cb6ff; text-decoration: none; }
a:hover { text-decoration: underline; }
hr { border: 0; border-top: 1px solid #24303d; margin: 30px 0; }
ul, ol { padding-left: 24px; }
li { margin: 3px 0; }
strong { color: #f2f7fd; }

blockquote {
  margin: 14px 0;
  padding: 10px 16px;
  background: #121b24;
  border-left: 3px solid #37d0b0;
  color: #bfd4e4;
}
blockquote p { margin: 0; }

table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 14px; }
th, td { border: 1px solid #24303d; padding: 7px 10px; text-align: left; vertical-align: top; }
th { background: #161f29; color: #eaf2fa; }
tr:nth-child(even) td { background: #101720; }

code {
  font-family: Consolas, "Cascadia Code", Menlo, monospace;
  font-size: 0.88em;
  background: #18222d;
  color: #a9e6d4;
  padding: 2px 5px;
  border-radius: 4px;
}
pre {
  margin: 14px 0;
  padding: 14px 16px;
  background: #0a0f15;
  border: 1px solid #24303d;
  border-radius: 6px;
  overflow-x: auto;
  font-size: 13px;
  line-height: 1.62;
}
pre code { background: none; padding: 0; color: inherit; font-size: 13px; }

img { max-width: 100%; display: block; margin: 16px auto; border: 1px solid #24303d; border-radius: 4px; }

footer {
  max-width: 880px;
  margin: 42px auto 0;
  padding-top: 12px;
  border-top: 1px solid #24303d;
  color: #7b8b9d;
  font-size: 13px;
}

@media print {
  body { background: #fff; color: #111; padding: 0; }
  h1, h2, h3, h4, strong { color: #000; }
  pre, code, table, blockquote { background: #f6f8fa; color: #111; border-color: #ddd; }
  a { color: #0b5cad; }
}
"""


def codehilite_css() -> str:
    formatter = HtmlFormatter(style="github-dark")
    rules = formatter.get_style_defs(".codehilite")
    return (
        rules
        + """
.codehilite { background: #0a0f15; }
.codehilite pre { margin: 0; padding: 0; border: 0; background: none; }
pre .codehilite, li .codehilite { background: #0a0f15; }
"""
    )


def _markdown() -> markdown.Markdown:
    return markdown.Markdown(
        extensions=[
            "fenced_code",
            "codehilite",
            "tables",
            "toc",
            "sane_lists",
            "attr_list",
        ],
        extension_configs={
            "codehilite": {"guess_lang": False, "css_class": "codehilite"},
            # Keep Chinese in anchors instead of the ASCII-only default slugs.
            "toc": {"toc_depth": "2-3", "permalink": False, "slugify": slugify_unicode},
        },
    )


def _title_of(source: Path, text: str) -> str:
    title = PAGE_TITLES.get(source.name)
    if not title:
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
    return title or source.stem


def render(source: Path) -> Path:
    text = source.read_text(encoding="utf-8")
    body = _markdown().convert(text)
    title = _title_of(source, text)
    page = TEMPLATE.format(
        title=html.escape(title),
        css=CSS + codehilite_css(),
        body=body,
        source=html.escape(source.name),
    )
    target = source.with_suffix(".html")
    target.write_text(page, encoding="utf-8")
    return target


# --------------------------------------------------------------------------
# Merged single-page reader
# --------------------------------------------------------------------------

MERGE_ORDER = [
    "architecture.md",
    "sop-graph.md",
    "occlusion-calibration.md",
    "related-work.md",
]

MERGE_SECTIONS = {
    "architecture.md": ("原理与链路详解", "五层架构、事件折叠、Agent 循环、数据集与评测"),
    "sop-graph.md": ("SOP 条件图设计（提议）", "把线性 SOP 改成带条件的图：动机、数据结构、迁移路径"),
    "occlusion-calibration.md": ("遮挡阈值标定", "0.30 这个阈值是怎么量出来的，失败模式与局限"),
    "related-work.md": ("相关方案调研", "GitHub 上的同类项目与差异化定位"),
}

# Cross-doc links only make sense per file; the merged page keeps a single
# anchor namespace, so retarget ``foo.md#bar`` / ``foo.html#bar`` to ``#bar``.
_CROSS_DOC_LINK = re.compile(
    r"\]\((?:\./)?(architecture|sop-graph|occlusion-calibration|related-work)\.(?:md|html)(#[^)]*)?\)"
)

MERGED_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'><rect width='64' height='64' rx='14' fill='%230d1117'/><text x='32' y='44' font-size='28' font-family='Arial' font-weight='bold' text-anchor='middle' fill='%2337d0b0'>LS</text></svg>" />
<title>{title}</title>
<style>
{css}
{extra_css}
</style>
</head>
<body>
<nav class="toc">
  <div class="toc-title">LabScribe 文档</div>
  <ol>
{toc}
  </ol>
  <div class="toc-meta">生成于 {date} · 由 <code>scripts/build_docs.py --merge</code> 从 {count} 份 Markdown 合并</div>
</nav>
<main>
<header class="doc-hero">
  <h1>{title}</h1>
  <p>把摄像头里的「人在用仪器做实验」自动变成可审计的实验日志。<br />
  本页是 {count} 份设计文档的合并版，按阅读顺序排列；每节标题下标注了它原本所在的文件。</p>
</header>
{body}
<footer>合并自 {sources} · 生成于 {date}</footer>
</main>
<script>
// Highlight the section currently in view in the side TOC.
const links = Array.from(document.querySelectorAll('.toc a'));
const targets = links.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1)))).filter(Boolean);
const io = new IntersectionObserver(entries => {{
  for (const e of entries) {{
    if (!e.isIntersecting) continue;
    links.forEach(a => a.classList.toggle('active', decodeURIComponent(a.hash.slice(1)) === e.target.id));
  }}
}}, {{ rootMargin: '-10% 0px -75% 0px' }});
targets.forEach(t => io.observe(t));
</script>
</body>
</html>
"""

MERGED_CSS = """
body { display: grid; grid-template-columns: 280px minmax(0, 1fr); gap: 0; padding: 0; }
nav.toc {
  position: sticky; top: 0; height: 100vh; overflow-y: auto;
  padding: 26px 18px 60px; border-right: 1px solid #24303d; background: #0a0e13;
  font-size: 13px;
}
.toc-title { font-size: 15px; font-weight: 600; color: #eef4fb; margin-bottom: 14px; }
nav.toc ol { list-style: none; padding: 0; margin: 0; }
nav.toc li { margin: 0; }
nav.toc li.section > a { display: block; margin-top: 16px; font-weight: 600; color: #cfe3f5; }
nav.toc li.doc > a { display: block; padding: 3px 0 3px 12px; color: #93a6b9; border-left: 2px solid transparent; }
nav.toc li.doc > a:hover { color: #e8f2fc; }
nav.toc li.doc > a.active { color: #37d0b0; border-left-color: #37d0b0; }
.toc-meta { margin-top: 24px; color: #62758a; font-size: 12px; line-height: 1.6; }
main { max-width: 880px; padding: 32px 32px 96px; }
.doc-hero { border-bottom: 1px solid #24303d; padding-bottom: 22px; margin-bottom: 8px; }
.doc-hero p { color: #9fb0c3; }
.doc-section { margin-top: 64px; padding-top: 8px; border-top: 1px solid #24303d; }
.doc-source { font-size: 12px; color: #7b8b9d; margin: 0 0 18px; }
.doc-source code { font-size: 12px; }
h2 { scroll-margin-top: 20px; }
@media (max-width: 900px) {
  body { display: block; }
  nav.toc { position: static; height: auto; border-right: 0; border-bottom: 1px solid #24303d; }
  main { padding: 24px 18px 80px; }
}
"""


def _strip_leading_h1(text: str) -> str:
    """Drop the document's own ``# Title`` line; the merged page supplies it."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("# "):
            return "\n".join(lines[:i] + lines[i + 1 :]).lstrip("\n")
        if line.strip() and not line.startswith(">"):
            break
    return text


def _retarget_links(text: str) -> str:
    """Point cross-doc links at the merged page's shared anchor namespace."""

    def cross(m: re.Match) -> str:
        frag = (m.group(2) or "")[1:]
        # No fragment -> jump to that doc's section header in the merged page.
        return f"](#{frag})" if frag else f"](#{_section_anchor(m.group(1))})"

    return _CROSS_DOC_LINK.sub(cross, text)


def _section_anchor(slug: str) -> str:
    return f"doc-{slug}"


def build_merged(output: Path) -> Path | None:
    sections: list[tuple[str, str, str, str, str]] = []
    for name in MERGE_ORDER:
        source = ROOT / "docs" / name
        if not source.exists():
            print(f"merge: skip (missing) {source}", file=sys.stderr)
            continue
        text = source.read_text(encoding="utf-8")
        label, blurb = MERGE_SECTIONS.get(name, (name, ""))
        sections.append((name, label, blurb, text, source.stem))

    if not sections:
        return None

    md = _markdown()
    parts: list[str] = []
    toc: list[str] = []
    for name, label, blurb, text, slug in sections:
        anchor = _section_anchor(slug)
        toc.append(
            f'<li class="section"><a href="#{anchor}">{html.escape(label)}</a></li>'
        )
        body = md.convert(_retarget_links(_strip_leading_h1(text)))
        # Fresh converter per doc so heading slugs restart cleanly; the TOC
        # entries below are the only thing reused from this pass.
        md = _markdown()
        for match in re.finditer(r'<(h[23]) id="([^"]+)">(.*?)</\1>', body):
            toc.append(
                f'<li class="doc"><a href="#{match.group(2)}">'
                f"{_strip_tags(match.group(3))}</a></li>"
            )
        parts.append(
            f'<section class="doc-section" id="{anchor}">'
            f"<h2>{html.escape(label)}</h2>"
            + (f'<p class="doc-source">{html.escape(blurb)} · 原文 <code>docs/{html.escape(name)}</code></p>' if blurb else "")
            + body
            + "</section>"
        )

    title = "LabScribe 设计文档合集"
    page = MERGED_TEMPLATE.format(
        title=title,
        css=CSS + codehilite_css(),
        extra_css=MERGED_CSS,
        toc="\n".join(toc),
        body="\n".join(parts),
        count=len(sections),
        sources=", ".join(html.escape(n) for n, *_, in sections),
        date=date.today().isoformat(),
    )
    output.write_text(page, encoding="utf-8")
    return output


def _strip_tags(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def main(argv: list[str]) -> int:
    merge_only = "--merge-only" in argv
    args = [a for a in argv if not a.startswith("--")]

    if not merge_only:
        if args:
            sources = [Path(a) if Path(a).is_absolute() else ROOT / a for a in args]
        else:
            sources = [ROOT / "docs" / name for name in MERGE_ORDER]
        for source in sources:
            if not source.exists():
                print(f"skip (missing): {source}", file=sys.stderr)
                continue
            target = render(source)
            print(
                f"{source.relative_to(ROOT)} -> {target.relative_to(ROOT)} "
                f"({target.stat().st_size:,} bytes)"
            )

    merged = build_merged(ROOT / "docs" / "labscribe.html")
    if merged is not None:
        print(f"merged -> {merged.relative_to(ROOT)} ({merged.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
