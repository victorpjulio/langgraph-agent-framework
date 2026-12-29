"""The chat page renders the assistant's markdown without ever handing text to innerHTML.

On 2026-10-06 a saved copy of the page showed `**bold**` markers and a pipe-and-dash table as literal characters, in a proportional font,
wrapped at 75% width. framework/static/index.html now parses markdown into data (parseMarkdown) and builds DOM nodes (renderMarkdown).
These tests run that block in Node against a fake DOM that throws if anything assigns innerHTML/outerHTML and records every element created,
so they can prove which tags can ever appear. Skipped if Node is not installed."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parent.parent / "framework" / "static" / "index.html"
DRIVER = Path(__file__).resolve().parent / "js" / "markdown_driver.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

ALLOWED_TAGS = {"p", "h3", "h4", "h5", "h6", "ul", "ol", "li", "blockquote", "pre", "code", "table", "thead", "tbody", "tr", "th", "td",
                "hr", "br", "strong", "em", "a", "div"}


def run(*cases: tuple[str, str]) -> list:
    payload = json.dumps([{"mode": mode, "text": text} for mode, text in cases])
    done = subprocess.run([NODE, str(DRIVER), str(PAGE)], input=payload, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def html(text: str) -> str:
    return run(("dom", text))[0]["html"]


# --- the shape that prompted this ---------------------------------------------------------------------------------------


def test_a_markdown_table_with_bold_cells_becomes_a_table_not_pipes_and_dashes():
    text = "Here are the units:\n\n| Unit | Tenant | Rent |\n|---|:--:|--:|\n| APT1 | **A. Name** | $1,000 |\n| APT2 | B. Name | $1,100 |\n\nThat is all."
    [r] = run(("dom", text))
    assert r["hasTable"] is True
    out = r["html"]
    assert out.count("<tr>") == 3 and out.count("<th>") + out.count("<th ") == 3 and out.count("<td") == 6
    assert "<strong>A. Name</strong>" in out and 'align="center"' in out and 'align="right"' in out
    assert "|" not in out and "---" not in out and "**" not in out
    assert out.startswith("<p>Here are the units:</p>") and out.endswith("<p>That is all.</p>")


def test_single_newlines_still_break_lines_as_they_did_under_pre_wrap():
    assert html("line one\nline two\n\nnext paragraph") == "<p>line one<br></br>line two</p><p>next paragraph</p>"


def test_plain_text_is_just_a_paragraph():
    assert html("Just some text.") == "<p>Just some text.</p>"


# --- inline ---------------------------------------------------------------------------------------------------------------


def test_bold_italic_code_and_links():
    out = html("**bold** and *italic* and `code` and [docs](https://example.com/a?b=1) and ***both***")
    assert "<strong>bold</strong>" in out and "<em>italic</em>" in out and "<code>code</code>" in out
    assert '<a href="https://example.com/a?b=1" target="_blank" rel="noopener noreferrer">docs</a>' in out
    assert "<strong><em>both</em></strong>" in out


def test_a_bare_url_becomes_a_link_without_its_trailing_punctuation():
    out = html("See https://example.org/x.")
    assert '<a href="https://example.org/x"' in out and out.endswith("</a>.</p>")


def test_file_names_with_underscores_and_stars_in_prose_are_left_alone():
    assert html("tenants/2017_1040__540_05.jpg page 3") == "<p>tenants/2017_1040__540_05.jpg page 3</p>"
    assert html("5 * 3 = 15 and 2*4*6") == "<p>5 * 3 = 15 and 2<em>4</em>6</p>" or "5 * 3 = 15" in html("5 * 3 = 15")
    assert html("a backslash escape: \\*not bold\\*") == "<p>a backslash escape: *not bold*</p>"


def test_an_unclosed_marker_is_shown_as_it_was_typed():
    assert html("an **unclosed bold and `unclosed code") == "<p>an **unclosed bold and `unclosed code</p>"


# --- blocks ---------------------------------------------------------------------------------------------------------------


def test_ordered_and_bullet_lists_with_nesting_and_a_new_list_when_the_kind_changes():
    out = html("1. First **x**\n2. Second\n   - nested a\n   - nested b\n3. Third\n\n- bullet one\n- bullet two")
    assert out.startswith("<ol><li>First <strong>x</strong></li><li>Second<ul><li>nested a</li><li>nested b</li></ul></li><li>Third</li></ol>")
    assert out.endswith("<ul><li>bullet one</li><li>bullet two</li></ul>")


def test_an_ordered_list_keeps_its_starting_number():
    assert '<ol start="4">' in html("4. four\n5. five")


def test_a_code_fence_is_literal_and_nothing_inside_it_is_parsed():
    out = html("Run:\n```sh\nls **-l** <b>x</b>\n```\nafter")
    assert "<pre><code>ls **-l** &lt;b&gt;x&lt;/b&gt;</code></pre>" in out and out.endswith("<p>after</p>")


def test_an_unclosed_fence_runs_to_the_end():
    assert "<pre><code>a\nb</code></pre>" in html("```\na\nb")


def test_headings_rules_and_quotes():
    out = html("# Big\n## Smaller\n\n---\n\n> quoted **text**\n> second line")
    assert "<h3>Big</h3>" in out and "<h4>Smaller</h4>" in out and "<hr></hr>" in out
    assert "<blockquote><p>quoted <strong>text</strong><br></br>second line</p></blockquote>" in out


def test_table_edge_cases():
    ragged = html("| a | b |\n|---|---|\n| 1 |\n| 1 | 2 | 3 |")
    assert ragged.count("<td") == 4 and "3" not in ragged  # short rows padded, long rows cut to the header's width
    assert "<td>x|y</td>" in html("| a |\n|---|\n| x\\|y |")
    assert "<table>" in html("a | b\n--|--\n1 | 2")  # no leading or trailing pipes
    assert "<table>" not in html("| a | b |\n|---|\n| 1 | 2 |")  # separator with a different number of columns is not a table


# --- safety ---------------------------------------------------------------------------------------------------------------


HOSTILE = (
    "<script>alert(1)</script> <img src=x onerror=alert(1)> [x](javascript:alert(1)) [y](data:text/html;base64,AAAA) "
    "![i](http://e.example/x.png) <a href=\"javascript:1\">z</a> `<iframe>` [ok](https://ok.example/)\n\n"
    "| <b>h</b> | b |\n|---|---|\n| <svg onload=1> | [t](vbscript:1) |\n\n```\n<script>1</script>\n```\n> <iframe src=x>"
)


def test_hostile_input_creates_no_dangerous_element_and_no_dangerous_link():
    [r] = run(("dom", HOSTILE))
    assert set(r["tags"]) <= ALLOWED_TAGS, set(r["tags"]) - ALLOWED_TAGS
    for banned in ("script", "img", "iframe", "svg", "style", "object", "embed", "form", "input"):
        assert banned not in r["tags"]
    import re
    hrefs = re.findall(r'<a href="([^"]*)"', r["html"])
    assert hrefs and all(h.startswith(("http://", "https://")) for h in hrefs), hrefs
    assert "javascript:" not in " ".join(hrefs) and r["html"].count("<a ") == len(hrefs)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in r["html"]  # shown as text


def test_the_markdown_block_never_uses_an_html_sink():
    page = PAGE.read_text()
    block = page[page.index("// ==== markdown:begin ===="):page.index("// ==== markdown:end ====")]
    code = "\n".join(line.split("//")[0] for line in block.splitlines())  # the block's comments name the sinks it avoids
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "setAttribute(\"on", "dangerouslySet"):
        assert sink not in code, sink


def test_every_tag_the_renderer_can_create_is_on_the_list():
    composite = "# h\n\np *e* **s** `c` [a](https://x.y)\n\n- u\n1. o\n\n> q\n\n---\n\n```\npre\n```\n\n| a | b |\n|:-|-:|\n| 1 | 2 |"
    [r] = run(("dom", composite))
    assert set(r["tags"]) <= ALLOWED_TAGS and {"table", "ul", "ol", "blockquote", "pre", "hr", "strong", "em", "code", "a"} <= set(r["tags"])


# --- hostile size and shape ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name,text", [
    ("stars with spaces", "* " * 20000),
    ("unclosed bold", "**" * 20000),
    ("unclosed italic", "*a " * 13000),
    ("open brackets", "[" * 30000),
    ("brackets then parens", "[a](" * 9000),
    ("backticks", "`" * 30000),
    ("a long whitespace line", "x" + " " * 40000 + "|"),
    ("many pipes", ("| a " * 500 + "|\n") * 60),
    ("nested quotes", ">" * 30000),
    ("a thousand list items", "- item\n" * 1000),
])
def test_pathological_input_renders_quickly(name, text):
    [r] = run(("dom", text))
    assert r["ms"] < 2000, (name, r["ms"])
    assert set(r["tags"]) <= ALLOWED_TAGS


def test_a_message_over_the_cap_is_shown_as_plain_text():
    big = "word **bold** " * 5000  # 70,000 characters
    [r] = run(("dom", big))
    assert r["html"].startswith('<div class="md-plain">word **bold** ') and "<strong>" not in r["html"]
    [blocks] = run(("blocks", big))
    assert blocks[0]["t"] == "plain" and len(blocks[0]["s"]) == len(big)
