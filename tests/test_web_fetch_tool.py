import importlib.util
from pathlib import Path

import httpx

_TOOLS_PATH = Path(__file__).parent.parent / "examples" / "agents" / "research-lookup" / "tools.py"
_spec = importlib.util.spec_from_file_location("research_lookup_tools", _TOOLS_PATH)
_tools_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tools_module)
web_fetch = _tools_module.web_fetch


def test_strips_html_tags_and_collapses_whitespace(monkeypatch):
    def fake_get(url, timeout=None, follow_redirects=None):
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            text="<html>\n<body>  <p>Hello   world</p>  <p>Bye</p>  </body></html>",
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    assert web_fetch.invoke({"url": "https://example.com"}) == "Hello world Bye"


def test_truncates_to_max_chars(monkeypatch):
    def fake_get(url, timeout=None, follow_redirects=None):
        return httpx.Response(
            200, request=httpx.Request("GET", url), text="word " * 2000
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    result = web_fetch.invoke({"url": "https://example.com"})
    assert len(result) == 4000


def test_raises_on_http_error(monkeypatch):
    def fake_get(url, timeout=None, follow_redirects=None):
        return httpx.Response(404, request=httpx.Request("GET", url), text="not found")

    monkeypatch.setattr(httpx, "get", fake_get)
    try:
        web_fetch.invoke({"url": "https://example.com/missing"})
        raised = False
    except httpx.HTTPStatusError:
        raised = True
    assert raised
