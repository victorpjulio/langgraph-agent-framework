"""The chat page's conversation id must not need a secure context.

Why it exists: `crypto.randomUUID` is only defined over https or on localhost. When the agents were published on a network address (2026-10-18) the page over
plain http failed at startup with "crypto.randomUUID is not a function"; it had only ever been used on localhost, where the function exists."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
PAGE = ROOT.parent / "framework" / "static" / "index.html"
UUID4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def _ids(*kinds: str) -> list[str]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    done = subprocess.run([node, str(ROOT / "js" / "threadid_driver.js"), str(PAGE)], input=json.dumps([{"kind": k} for k in kinds]), capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_secure_context_still_uses_the_browsers_own_uuid():
    assert _ids("uuid") == ["11111111-2222-4333-8444-555555555555"]


@pytest.mark.parametrize("kind", ["values", "none", "empty"])
def test_without_randomuuid_the_page_still_gets_a_valid_version_4_id(kind):
    (value,) = _ids(kind)
    assert UUID4.match(value), value


def test_the_fallback_ids_differ_when_the_source_of_randomness_does():
    a, b = _ids("none", "none")
    assert a != b and UUID4.match(a) and UUID4.match(b)


def test_the_page_no_longer_calls_randomuuid_directly():
    assert "crypto.randomUUID()" not in PAGE.read_text().replace("cryptoObj.randomUUID()", "")  # only the guarded call inside newThreadId remains
    assert "state.threadId = newThreadId();" in PAGE.read_text()
