"""Links to the files an answer names: made by the framework from tool results, signed, expiring, and served only from under the configured root.

Why it exists: an answer could name `property/lease.pdf, page 12` but the user had no way to open it. A model writing the URL itself would drift or
invent one, and a route that serves files is the first place in the framework a request can reach data outside the agent's own state."""

from __future__ import annotations

import json
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from framework.config_schema import AgentConfig, FilesConfig
from framework.file_links import MAX_SOURCES, FileLinker, candidates_from, content_type
from framework.server import build_app
from tests.test_graph_compiler import FakeStructuredOutputChatModel
from tests.test_stream_events import _events

NOW = 1_000_000.0


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "nas"
    (root / "property" / "Karen Drive").mkdir(parents=True)
    (root / "property" / "Karen Drive" / "Lease Agreement 2024.pdf").write_bytes(b"%PDF-1.4 lease")
    (root / "property" / "notes.html").write_text("<script>alert(1)</script>")
    (root / "media").mkdir()
    (root / "media" / "clip.mp4").write_bytes(b"\x00" * 64)
    outside = tmp_path / "secret.txt"
    outside.write_text("do not serve")
    (root / "escape.txt").symlink_to(outside)
    (root / "inside-link.pdf").symlink_to(root / "property" / "Karen Drive" / "Lease Agreement 2024.pdf")
    return root


@pytest.fixture
def linker(library):
    return FileLinker(library, 3600, secret=b"k" * 32)


# --- reading paths out of tool results -----------------------------------------------------------------------------------


def test_paths_and_pages_are_found_anywhere_in_a_json_tool_result():
    text = json.dumps({"results": [{"path": "a/x.pdf", "page": 3}, {"path": "a/x.pdf", "page": 9}, {"path": "b/y.jpg"}], "entries": [{"path": "c", "is_dir": True}]})
    assert candidates_from(text) == {"a/x.pdf": 3, "b/y.jpg": None, "c": None}  # first page seen wins


@pytest.mark.parametrize("text", ["not json", "", "[1, 2]", json.dumps({"path": 5}), json.dumps({"path": ""})])
def test_text_that_is_not_a_result_with_a_path_gives_nothing(text):
    assert candidates_from(text) == {}


def test_a_boolean_is_not_a_page():
    assert candidates_from(json.dumps({"path": "a.pdf", "page": True})) == {"a.pdf": None}


# --- which files may be served --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rel", ["property/Karen Drive/Lease Agreement 2024.pdf", "inside-link.pdf", "media/clip.mp4"])
def test_a_real_file_under_the_root_resolves(linker, rel):
    assert linker.resolve(rel) is not None


@pytest.mark.parametrize(
    "rel",
    ["", "/etc/passwd", "../secret.txt", "property/../../secret.txt", "property//notes.html", "property", "missing.pdf", "escape.txt", "a\x00b", "\\windows"],
)
def test_traversal_absolute_directory_missing_and_escaping_symlink_all_resolve_to_nothing(linker, rel):
    assert linker.resolve(rel) is None


# --- signatures ----------------------------------------------------------------------------------------------------------


def _parts(url):
    path, query = url.split("#")[0].split("?")
    q = dict(p.split("=") for p in query.split("&"))
    return path, int(q["exp"]), q["sig"]


def test_a_fresh_link_verifies_until_it_expires(linker):
    _, exp, sig = _parts(linker.url("libby", "media/clip.mp4", now=NOW))
    assert exp == int(NOW) + 3600
    assert linker.check("libby", "media/clip.mp4", exp, sig, now=NOW + 3600) == "ok"
    assert linker.check("libby", "media/clip.mp4", exp, sig, now=NOW + 3601) == "expired"


@pytest.mark.parametrize("agent,rel,delta", [("opie", "media/clip.mp4", 0), ("libby", "media/other.mp4", 0), ("libby", "media/clip.mp4", 10_000)])
def test_changing_the_agent_the_path_or_the_expiry_breaks_the_signature(linker, agent, rel, delta):
    _, exp, sig = _parts(linker.url("libby", "media/clip.mp4", now=NOW))
    assert linker.check(agent, rel, exp + delta, sig, now=NOW) == "bad"


def test_a_forged_link_is_bad_even_after_its_time_has_passed(linker):
    assert linker.check("libby", "media/clip.mp4", 5, "0" * 64, now=NOW) == "bad"  # expiry must not reveal anything about a forgery


def test_another_process_cannot_verify_a_link(library):
    a, b = FileLinker(library, 3600), FileLinker(library, 3600)
    _, exp, sig = _parts(a.url("libby", "media/clip.mp4", now=NOW))
    assert b.check("libby", "media/clip.mp4", exp, sig, now=NOW) == "bad"


def test_the_page_anchor_is_added_only_for_a_page(linker):
    assert linker.url("libby", "a.pdf", 12, now=NOW).endswith("#page=12")
    assert "#" not in linker.url("libby", "a.pdf", None, now=NOW)


def test_a_name_with_spaces_and_unicode_is_percent_encoded_in_the_link(linker):
    assert " " not in linker.url("libby", "property/Karen Drive/Leasé.pdf", now=NOW).split("?")[0]


# --- which of the found files get a link ------------------------------------------------------------------------------------


LEASE = "property/Karen Drive/Lease Agreement 2024.pdf"


def test_only_files_the_answer_names_get_a_link(linker):
    found = {LEASE: 12, "media/clip.mp4": None}
    out = linker.sources("libby", found, "The pet clause is in Lease Agreement 2024.pdf on page 12.", now=NOW)
    assert [s["path"] for s in out] == [LEASE] and out[0]["page"] == 12 and out[0]["url"].endswith("#page=12")


def test_a_long_enough_name_without_its_extension_counts_but_a_short_one_does_not(linker, library):
    (library / "x.pdf").write_bytes(b"x")
    assert linker.sources("libby", {LEASE: None}, "see the lease agreement 2024 file", now=NOW)
    assert linker.sources("libby", {"x.pdf": None}, "the x file", now=NOW) == []


def test_a_path_that_does_not_exist_gets_no_link_even_if_the_answer_names_it(linker):
    assert linker.sources("libby", {"property/ghost.pdf": 1}, "ghost.pdf says so", now=NOW) == []


def test_at_most_eight_links(library):
    for i in range(12):
        (library / f"report-number-{i}.pdf").write_bytes(b"x")
    linker = FileLinker(library, 3600)
    found = {f"report-number-{i}.pdf": None for i in range(12)}
    out = linker.sources("libby", found, " ".join(found), now=NOW)
    assert len(out) == MAX_SOURCES


@pytest.mark.parametrize(
    "name,inline",
    [("a.pdf", True), ("a.png", True), ("a.mp4", True), ("a.mp3", True), ("a.txt", True), ("a.html", False), ("a.svg", False), ("a.docx", False), ("a.xyz", False), ("noext", False)],
)
def test_only_inert_types_are_shown_inline(name, inline):
    assert content_type(Path(name))[1] is inline


# --- configuration -------------------------------------------------------------------------------------------------------


def test_files_config_needs_a_root_and_a_sane_ttl():
    with pytest.raises(ValidationError):
        FilesConfig(root="")
    with pytest.raises(ValidationError):
        FilesConfig(root="/x", link_ttl_seconds=5)
    assert AgentConfig(name="x", model={"provider": "anthropic", "model": "m"}).files is None


# --- the server ---------------------------------------------------------------------------------------------------------


TOOLS_PY = '''
import json
from langchain_core.tools import tool

@tool
def find_doc(query: str) -> str:
    """Find a document."""
    return json.dumps({"results": [{"path": "property/Karen Drive/Lease Agreement 2024.pdf", "page": 12}, {"path": "media/clip.mp4"}]})

TOOLS = [find_doc]
'''


def _client(tmp_path, library, replies, with_files=True):
    agents = tmp_path / "agents"
    (agents / "docs").mkdir(parents=True)
    (agents / "plain").mkdir()
    files = f"files:\n  root: {library}\n" if with_files else ""
    for name, tools in (("docs", "tools: [find_doc]\n"), ("plain", "")):
        (agents / name / "config.yaml").write_text(
            f"name: {name}\nmodel: {{provider: anthropic, model: fake}}\n{tools}" + (files if name == "docs" else "")
        )
    (agents / "docs" / "tools.py").write_text(textwrap.dedent(TOOLS_PY))
    skills = tmp_path / "skills"
    skills.mkdir()
    call = AIMessage(content="", tool_calls=[{"name": "find_doc", "args": {"query": "pets"}, "id": "c1"}])
    models = {"docs": FakeStructuredOutputChatModel(messages=iter([call, *replies])), "plain": FakeStructuredOutputChatModel(messages=iter([]))}
    app = build_app(agents, skills_dir=skills, models=models, checkpointer=InMemorySaver(), memory_store=InMemoryStore())
    return TestClient(app)


def _ask(client):
    with client.stream("POST", "/agents/docs/stream", json={"prompt": "pets?", "mode": "events"}) as r:
        return _events("".join(r.iter_text()))


def test_the_stream_sends_links_for_files_the_answer_names_after_the_answer(tmp_path, library):
    events = _ask(_client(tmp_path, library, [AIMessage(content="It is in Lease Agreement 2024.pdf, page 12.")]))
    names = [e for e, _ in events]
    assert names.index("sources") == names.index("answer") + 1 and names[-1] == "done"
    items = dict(events)["sources"]["items"]
    assert [i["path"] for i in items] == ["property/Karen Drive/Lease Agreement 2024.pdf"]  # clip.mp4 was found but not named
    assert items[0]["url"].startswith("/files/docs/property/Karen%20Drive/Lease%20Agreement%202024.pdf?exp=") and items[0]["url"].endswith("#page=12")


def test_no_sources_event_when_the_answer_names_no_found_file(tmp_path, library):
    events = _ask(_client(tmp_path, library, [AIMessage(content="I could not find it.")]))
    assert "sources" not in [e for e, _ in events]


def test_an_agent_without_files_never_gets_a_sources_event(tmp_path, library):
    events = _ask(_client(tmp_path, library, [AIMessage(content="Lease Agreement 2024.pdf")], with_files=False))
    assert "sources" not in [e for e, _ in events]


def _link(client, answer="Lease Agreement 2024.pdf"):
    return dict(_ask(client))["sources"]["items"][0]["url"]


def test_a_link_from_the_stream_serves_the_file_without_a_token_or_any_header(tmp_path, library):
    client = _client(tmp_path, library, [AIMessage(content="See Lease Agreement 2024.pdf")])
    r = client.get(_link(client).split("#")[0])
    assert r.status_code == 200 and r.content == b"%PDF-1.4 lease" and r.headers["content-type"] == "application/pdf"
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["referrer-policy"] == "no-referrer" and "attachment" not in r.headers.get("content-disposition", "")


def test_a_tampered_expired_or_unsigned_link_is_refused(tmp_path, library):
    client = _client(tmp_path, library, [AIMessage(content="See Lease Agreement 2024.pdf")])
    url = _link(client).split("#")[0]
    path, query = url.split("?")
    assert client.get(path).status_code == 403  # no signature
    assert client.get(url.replace("Lease", "Lease2")).status_code == 403
    assert client.get(path + "?exp=1&sig=" + query.split("sig=")[1]).status_code == 403
    other = path.replace("Lease%20Agreement%202024.pdf", "..%2F..%2Fsecret.txt")
    assert client.get(other + "?" + query).status_code in (403, 404)


def test_an_agent_with_no_files_block_has_no_file_route(tmp_path, library):
    client = _client(tmp_path, library, [AIMessage(content="x")])
    assert client.get("/files/plain/anything.pdf?exp=1&sig=x").status_code == 404
    assert client.get("/files/nobody/anything.pdf?exp=1&sig=x").status_code == 404


def test_html_is_offered_as_a_download_not_shown(tmp_path, library):
    client = _client(tmp_path, library, [AIMessage(content="x")])
    linker = _linker(client)
    r = client.get(linker.url("docs", "property/notes.html").split("#")[0])
    assert r.status_code == 200 and r.headers["content-disposition"].startswith("attachment")


def test_a_signed_link_to_a_symlink_that_escapes_is_404(tmp_path, library):
    client = _client(tmp_path, library, [AIMessage(content="x")])
    r = client.get(_linker(client).url("docs", "escape.txt"))
    assert r.status_code == 404 and b"do not serve" not in r.content


def _linker(client):
    return client.app.state.file_linkers["docs"]


# --- the chat page ------------------------------------------------------------------------------------------------------------


def test_the_page_links_only_same_origin_file_paths():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    root = Path(__file__).resolve().parent
    good = {"path": "a/b.pdf", "page": 3, "url": "/files/libby/a/b.pdf?exp=1&sig=2#page=3"}
    cases = [
        [good],
        [{"path": "x", "url": "javascript:alert(1)"}, {"path": "x", "url": "https://evil.example/files/x"}, {"path": "x", "url": "//evil.example/files/x"}, {"path": "x", "url": "/files//x"}, {"path": "x"}, None, 5],
        "not a list",
    ]
    done = subprocess.run([node, str(root / "js" / "sources_driver.js"), str(root.parent / "framework" / "static" / "index.html")], input=json.dumps(cases), capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    first, second, third = json.loads(done.stdout)
    assert first == [{"href": good["url"], "text": "a/b.pdf · page 3"}] and second == [] and third == []


def test_a_range_request_gets_partial_content_so_video_can_seek(tmp_path, library):
    client = _client(tmp_path, library, [AIMessage(content="x")])
    r = client.get(_linker(client).url("docs", "media/clip.mp4").split("#")[0], headers={"Range": "bytes=10-19"})
    assert r.status_code == 206 and len(r.content) == 10


def test_named_in_is_the_rule_for_citing_a_file():
    from framework.file_links import named_in

    found = {"a/Lease Agreement 2024.pdf": 3, "a/x.pdf": None, "b/other-report-final.pdf": None}
    assert named_in(found, "see LEASE AGREEMENT 2024.PDF and x.pdf") == {"a/Lease Agreement 2024.pdf": 3, "a/x.pdf": None}
    assert named_in(found, "the other-report-final one") == {"b/other-report-final.pdf": None}  # a long stem counts without its extension
    assert named_in(found, "the x one") == {}  # a short stem does not
