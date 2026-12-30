"""Links to the files an answer names, made by the framework from tool results and not typed by the model.

A worker's tool results carry `path` (and, for a document hit, `page`). After the answer is written, the paths the answer actually mentions are
turned into signed, expiring links to `GET /files/<agent>/<path>`, which streams the file. The model never writes a URL, so it cannot drift
or invent one (a model retyping a long list has claimed 677 files for 172), and a path that does not exist under the configured root gets no link.

The signature, not a header, is the authorisation, because a link in a browser cannot carry one. It covers agent, path and expiry, is keyed
by a secret made at startup (links die with the process, which is fine for an expiring link), and is compared in constant time.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import mimetypes
import re
import secrets
import time
from pathlib import Path
from urllib.parse import quote

MAX_SOURCES = 8
_MAX_DEPTH = 6  # how deep into a tool result to look for `path` fields
_MIN_STEM = 8  # a file's name without its extension counts as mentioned only if it is this long: "a" or "2024" would match anything

# Tokenizes filename stems into words, numbers, and short codes for secondary matching.
_re_tokens = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")

# Served inline: viewing these in the browser cannot run script from our origin. Everything else (html, svg, office files, anything unknown)
# is sent as a download, because an inline html or svg file would run with the page's own origin and could call the API.
_INLINE_PREFIXES = ("image/", "video/", "audio/")
_INLINE_TYPES = {"application/pdf", "text/plain"}


def content_type(path: Path) -> tuple[str, bool]:
    """(media type, whether it may be shown inline)."""
    guessed = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    inline = (guessed.startswith(_INLINE_PREFIXES) and guessed != "image/svg+xml") or guessed in _INLINE_TYPES
    return guessed, inline


def candidates_from(text: str) -> dict[str, int | None]:
    """`{path: page}` for every object with a string `path` anywhere in a tool result that is JSON; first page seen wins. Anything else gives {}."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return {}
    found: dict[str, int | None] = {}

    def walk(node, depth):
        if depth > _MAX_DEPTH:
            return
        if isinstance(node, dict):
            path = node.get("path")
            if isinstance(path, str) and path and path not in found:
                page = node.get("page")
                found[path] = page if isinstance(page, int) and not isinstance(page, bool) else None
            for value in node.values():
                walk(value, depth + 1)
        elif isinstance(node, list):
            for value in node:
                walk(value, depth + 1)

    walk(data, 0)
    return found


def named_in(found: dict[str, int | None], answer: str) -> dict[str, int | None]:
    """The entries of `found` ({path: page}) whose file name the answer mentions: the full name, or the name without its extension if that is
    long enough (_MIN_STEM) not to match by accident. Case is ignored. This is the rule for "the answer cites this file"."""
    text = answer.lower()
    out: dict[str, int | None] = {}
    for rel, page in found.items():
        name = rel.rsplit("/", 1)[-1]
        stem = name.rsplit(".", 1)[0]
        if name.lower() in text:
            out[rel] = page
            continue
        if len(stem) >= _MIN_STEM and stem.lower() in text:
            out[rel] = page
            continue
        # Secondary match for long filenames: check if a key phrase (3+ consecutive tokens) from the stem
        # appears in the answer. Tokenizes on spaces, dashes, and underscores.
        if len(stem) > 20 and rel not in out:
            tokens = _re_tokens.findall(stem)
            for start in range(len(tokens) - 2):
                phrase = " ".join(tokens[start: start + 3])
                if phrase.lower() in text:
                    out[rel] = page
                    break
    return out


class FileLinker:
    def __init__(self, root: Path, ttl_seconds: int, secret: bytes | None = None) -> None:
        self.root = Path(root).resolve()
        self.ttl = ttl_seconds
        self._secret = secret or secrets.token_bytes(32)

    def resolve(self, rel: str) -> Path | None:
        """The real file for a root-relative path, or None. Absolute paths, `..`, NUL, a path that resolves (through a symlink) outside the root,
        and anything that is not a regular file all give None."""
        if not rel or "\x00" in rel or rel.startswith(("/", "\\")):
            return None
        if any(part in ("..", "") for part in rel.split("/")):
            return None
        try:
            target = (self.root / rel).resolve()
            if not target.is_relative_to(self.root) or not target.is_file():
                return None
        except (OSError, RuntimeError):
            return None
        return target

    def _sign(self, agent: str, rel: str, exp: int) -> str:
        return hmac.new(self._secret, f"{agent}\n{rel}\n{exp}".encode(), hashlib.sha256).hexdigest()

    def check(self, agent: str, rel: str, exp: int, sig: str, now: float | None = None) -> str:
        """'ok', 'expired' or 'bad'. A wrong signature is 'bad' even when the time has passed, so expiry says nothing about forged links."""
        if not hmac.compare_digest(self._sign(agent, rel, exp), sig or ""):
            return "bad"
        return "ok" if (time.time() if now is None else now) <= exp else "expired"

    def url(self, agent: str, rel: str, page: int | None = None, now: float | None = None) -> str:
        exp = int((time.time() if now is None else now) + self.ttl)
        link = f"/files/{quote(agent)}/{quote(rel)}?exp={exp}&sig={self._sign(agent, rel, exp)}"
        return link + (f"#page={page}" if page else "")

    def sources(self, agent: str, found: dict[str, int | None], answer: str, now: float | None = None) -> list[dict]:
        """Links for the files in `found` whose name the answer mentions. Only real files under the root, at most MAX_SOURCES."""
        out: list[dict] = []
        for rel, page in named_in(found, answer).items():
            target = self.resolve(rel)
            if target is None:
                continue
            out.append({"path": rel, "name": rel.rsplit("/", 1)[-1], "page": page, "url": self.url(agent, rel, page, now)})
            if len(out) == MAX_SOURCES:
                break
        return out
