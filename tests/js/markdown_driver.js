// Loads the markdown block out of framework/static/index.html and runs it against a tiny fake DOM.
// stdin: JSON [{"text": "...", "mode": "blocks" | "dom"}]; stdout: JSON results. The fake DOM throws if anything assigns innerHTML/outerHTML,
// and records every element the renderer creates, so a test can prove which tags can appear.
const fs = require("fs");
const page = fs.readFileSync(process.argv[2], "utf8");
const begin = page.indexOf("// ==== markdown:begin ====");
const end = page.indexOf("// ==== markdown:end ====");
if (begin < 0 || end < 0) { console.error("markdown block markers not found"); process.exit(2); }
const api = new Function(page.slice(begin, end) + "\n;return { parseMarkdown, parseInline, renderMarkdown, MD_MAX_CHARS };")();

class FakeNode {
  constructor(tag) { this.tag = tag; this.children = []; this.style = {}; this.className = ""; this._text = null; }
  appendChild(c) { this.children.push(c); return c; }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text; }
  set innerHTML(v) { throw new Error("innerHTML was assigned"); }
  set outerHTML(v) { throw new Error("outerHTML was assigned"); }
  setAttribute(k, v) { this[k] = v; }
}
const created = new Set();
const doc = {
  createElement(tag) { created.add(tag); return new FakeNode(tag); },
  createTextNode(s) { const n = new FakeNode("#text"); n._text = String(s); return n; },
};
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
function ser(n) {  // a compact, stable serialisation for assertions
  if (n.tag === "#text") return esc(n._text);
  const attrs = ["href", "target", "rel", "start"].filter((k) => n[k] !== undefined).map((k) => ` ${k}="${n[k]}"`).join("") +
    (n.style.textAlign ? ` align="${n.style.textAlign}"` : "") + (n.className ? ` class="${n.className}"` : "");
  const inner = n._text !== null ? esc(n._text) : n.children.map(ser).join("");
  return `<${n.tag}${attrs}>${inner}</${n.tag}>`;
}
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const out = input.map((c) => {
  if (c.mode === "blocks") return api.parseMarkdown(c.text);
  created.clear();
  const root = new FakeNode("div");
  const t0 = Date.now();
  const hasTable = api.renderMarkdown(doc, root, c.text);
  return { html: root.children.map(ser).join(""), hasTable, tags: [...created].sort(), ms: Date.now() - t0 };
});
process.stdout.write(JSON.stringify(out));
