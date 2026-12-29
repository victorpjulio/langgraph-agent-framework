// Runs the page's newThreadId() with different `crypto` stand-ins: node threadid_driver.js <path to index.html>  <  [{"kind": "uuid"|"values"|"none"|"empty"}, ...]
const fs = require("fs");
const page = fs.readFileSync(process.argv[2], "utf8");
const begin = page.indexOf("// ==== threadid:begin ====");
const end = page.indexOf("// ==== threadid:end ====");
if (begin < 0 || end < begin) { console.error("threadid markers not found"); process.exit(2); }
const newThreadId = new Function(`${page.slice(begin, end)}; return newThreadId;`)();
const make = {
  uuid: () => ({ randomUUID: () => "11111111-2222-4333-8444-555555555555" }),   // a secure context
  values: () => ({ getRandomValues: (a) => { for (let i = 0; i < a.length; i++) a[i] = (i * 37 + 11) & 255; return a; } }),   // http://<LAN address>: no randomUUID
  none: () => null,   // null, not undefined: a default parameter would replace undefined with Node's own crypto and the no-crypto path would never run
  empty: () => ({}),
};
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map((c) => newThreadId(make[c.kind]()))));
