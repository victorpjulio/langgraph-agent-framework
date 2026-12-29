// Runs the page's depthMenuFor() on cases from stdin: node depth_driver.js <path to index.html>  <  [{"info": {...} | null}, ...]
const fs = require("fs");
const page = fs.readFileSync(process.argv[2], "utf8");
const begin = page.indexOf("// ==== depth:begin ====");
const end = page.indexOf("// ==== depth:end ====");
if (begin < 0 || end < begin) { console.error("depth markers not found"); process.exit(2); }
const depthMenuFor = new Function(`${page.slice(begin, end)}; return depthMenuFor;`)();
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map((c) => depthMenuFor(c.info))));
