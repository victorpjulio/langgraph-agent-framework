// Runs the page's sourceLinks() on cases from stdin: node sources_driver.js <path to index.html>  <  [items, ...]
const fs = require("fs");
const page = fs.readFileSync(process.argv[2], "utf8");
const begin = page.indexOf("// ==== sources:begin ====");
const end = page.indexOf("// ==== sources:end ====");
if (begin < 0 || end < begin) { console.error("sources markers not found"); process.exit(2); }
const sourceLinks = new Function(`${page.slice(begin, end)}; return sourceLinks;`)();
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map((items) => sourceLinks(items))));
