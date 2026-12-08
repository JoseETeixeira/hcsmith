// usage: node validate.mjs out.json file1.glb [file2.glb ...]  (Khronos gltf-validator 2.0.0-dev.3.10)
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
const require = createRequire(import.meta.url);
const validator = require("gltf-validator");
const [out, ...files] = process.argv.slice(2);
const res = {};
let bad = 0;
for (const f of files) {
  const r = await validator.validateBytes(new Uint8Array(readFileSync(f)), { maxIssues: 500 });
  res[f] = { errors: r.issues.numErrors, warnings: r.issues.numWarnings, infos: r.issues.numInfos, hints: r.issues.numHints,
             messages: r.issues.messages.slice(0, 500).map(m => `${m.severity}:${m.code}:${m.pointer ?? ""}:${m.message}`) };
  if (r.issues.numErrors) bad++;
  console.log(`${f.split("/").pop()}: E=${r.issues.numErrors} W=${r.issues.numWarnings} I=${r.issues.numInfos} H=${r.issues.numHints}`);
}
writeFileSync(out, JSON.stringify(res, null, 1));
process.exit(bad ? 1 : 0);
