import fs from "node:fs";
import { performance } from "node:perf_hooks";
import { IMEModel, TOK } from "./ime_engine.mjs";

const modelPath = process.argv[2];
if (!modelPath) {
  console.error("Usage: node bench_node.mjs <model.imebin>");
  process.exit(1);
}

const t0 = performance.now();
const buf = fs.readFileSync(modelPath);
const model = new IMEModel(buf);
const loadMs = performance.now() - t0;

console.log(`=== Pure JS / Node.js Runtime (.imebin) ===`);
console.log(`Loaded ${modelPath} (${(buf.byteLength / 1048576).toFixed(2)} MB) in ${loadMs.toFixed(1)} ms`);
console.log(`Config: vocab=${model.vocabSize} emb=${model.embDim} hidden=${model.hiddenDim} layers=${model.nLayers} quant=${model.quantMode === 2 ? "Q4_G32+W8" : "W8"}`);

const ctx = model.createContext();
// Exact numerical parity check with fixed token IDs
ctx.feedTokens([1, 6, 100, 200, 300, 400, 500]);
console.log("JS_PARITY_LOGITS:", Array.from(ctx.lastLogits.slice(0, 8)).map(v => v.toFixed(6)).join(" "));

// Latency test
ctx.reset();
ctx.feedText("今天下午开完会之后帮我 review 一下这个 Python 脚本", TOK.APP_CODE);
const t1 = performance.now();
const iters = 20;
for (let i = 0; i < iters; i++) ctx.feedTokens([100]);
const msPerTok = (performance.now() - t1) / iters;
console.log(`Pure JS single-step CPU decode: ${msPerTok.toFixed(2)} ms/token (${(1000 / msPerTok).toFixed(0)} tok/s)`);

// Interactive demo
for (const [text, dom] of [
  ["今天天气真", TOK.APP_IM],
  ["帮我 review 一下这个", TOK.APP_CODE],
  ["我准备用", TOK.APP_CODE],
  ["Please review my pull", TOK.APP_CODE],
]) {
  ctx.reset();
  ctx.feedText(text, dom);
  const top5 = ctx.predictNext(5).map(p => `${p.text}(${(p.prob * 100).toFixed(1)}%)`).join(" | ");
  const ghost = ctx.predictGhost(5);
  console.log(`\nPrompt: "${text}"`);
  console.log(`  Top5 : ${top5}`);
  console.log(`  Ghost: "${ghost}"`);
}
