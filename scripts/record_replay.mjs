// Record the page's replay as PNG frames on a virtual clock (Node 22+, Chrome).
//   node scripts/record_replay.mjs <url> <out_dir> [fps] [hold_s]
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";

const [url, out, fpsArg, holdArg] = process.argv.slice(2);
const FPS = +(fpsArg || 30), HOLD = +(holdArg || 3), W = 1200, H = 1720, DSF = 1.5;
mkdirSync(out, { recursive: true });
const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", "--remote-debugging-port=9333", "--hide-scrollbars", `--window-size=${W},${H}`,
  "--user-data-dir=" + out + "/.profile", "about:blank"], { stdio: "ignore" });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws;
for (let i = 0; i < 50 && !ws; i++) {
  try { const t = await (await fetch("http://127.0.0.1:9333/json/list")).json(); ws = t.find(x => x.type === "page").webSocketDebuggerUrl; }
  catch { await sleep(200); }
}
const sock = new WebSocket(ws); await new Promise(r => sock.onopen = r);
let id = 0; const pending = new Map();
sock.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } };
const cmd = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); sock.send(JSON.stringify({ id: i, method, params })); });
const ev = async expr => (await cmd("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true })).result.result.value;

await cmd("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: DSF, mobile: false });
await cmd("Page.addScriptToEvaluateOnNewDocument", { source: `
  (() => { let now = 0, q = [], n = 1;
    window.setTimeout = (f, ms = 0) => { const i = n++; q.push({ i, t: now + Math.max(0, ms), f }); return i; };
    window.clearTimeout = i => { q = q.filter(x => x.i !== i); };
    window.__adv = ms => { const end = now + ms; for (;;) { q.sort((a, b) => a.t - b.t); const x = q[0]; if (!x || x.t > end) break; q.shift(); now = x.t; x.f(); } now = end; };
    document.addEventListener("DOMContentLoaded", () => { const s = document.createElement("style");
      s.textContent = "*,*::before,*::after{transition:none!important;animation:none!important}"; document.head.append(s); });
  })();` });
await cmd("Page.enable");
await cmd("Page.navigate", { url });
await sleep(2500); await ev("document.fonts.ready.then(() => 1)"); await sleep(500);
const box = await ev(`(() => { const r = document.querySelector(".replay").getBoundingClientRect(), h = document.querySelector("h1").getBoundingClientRect();
  return { x: 0, y: Math.max(0, h.top - 36), width: ${W}, height: r.bottom + 28 - Math.max(0, h.top - 36) }; })()`);
const frames = Math.round((await ev(`(() => { const d = JSON.parse(document.getElementById("data").textContent);
  const t = d.branches.reduce((n, b) => n + b.tokens.length, 0); return 0.8 + t / d.decode_tok_s_total; })()`) + HOLD) * FPS) + FPS;
for (let f = 0; f < frames; f++) {
  if (f >= FPS) await ev(`__adv(${1000 / FPS})`);   // hold the first second still
  const s = await cmd("Page.captureScreenshot", { format: "png", clip: { ...box, scale: 1 } });
  writeFileSync(`${out}/f${String(f).padStart(4, "0")}.png`, Buffer.from(s.result.data, "base64"));
}
console.log(JSON.stringify({ frames, box }));
sock.close(); chrome.kill();
