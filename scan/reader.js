// Card reader that runs on the phone itself: finds the text on a card picture and reads it (the same reader Loupe uses on
// the server, PP-OCR, run in the browser with onnxruntime-web). No picture leaves the phone.
//   const R = await CardReader.load(onProgress);  const out = await R.read(canvasOrVideo, {x, y, w, h})   // the card's box in the picture
(() => {
  const BASE = new URL(".", document.currentScript.src).href;
  const norm = s => String(s).toLowerCase().replace(/['’]/g, "").replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();

  // ---- names: every real card name; a two-faced card answers to its front face
  function nameIndex(names){
    const by = new Map(), lens = new Map(), add = (k, front) => { if (k && !by.has(k)){ by.set(k, front); (lens.get(k.length) || lens.set(k.length, []).get(k.length)).push(k); } };
    names.forEach(n => { const f = n.split(" // ")[0].trim(); add(norm(f), f); });
    names.forEach(n => { if (n.includes(" // ")){ const f = n.split(" // ")[0].trim(); [n].concat(n.split(" // ").slice(1)).forEach(p => add(norm(p), f)); } });
    return {by, lens};
  }
  function lev(a, b, max){   // edit distance, giving up past max
    if (Math.abs(a.length - b.length) > max) return max + 1;
    let prev = Array.from({length: b.length + 1}, (_, i) => i);
    for (let i = 1; i <= a.length; i++){ const cur = [i]; let low = i;
      for (let j = 1; j <= b.length; j++){ cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)); if (cur[j] < low) low = cur[j]; }
      if (low > max) return max + 1; prev = cur; }
    return prev[b.length];
  }
  function matchName(idx, text){   // -> {name, sure} or null. Exact (minus stray mana-cost letters) is certain; else the one clearly closest name
    const t = norm(text); if (!t) return null;
    const toks = t.split(" ");
    for (let cut = 0; cut <= Math.min(3, toks.length - 1); cut++){
      if (cut && toks[toks.length - cut].length > 2) break;
      const k = toks.slice(0, toks.length - cut).join(" "); if (k.length >= 3 && idx.by.has(k)) return {name: idx.by.get(k), sure: 1};
    }
    if (t.length < 5) return null;
    const max = Math.max(1, Math.floor(t.length * 0.14)); let best = null, d1 = max + 1, d2 = max + 1;
    for (let n = t.length - 3; n <= t.length + 3; n++) for (const k of idx.lens.get(n) || []){
      const d = lev(t, k, max + 1); if (d < d1){ d2 = d1; d1 = d; best = k; } else if (d < d2) d2 = d; }
    return best && d1 <= max && d2 - d1 >= 1 ? {name: idx.by.get(best), sure: +(1 - d1 / t.length).toFixed(2)} : null;
  }
  function footHint(text){   // the small print at the foot: "004/361" or "R 0112" is the collector number, "CLB • EN" the set
    const nums = [], sets = []; let m;
    const a = /(?<!\d)(\d{1,4})\s*\/\s*\d{2,4}(?!\d)/g, b = /(?<![A-Za-z0-9])[CURMSLTPV]\s?(0\d{3})(?!\d)/g, c = /(?<![A-Za-z0-9])([A-Z0-9]{3,5})\s*[•·.*-]\s*EN(?![A-Za-z])/g;
    while ((m = a.exec(text))) nums.push(String(parseInt(m[1], 10))); while ((m = b.exec(text))) nums.push(String(parseInt(m[1], 10))); while ((m = c.exec(text))) sets.push(m[1].toLowerCase());
    return {nums: [...new Set(nums)], sets: [...new Set(sets)]};
  }

  // ---- pictures -> the numbers the two models want
  function crop(src, x, y, w, h, outW, outH){
    const c = document.createElement("canvas"); c.width = outW; c.height = outH;
    const g = c.getContext("2d", {willReadFrequently: true}); g.imageSmoothingQuality = "high"; g.drawImage(src, x, y, w, h, 0, 0, outW, outH); return c;
  }
  function tensor(c, mean, std, padW){   // BGR, channel-first, as the models were trained
    const w = c.width, h = c.height, W = padW || w, d = c.getContext("2d", {willReadFrequently: true}).getImageData(0, 0, w, h).data, out = new Float32Array(3 * h * W);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ const i = (y * w + x) * 4, o = y * W + x;
      out[o] = (d[i + 2] / 255 - mean[0]) / std[0]; out[h * W + o] = (d[i + 1] / 255 - mean[1]) / std[1]; out[2 * h * W + o] = (d[i] / 255 - mean[2]) / std[2]; }
    return new ort.Tensor("float32", out, [1, 3, h, W]);
  }
  function boxes(prob, w, h){   // the detector's map -> boxes around each run of text (grown a little, as the detector shrinks them)
    const seen = new Uint8Array(w * h), out = [], st = [];
    for (let p0 = 0; p0 < w * h; p0++){
      if (seen[p0] || prob[p0] < 0.3) continue;
      let x0 = w, y0 = h, x1 = 0, y1 = 0, n = 0, sum = 0; st.push(p0); seen[p0] = 1;
      while (st.length){ const p = st.pop(), x = p % w, y = (p - x) / w; n++; sum += prob[p];
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (const q of [p - 1, p + 1, p - w, p + w]){ if (q < 0 || q >= w * h || seen[q] || prob[q] < 0.3) continue; if ((q === p - 1 && x === 0) || (q === p + 1 && x === w - 1)) continue; seen[q] = 1; st.push(q); } }
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1; if (bh < 5 || bw < 8 || sum / n < 0.5) continue;
      const grow = bw * bh * 1.6 / (2 * (bw + bh));
      out.push({x: Math.max(0, x0 - grow), y: Math.max(0, y0 - grow), w: Math.min(w, x1 + grow) - Math.max(0, x0 - grow), h: Math.min(h, y1 + grow) - Math.max(0, y0 - grow)});
    }
    return out;
  }

  async function load(progress, namesGiven){
    progress = progress || (() => {});
    ort.env.wasm.wasmPaths = BASE; ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const get = async (file, label) => { const r = await fetch(BASE + file); if (!r.ok) throw new Error(label + " didn't load (" + r.status + ")");
      const total = +r.headers.get("content-length") || 0, rd = r.body.getReader(), parts = []; let got = 0;
      for (;;){ const {done, value} = await rd.read(); if (done) break; parts.push(value); got += value.length; progress(label, total ? got / total : 0); }
      const buf = new Uint8Array(got); let o = 0; parts.forEach(p => { buf.set(p, o); o += p.length; }); return buf; };
    const keys = await (await fetch(BASE + "keys.json")).json(), chars = [""].concat(keys, [" "]);
    const opt = {executionProviders: ["wasm"], graphOptimizationLevel: "all"};
    const det = await ort.InferenceSession.create(await get("det.onnx", "Finding text"), opt);
    const rec = await ort.InferenceSession.create(await get("rec.onnx", "Reading text"), opt);
    progress("Card names", 0);
    let names = namesGiven || []; if (!names.length) try{ const j = await (await fetch("https://api.scryfall.com/catalog/card-names")).json(); names = j.data || []; }catch(e){}
    const idx = nameIndex(names);

    async function findText(c){   // canvas (sides a multiple of 32) -> boxes, in the canvas's pixels
      const o = await det.run({[det.inputNames[0]]: tensor(c, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])}), t = o[det.outputNames[0]];
      return boxes(t.data, t.dims[3], t.dims[2]);
    }
    async function readLine(src, b){   // one box of text -> {text, sure}
      const H = 48, w = Math.max(16, Math.min(960, Math.ceil(H * b.w / b.h))), W = Math.max(320, Math.ceil(w / 32) * 32), c = crop(src, b.x, b.y, b.w, b.h, w, H);
      const o = await rec.run({[rec.inputNames[0]]: tensor(c, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], W)}), t = o[rec.outputNames[0]], T = t.dims[1], C = t.dims[2], d = t.data;
      let text = "", last = 0, conf = 0, n = 0;
      for (let i = 0; i < T; i++){ let best = 0, bv = -1; const off = i * C; for (let k = 0; k < C; k++) if (d[off + k] > bv){ bv = d[off + k]; best = k; }
        if (best && best !== last){ text += chars[best]; conf += bv; n++; } last = best; }
      return {text: text.trim(), sure: n ? conf / n : 0};
    }
    // a strip of the card -> its lines of text, top to bottom then left to right
    async function strip(src, x, y, w, h, outW){
      const k = outW / w, cw = Math.max(64, Math.round(outW / 32) * 32), ch = Math.max(32, Math.round(h * k / 32) * 32), c = crop(src, x, y, w, h, cw, ch), sx = w / cw, sy = h / ch, out = [];
      for (const b of await findText(c)){ const r = await readLine(src, {x: x + b.x * sx, y: y + b.y * sy, w: b.w * sx, h: b.h * sy}); if (r.text && r.sure > 0.45) out.push(Object.assign(r, {x: b.x * sx, y: b.y * sy, h: b.h * sy})); }
      return out.sort((a, b) => Math.abs(a.y - b.y) > Math.max(a.h, b.h) * 0.6 ? a.y - b.y : a.x - b.x);
    }
    // the card in the picture (box = where the outline on screen sits) -> its name, and the number at its foot
    async function read(src, box){
      const t0 = performance.now(), pad = 0.06, x = box.x - box.w * pad, w = box.w * (1 + 2 * pad), sw = src.videoWidth || src.width, sh = src.videoHeight || src.height;
      const X = Math.max(0, x), W = Math.min(sw - X, w), top = Math.max(0, box.y - box.h * pad), topH = Math.min(sh - top, box.h * (0.20 + pad));
      const title = await strip(src, X, top, W, topH, 640);
      let hit = null;
      const tries = title.map(l => l.text); if (title.length > 1) tries.unshift(title.slice(0, 2).map(l => l.text).join(" "));
      for (const t of tries){ hit = matchName(idx, t); if (hit) break; }
      const t1 = performance.now(), fy = box.y + box.h * 0.88, fh = Math.min(sh - fy, box.h * (0.12 + pad));
      const foot = fh > 8 ? await strip(src, X, fy, W, fh, 960) : [];
      return {name: hit ? hit.name : "", sure: hit ? hit.sure : 0, read: title.map(l => l.text).join(" | "), foot: foot.map(l => l.text).join(" | "), hint: footHint(foot.map(l => l.text).join(" | ")),
              ms: Math.round(performance.now() - t0), msName: Math.round(t1 - t0), names: names.length};
    }
    return {read, strip, matchName: t => matchName(idx, t), names: names.length};
  }
  self.CardReader = {load, footHint, nameIndex, matchName};
})();
