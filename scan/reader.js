// Card reader that runs on the phone itself: finds the text on a card picture and reads it (the same reader Loupe uses on
// the server, PP-OCR, run in the browser with onnxruntime-web). No picture leaves the phone.
//   const R = await CardReader.load(onProgress);  const out = await R.read(canvasOrVideo, {x, y, w, h})   // the card's box in the picture
(() => {
  const BASE = new URL(".", document.currentScript.src).href;
  const norm = s => String(s).toLowerCase().replace(/['’]/g, "").replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();

  // ---- names: every real card name; a two-faced card answers to its front face
  // Spaces are dropped before comparing: the reader often runs words together ("OrcGeneral", "LordofTresserhorn").
  const squash = s => norm(s).replace(/ /g, "");
  function nameIndex(names){
    const by = new Map(), lens = new Map(), back = new Set(), add = (k, front, isBack) => { if (k && !by.has(k)){ by.set(k, front); if (isBack) back.add(k); (lens.get(k.length) || lens.set(k.length, []).get(k.length)).push(k); } };
    names.forEach(n => { const f = n.split(" // ")[0].trim(); add(squash(f), f); });
    names.forEach(n => { if (n.includes(" // ")){ const f = n.split(" // ")[0].trim(); add(squash(n), f); n.split(" // ").slice(1).forEach(p => add(squash(p), f, true)); } });   // the other half's own name ("Warden" of Warrant // Warden): known, but weak - it is also the tail of other names
    return {by, lens, back, keys: [...by.keys()]};
  }
  function lev(a, b, max){   // edit distance, giving up past max
    if (Math.abs(a.length - b.length) > max) return max + 1;
    let prev = Array.from({length: b.length + 1}, (_, i) => i);
    for (let i = 1; i <= a.length; i++){ const cur = [i]; let low = i;
      for (let j = 1; j <= b.length; j++){ cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)); if (cur[j] < low) low = cur[j]; }
      if (low > max) return max + 1; prev = cur; }
    return prev[b.length];
  }
  // -> {name, sure} or null. sure 1: the letters are exactly a card's name (minus stray mana-cost letters). Below 1: the one
  // clearly closest name (a letter or two misread), or the only name that starts with what was read (a long title cut short).
  function matchName(idx, text, opt){
    const hit = (k, sure) => idx.back.has(k) ? {name: idx.by.get(k), sure: Math.min(sure, 0.8), half: true} : {name: idx.by.get(k), sure};
    const toks = norm(text).split(" ").filter(Boolean); if (!toks.length) return null;
    for (let cut = 0; cut <= Math.min(3, toks.length - 1); cut++){
      if (cut && toks[toks.length - cut].length > 2) break;
      const k = toks.slice(0, toks.length - cut).join(""); if (k.length >= 3 && idx.by.has(k)) return hit(k, 1);
    }
    const t0 = toks.join("");
    // the mana cost glued on the end of a title-bar read: a digit and whatever follows it ("serraaviary3", "spiritmirror2x")
    const td = t0.replace(/\d.{0,2}$/, ""); if (td !== t0 && td.length >= 4 && idx.by.has(td)) return hit(td, 1);
    const t = td.length >= 4 ? td : t0;
    // a stray letter or two at the end (a mana symbol read as a letter: "warmthw"), or one at the start (the frame's edge)
    for (const c of [t.slice(0, -1), t.slice(0, -2), t.slice(1)]) if (c.length >= 5 && idx.by.has(c) && !idx.back.has(c)) return {name: idx.by.get(c), sure: 0.9};
    if (t.length < (opt && opt.strip ? 6 : 7)) return null;   // a short scrap ("Dream", "Flying") is never guessed at - six letters only from the name strip itself ("Kismec")
    const max = t.length < 7 ? 1 : Math.max(1, Math.floor(t.length * 0.15)); let best = null, d1 = max + 1, d2 = max + 1;
    for (let n = t.length - max; n <= t.length + max; n++) for (const k of idx.lens.get(n) || []){
      const d = lev(t, k, max + 1); if (d < d1){ d2 = d1; d1 = d; best = k; } else if (d < d2) d2 = d; }
    if (best && d1 <= max && d2 - d1 >= 1) return {name: idx.by.get(best), sure: +(1 - d1 / t.length).toFixed(2)};
    if (t.length >= 10){ let only = null, n = 0; for (const k of idx.keys){ if (k.length > t.length && k.length <= t.length * 1.7 && k.startsWith(t)){ only = k; if (++n > 1) break; } }
      if (n === 1) return {name: idx.by.get(only), sure: 0.8}; }
    return null;
  }
  function footHint(text){   // the small print at the foot: "004/361" or "R 0112" is the collector number, "CLB • EN" the set
    const nums = [], sets = []; let m;
    const a = /(?<!\d)(\d{1,4})\s*\/\s*\d{2,4}(?!\d)/g, b = /(?<![A-Za-z0-9])[CURMSLTPV]\s?(0\d{3})(?!\d)/g, c = /(?<![A-Za-z0-9])([A-Z0-9]{3,5})\s*[•·.*+:-]\s*EN/g, d = /(?<![A-Za-z0-9])([A-Z][A-Z0-9]{2,3})EN[A-Z]{0,7}(?![a-z])/g;
    while ((m = a.exec(text))) nums.push(String(parseInt(m[1], 10))); while ((m = b.exec(text))) nums.push(String(parseInt(m[1], 10))); while ((m = c.exec(text))) sets.push(m[1].toLowerCase());
    if (!sets.length) while ((m = d.exec(text))) sets.push(m[1].toLowerCase());   // the dot between set code and language not read ("SLZEN...")
    return {nums: [...new Set(nums)], sets: [...new Set(sets)]};
  }

  // ---- pictures -> the numbers the two models want
  function crop(src, x, y, w, h, outW, outH){
    const c = document.createElement("canvas"); c.width = outW; c.height = outH;
    const g = c.getContext("2d", {willReadFrequently: true}); g.imageSmoothingQuality = "high"; g.drawImage(src, x, y, w, h, 0, 0, outW, outH); return c;
  }
  function tensor(c, mean, std, padW, stretch){   // BGR, channel-first, as the models were trained
    const w = c.width, h = c.height, W = padW || w, d = c.getContext("2d", {willReadFrequently: true}).getImageData(0, 0, w, h).data, out = new Float32Array(3 * h * W);
    if (stretch){   // faint lettering (dark ink on a dark title bar): spread what's there over the full range of light to dark
      const hist = new Uint32Array(256); for (let i = 0; i < d.length; i += 4) hist[(d[i] * 3 + d[i + 1] * 6 + d[i + 2]) / 10 | 0]++;
      let lo = 0, hi = 255, n = 0; const cut = (d.length / 4) * 0.02; while (lo < 255 && (n += hist[lo]) < cut) lo++; n = 0; while (hi > 0 && (n += hist[hi]) < cut) hi--;
      if (hi - lo > 12 && hi - lo < 200){ const k = 255 / (hi - lo); for (let i = 0; i < d.length; i += 4) for (let j = 0; j < 3; j++) d[i + j] = Math.max(0, Math.min(255, (d[i + j] - lo) * k)); }
    }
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
    async function readLine(src, b, stretch){   // one box of text -> {text, sure}
      const H = 48, w = Math.max(16, Math.min(960, Math.ceil(H * b.w / b.h))), W = Math.max(320, Math.ceil(w / 32) * 32), c = crop(src, b.x, b.y, b.w, b.h, w, H);
      const o = await rec.run({[rec.inputNames[0]]: tensor(c, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], W, stretch)}), t = o[rec.outputNames[0]], T = t.dims[1], C = t.dims[2], d = t.data;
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
    // The card can be anywhere in the picture and any size (every stand is different): its name says where it is, the
    // type line under the art says how big it is - the same way the binder pages are read. Once a card has been found,
    // the next look starts in that same spot (cards land in the same place on a stand), which is quicker.
    const TYPE = ["legendary", "basic", "snow", "kindred", "tribal", "world", "token", "artifact", "enchantment", "creature", "land", "instant", "sorcery", "planeswalker", "battle", "summon", "enchant ", "interrupt"];
    const isType = t => { t = t.trim(); if (!(t.length >= 3 && t.length < 50 && /^[A-Z]/.test(t) && !/[.,]/.test(t))) return false;
      const l = t.toLowerCase(); return TYPE.some(w => l.startsWith(w)) || TYPE.some(w => w.length >= 6 && l.length >= w.length - 1 && lev(l.slice(0, w.length), w, 1) <= 1); };   // ("Soreery": one letter misread)
    let spot = null, misses = 0, lost = 0, blank = 0, Hmem = 0, home = null, fastDone = false, bare = 0, stillNow = true;   // home: where a card whose type line was read sat - on a stand, where every card sits
    try{ const m = JSON.parse(localStorage.getItem("scanHome") || "null"); if (m && m.H > 50){ Hmem = m.H; home = m.home; } }catch(e){}   // Hmem: how tall a card is in this camera's picture, learned when a type line was read (a stand never changes it)
    async function look(src, x, y, w, h, outW, most){   // most: how many pieces of text to try as the name   // one region -> {card box, name...} or {raw}
      const k = outW / w, cw = Math.max(64, Math.round(outW / 32) * 32), ch = Math.max(64, Math.round(h * k / 32) * 32), c = crop(src, x, y, w, h, cw, ch), sx = w / cw, sy = h / ch;
      const bs = (await findText(c)).map(b => ({x: x + b.x * sx, y: y + b.y * sy, w: b.w * sx, h: b.h * sy})).sort((a, b) => a.y - b.y);
      // The name is the topmost text on a card, and on a stand there is nothing above the card: only the top few pieces
      // are tried. (Reading every line of the text box is what made a card with a hard-to-read name take seconds a look.)
      const order = bs.filter(b => b.h >= 7 && b.w >= b.h * 2).slice(0, most || 3);
      let title = null, hit = null, raw = [], tried = 0, Hh = Hmem;
      // A stylised or faint title often comes back as two or three scraps on one line. When the top line is in pieces
      // (and a card's size is known), read the whole title bar in one go, from the leftmost scrap - before trying the scraps.
      const wide = async (x0, yc, hh) => { const W0 = 0.716 * Hh, th = Math.max(hh, 0.058 * Hh);
        for (const st of [false, true]){ const rect = {x: Math.max(0, x0 - 0.012 * W0), y: Math.max(0, yc - th / 2), w: 0.74 * W0, h: th};
          const r = await readLine(src, rect, st); tried++; if (!r.text || r.sure < 0.35) continue;
          raw.push("{" + r.text + "}"); let m = matchName(idx, r.text, {strip: true}); if (m && (m.half || (m.sure < 1 && isType(r.text)))) m = null;
          if (m){ title = rect; title.t = r.text; hit = m.sure === 1 ? {name: m.name, sure: 0.95} : m; return true; } }
        return false; };
      const top = order[0] ? order.filter(b => Math.abs(b.y + b.h / 2 - (order[0].y + order[0].h / 2)) < 0.6 * order[0].h) : [];
      const left = top.length ? top.reduce((a, b) => b.x < a.x ? b : a) : null;

      // The name is the topmost text on a card: stop at the first line that is a card name. Whatever else is in view
      // (a keyboard's key legends, a monitor) is skipped where it's plainly not a name (too short a box), and read otherwise.
      for (const b of order){
        if (title || tried >= 8) continue;
        tried++;
        const r = await readLine(src, b); if (!r.text || r.sure < 0.4) continue;
        raw.push(r.text); b.t = r.text; let m = matchName(idx, r.text);
        if (m && m.sure < 1 && isType(r.text)) m = null;   // "Enchantment" is a type line, not the start of "Enchantmentize"
        const ycb = b.y + b.h / 2;
        if (m && bs.some(n => n !== b && n.x + n.w <= b.x + 0.5 * b.h && b.x - (n.x + n.w) < 3 * b.h && n.w > 1.5 * n.h && Math.abs(n.y + n.h / 2 - ycb) < 0.5 * b.h)) m = null;   // "Warden" with "Soul" just before it: the tail of a name, never the card
        {   // a title the detector cut in two (glare, odd lettering): the piece to its right on the same line, joined on.
            // And the other way round: a piece that is a card name by itself ("Serra") but has more lettering right after it
            // is only the start of a longer name ("Serra Aviary") - never taken as the card.
          const yc = b.y + b.h / 2, nx = bs.filter(n => n !== b && n.x > b.x && Math.abs(n.y + n.h / 2 - yc) < 0.5 * b.h && n.x - (b.x + b.w) < 3 * b.h).sort((p, q) => p.x - q.x)[0];
          if (nx){ const r2 = nx.t != null ? {text: nx.t} : await readLine(src, nx); nx.t = r2.text || "";
            if (nx.t){ const j = matchName(idx, r.text + " " + nx.t);
              if (j && j.sure === 1 && j.name !== (m && m.name)) m = {name: j.name, sure: m ? 1 : 0.9};
              else if (j && !m) m = j;
              else if (m && norm(nx.t).replace(/ /g, "").length >= 3 && !(j && j.name === m.name)) m = null; } }
        }
        if (m){ title = b; hit = m; break; }
      }
      // No card read yet on this phone, so no size learned: the card's own text gives it, near enough - its lines run
      // from the name at the top to the small print at the foot.
      if (!title && !Hmem && left && bs.length >= 5){ const col = bs.filter(b => b.y >= left.y && b.x + b.w / 2 > left.x - 2 * left.h), est = (Math.max(...col.map(b => b.y + b.h)) - left.y) / 0.885;
        if (est / left.h >= 12 && est / left.h <= 40) Hh = est; }
      if (!title && Hh){
        // The name didn't read as found (faint lettering on some old frames, a showcase title in scraps). The type line
        // reads fine on those cards, and the name sits a known distance above it, starting at the same left edge: read
        // that strip of the title bar directly - as it is, then with its contrast stretched.
        let ty = order.find(b => b.t && isType(b.t));
        if (!ty && left){ let n = 0; for (const b of bs){ const dy = b.y + b.h / 2 - (left.y + left.h / 2); if (Math.abs(dy - 0.514 * Hh) > 0.1 * Hh || n++ >= 2) continue;
          if (b.t == null){ b.t = (await readLine(src, b)).text || ""; tried++; } if (isType(b.t)){ ty = b; break; } } }
        if (ty){ const tyc = ty.y + ty.h / 2, row = bs.filter(b => Math.abs(b.y + b.h / 2 - tyc) < 0.6 * ty.h), x0 = Math.min(...row.map(b => b.x)), W0 = 0.716 * Hh, th = 0.058 * Hh;
          outer: for (const dy of [0, -0.02, 0.02]) for (const st of [false, true]){
            const rect = {x: Math.max(0, x0 - 0.012 * W0), y: Math.max(0, tyc - 0.514 * Hh + dy * Hh - th / 2), w: 0.74 * W0, h: th};
            const r = await readLine(src, rect, st); tried++; if (!r.text || r.sure < 0.35) continue;
            raw.push("[" + r.text + "]"); let m = matchName(idx, r.text, {strip: true}); if (m && (m.half || (m.sure < 1 && isType(r.text)))) m = null;
            if (m){ title = rect; title.t = r.text; hit = m.sure === 1 ? {name: m.name, sure: 0.95} : m; break outer; } }
        }
        // An old frame with no type line read ("Enchant World"), and the name band not picked out: the artist line at the
        // foot is - "Illus. ..." sits centred, a known distance under the name. Read the name's strip from there.
        if (!title && !home){ const isIl = t => /^[il1|]{2,4}us\b|^[il1|]{2,4}us[.,: ]/i.test(String(t || "").trim());
          let il = bs.find(b => isIl(b.t));
          if (!il && order[0]){ let n = 0; for (const b of bs){ if (b.t != null || b.y - order[0].y < 0.55 * Hh || b.w < 4 * b.h || n++ >= 2) continue;
            b.t = (await readLine(src, b)).text || ""; tried++; if (isIl(b.t)){ il = b; break; } } }
          if (il){ const cx = il.x + il.w / 2, iyc = il.y + il.h / 2, W0 = 0.716 * Hh, th = 0.062 * Hh;
            outer2: for (const dy of [0, -0.022, 0.022]) for (const st of [false, true]){
              const rect = {x: Math.max(0, cx - W0 / 2 + 0.07 * W0), y: Math.max(0, iyc - 0.853 * Hh + dy * Hh - th / 2), w: 0.76 * W0, h: th};
              const r = await readLine(src, rect, st); tried++; if (!r.text || r.sure < 0.35) continue;
              raw.push("(" + r.text + ")"); let m = matchName(idx, r.text, {strip: true}); if (m && (m.half || (m.sure < 1 && isType(r.text)))) m = null;
              if (m){ title = {x: cx - W0 / 2 + 0.085 * W0, y: rect.y, w: rect.w, h: th}; title.t = r.text; hit = m.sure === 1 ? {name: m.name, sure: 0.95} : m; break outer2; } } } }
        // no type line to go by: the whole width of the title bar from the leftmost piece of the top line
        if (!title && left && !isType(left.t || "")) await wide(left.x, left.y + left.h / 2, left.h);
      }
      // Still no name, but something is lying where cards lie on this stand: read the strip where its name must be
      // (an old frame's dark, textured name band is often not picked out as text at all).
      if (!title && home && Hmem && bs.length >= 3 && !fastDone){ const W0 = home.w, th = 0.075 * home.h;
        for (const st of [false, true]){
          const rect = {x: Math.max(0, home.x + 0.07 * W0), y: Math.max(0, home.y + 0.072 * home.h - th / 2), w: 0.76 * W0, h: th};
          const r = await readLine(src, rect, st); tried++; if (!r.text || r.sure < 0.35) continue;
          raw.push("<" + r.text + ">"); let m = matchName(idx, r.text, {strip: true}); if (m && (m.half || (m.sure < 1 && isType(r.text)))) m = null;
          if (m){ title = {x: home.x + 0.085 * W0, y: home.y + 0.072 * home.h - 0.029 * home.h, w: rect.w, h: 0.058 * home.h}; title.t = r.text; hit = m.sure === 1 ? {name: m.name, sure: 0.95} : m; break; } }
      }
      if (!title) return {raw, boxes: bs.length, tried};
      let H = 0, typed = false, looks = 0;
      // the type line: the first text under the art (art has none) - or, once a card's size is known, the text at that distance
      for (const b of bs){ const dy = (b.y + b.h / 2) - (title.y + title.h / 2); if (dy < 5 * title.h || dy > 18 * title.h || Math.abs(b.x - title.x) > 6 * title.h) continue;
        if (Hmem && Math.abs(dy - 0.514 * Hmem) > 0.11 * Hmem) continue;
        if (++looks > 4) break;
        const t = b.t || (await readLine(src, b)).text; if (isType(t)){ H = dy / 0.514; break; } }
      if (H / title.h >= 12 && H / title.h <= 40){ typed = true; Hmem = Hmem && Math.abs(H - Hmem) < 0.2 * Hmem ? 0.6 * Hmem + 0.4 * H : H; }
      else H = Hh || 21.5 * title.h * 0.78;   // no type line read: the size learned from earlier cards, else a guess from the lettering
      const W = 0.716 * H, card = {x: title.x - 0.085 * W, y: title.y + title.h / 2 - 0.072 * H, w: W, h: H};
      // a card for certain: its type line was read, or it sits just where the last such card sat (a word in a text box does neither)
      const placed = !!home && Math.abs(card.y - home.y) < 0.22 * H && Math.abs(card.x - home.x) < 0.3 * W;
      if (typed && stillNow){ home = card; try{ localStorage.setItem("scanHome", JSON.stringify({H: Hmem, home})); }catch(e){} }
      return {card, name: hit.name, sure: hit.sure, raw, boxes: bs.length, tried, typed, real: typed || placed};
    }
    async function read(src, area, opt){   // area: the part of the picture to search (the whole frame when left out). Name only - readFoot is a second, optional step
      const t0 = performance.now(), sw = src.videoWidth || src.width, sh = src.videoHeight || src.height;
      area = area || {x: 0, y: 0, w: sw, h: sh};
      let f = null, quick = false; stillNow = !opt || opt.still !== false;
      // On a stand every card lies in the same place: read the strip where its name is, straight off - no searching for
      // text first. Taken only when it is exactly a card's name; anything else goes the long way below.
      fastDone = false;
      if (home && Hmem && !(opt && opt.precise)){ const th = 0.075 * home.h; let best = null, txt = "";
        for (const dx of [0.02, 0.065]){   // from the card's edge, then from just inside it (the dark border can turn an S into a B)
          const rect = {x: Math.max(0, home.x + dx * home.w), y: Math.max(0, home.y + 0.072 * home.h - th / 2), w: (0.84 - dx) * home.w, h: th};
          const r = await readLine(src, rect); if (!r.text || r.sure < 0.5){ if (dx === 0.02) bare++; break; }   // nothing lettered there: no card
          bare = 0;
          let m = matchName(idx, r.text, {strip: true}); if (m && (m.half || (m.sure < 1 && isType(r.text)))) m = null;
          if (m && (!best || m.sure > best.sure)){ best = m; txt = r.text; } if (best && best.sure === 1) break; }
        fastDone = true;
        if (opt && opt.quickOnly){ misses++; return {name: "", sure: 0, read: txt || "", ms: Math.round(performance.now() - t0), card: null, boxes: 5, tried: 1, quick: true}; }   // something is moving there (a hand, a card on its way): the long search waits until it lies still
        if (bare && bare % 4){ misses++; return {name: "", sure: 0, read: "", ms: Math.round(performance.now() - t0), card: null, boxes: 0, tried: 1, quick: true}; }   // (every fourth time the whole search runs anyway: a card lying somewhere else, a name band too faint for this)
        if (best){ misses = 0; lost = 0; spot = home; return {name: best.name, sure: best.sure === 1 ? 0.95 : best.sure, read: "=" + txt, ms: Math.round(performance.now() - t0), card: home, boxes: 9, tried: 1, quick: true, typed: false, real: true, fast: true}; } }
      const at = home || (misses < 2 ? spot : null);
      if (at){   // where cards sit on this stand (or where the last one was): its top (name down to type line), with room either side - a quick look
        const x = Math.max(0, at.x - at.w * 0.3), y = Math.max(0, at.y - at.h * 0.35), w = Math.min(sw - x, at.w * 1.6), h = Math.min(sh - y, at.h * 1.25);   // (a card is set down by hand: not in quite the same place twice)
        f = await look(src, x, y, w, h, 544, 3); quick = true; }
      if ((!f || !f.card) && (!at || misses % (home ? 9 : 3) === 2)){ f = await look(src, area.x, area.y, area.w, area.h, 736, 6); quick = false; }   // the whole view: when there's no known spot, or the quick look keeps coming up empty
      const ms = Math.round(performance.now() - t0);
      blank = (f.boxes || 0) === 0 ? blank + 1 : 0;   // an empty tray: no point reading the name strip until something shows up
      if (!f.card){ misses++; if (misses >= 2) spot = null; lost = (f.boxes || 0) >= 4 ? lost + 1 : 0; if (lost > 25) home = null; /* a card is there, look after look, and nothing reads where cards used to lie: the stand has moved (an empty tray says nothing) */ return {name: "", sure: 0, read: (f.raw || []).slice(-4).join(" | "), ms, card: null, boxes: f.boxes, tried: f.tried, quick}; }
      misses = 0; lost = 0; spot = f.typed || Hmem ? f.card : null;   // only a box of known size is worth going back to
      return {name: f.name, sure: f.sure, read: f.raw.slice(-1)[0] || "", ms, card: f.card, typed: f.typed, real: f.real, boxes: f.boxes, tried: f.tried, quick};
    }
    async function readFoot(src, c){   // the small print at the foot of a found card -> its collector number / set code
      const t0 = performance.now(), sw = src.videoWidth || src.width, sh = src.videoHeight || src.height;
      const fx = Math.max(0, c.x - c.w * 0.03), fy = Math.min(sh - 8, c.y + c.h * 0.895), fw = Math.min(sw - fx, c.w * 1.06), fh = Math.min(sh - fy, c.h * 0.14);
      if (fh < 8 || fw < 40) return {foot: "", hint: {nums: [], sets: []}, ms: 0};
      // tiny print: looked for at one and a half times its size in the picture
      const foot = await strip(src, fx, fy, fw, fh, Math.min(1600, Math.max(640, Math.round(fw * 1.5)))), ft = foot.map(l => l.text).join(" | ");
      return {foot: ft, hint: footHint(ft), ms: Math.round(performance.now() - t0)};
    }
    return {read, readFoot, strip, matchName: t => matchName(idx, t), names: names.length, home: () => home};
  }
  self.CardReader = {load, footHint, nameIndex, matchName};
})();
