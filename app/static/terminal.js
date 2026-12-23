/* Terminal page: watchlist, TradingView-style chart with indicators, gated order ticket, positions dock.
   Charts: TradingView Lightweight Charts v5 (Apache-2.0, vendored in static/vendor). All indicators are computed
   in the browser from the candles served by /api/chart. Orders go only through the existing gated endpoints. */
(function () {
  "use strict";
  const LW = window.LightweightCharts;
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  const store = { get: (k, d) => { try { return JSON.parse(localStorage.getItem("tm." + k)) ?? d; } catch (_) { return d; } }, set: (k, v) => localStorage.setItem("tm." + k, JSON.stringify(v)) };
  const inr = (x, d = 2) => x == null || Number.isNaN(+x) ? "–" : Number(x).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
  const sgn = (x, d = 2) => x == null ? "–" : (x >= 0 ? "+" : "") + Number(x).toFixed(d);
  const cls = (x) => x == null ? "" : x > 0 ? "pos" : x < 0 ? "neg" : "";
  const getJ = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || "HTTP " + r.status); return r.json(); };
  const post = async (u, b) => { const r = await fetch(u, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b || {}) }); const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.detail || "HTTP " + r.status); return j; };
  function toast(msg, kind) {
    const t = el("div", "toast " + (kind || ""), msg); (document.getElementById("toasts") || document.body).appendChild(t); setTimeout(() => t.remove(), 5200);
  }

  // ------------------------------------------------------------------ indicator maths
  const nan = NaN;
  function sma(v, n) { const o = new Array(v.length).fill(nan); let s = 0; for (let i = 0; i < v.length; i++) { s += v[i]; if (i >= n) s -= v[i - n]; if (i >= n - 1) o[i] = s / n; } return o; }
  function ema(v, n) { const o = new Array(v.length).fill(nan), k = 2 / (n + 1); let p = nan; for (let i = 0; i < v.length; i++) { if (i === n - 1) { let s = 0; for (let j = 0; j < n; j++) s += v[j]; p = s / n; o[i] = p; } else if (i >= n) { p = v[i] * k + p * (1 - k); o[i] = p; } } return o; }
  function rma(v, n) { const o = new Array(v.length).fill(nan); let p = nan; for (let i = 0; i < v.length; i++) { if (i === n - 1) { let s = 0; for (let j = 0; j < n; j++) s += v[j]; p = s / n; o[i] = p; } else if (i >= n) { p = (p * (n - 1) + v[i]) / n; o[i] = p; } } return o; }
  function rsi(c, n = 14) { const g = [0], l = [0]; for (let i = 1; i < c.length; i++) { const d = c[i] - c[i - 1]; g.push(Math.max(d, 0)); l.push(Math.max(-d, 0)); } const ag = rma(g.slice(1), n), al = rma(l.slice(1), n); const o = new Array(c.length).fill(nan); for (let i = 0; i < ag.length; i++) { if (!Number.isNaN(ag[i])) o[i + 1] = al[i] === 0 ? 100 : 100 - 100 / (1 + ag[i] / al[i]); } return o; }
  function trueRange(C) { return C.map((b, i) => i === 0 ? b.high - b.low : Math.max(b.high - b.low, Math.abs(b.high - C[i - 1].close), Math.abs(b.low - C[i - 1].close))); }
  function atr(C, n = 14) { return rma(trueRange(C), n); }
  function macd(c, f = 12, s = 26, g = 9) { const ef = ema(c, f), es = ema(c, s); const m = c.map((_, i) => Number.isNaN(ef[i]) || Number.isNaN(es[i]) ? nan : ef[i] - es[i]); const first = m.findIndex((x) => !Number.isNaN(x)); const sig = new Array(c.length).fill(nan); if (first >= 0) { const e = ema(m.slice(first), g); e.forEach((x, i) => { sig[i + first] = x; }); } return { m, sig, h: m.map((x, i) => Number.isNaN(x) || Number.isNaN(sig[i]) ? nan : x - sig[i]) }; }
  function boll(c, n = 20, k = 2) { const mid = sma(c, n), up = [], lo = []; for (let i = 0; i < c.length; i++) { if (Number.isNaN(mid[i])) { up.push(nan); lo.push(nan); continue; } let s = 0; for (let j = i - n + 1; j <= i; j++) s += (c[j] - mid[i]) ** 2; const sd = Math.sqrt(s / n); up.push(mid[i] + k * sd); lo.push(mid[i] - k * sd); } return { mid, up, lo }; }
  function stoch(C, n = 14, d = 3) { const k = C.map((b, i) => { if (i < n - 1) return nan; let hh = -Infinity, ll = Infinity; for (let j = i - n + 1; j <= i; j++) { hh = Math.max(hh, C[j].high); ll = Math.min(ll, C[j].low); } return hh === ll ? 50 : (b.close - ll) / (hh - ll) * 100; }); return { k, d: sma(k.map((x) => Number.isNaN(x) ? 0 : x), d).map((x, i) => i < n - 1 + d - 1 ? nan : x) }; }
  function vwapSession(C) { const o = []; let day = null, pv = 0, vv = 0; for (const b of C) { const d = Math.floor(b.time / 86400); if (d !== day) { day = d; pv = 0; vv = 0; } const tp = (b.high + b.low + b.close) / 3; pv += tp * b.volume; vv += b.volume; o.push(vv > 0 ? pv / vv : nan); } return o; }
  function supertrend(C, n = 10, m = 3) {
    const a = atr(C, n), up = [], dn = [], val = [], dir = []; let fu = nan, fl = nan, d = 1;
    for (let i = 0; i < C.length; i++) {
      if (Number.isNaN(a[i])) { val.push(nan); dir.push(0); continue; }
      const hl = (C[i].high + C[i].low) / 2, bu = hl + m * a[i], bl = hl - m * a[i];
      fu = Number.isNaN(fu) || bu < fu || C[i - 1].close > fu ? bu : fu; fl = Number.isNaN(fl) || bl > fl || C[i - 1].close < fl ? bl : fl;
      if (d === 1 && C[i].close < fl) d = -1; else if (d === -1 && C[i].close > fu) d = 1;
      val.push(d === 1 ? fl : fu); dir.push(d);
    }
    return { val, dir };
  }
  function heikin(C) { const o = []; C.forEach((b, i) => { const c = (b.open + b.high + b.low + b.close) / 4, op = i === 0 ? (b.open + b.close) / 2 : (o[i - 1].open + o[i - 1].close) / 2; o.push({ time: b.time, open: op, high: Math.max(b.high, op, c), low: Math.min(b.low, op, c), close: c, volume: b.volume }); }); return o; }

  // ------------------------------------------------------------------ indicator registry
  const OVERLAYS = [
    { id: "ema9", name: "EMA 9", color: "#f5b942", fn: (C, c) => ema(c, 9) }, { id: "ema21", name: "EMA 21", color: "#5aa9ff", fn: (C, c) => ema(c, 21) },
    { id: "ema50", name: "EMA 50", color: "#e879f9", fn: (C, c) => ema(c, 50) }, { id: "ema200", name: "EMA 200", color: "#ef6a6a", fn: (C, c) => ema(c, 200) },
    { id: "sma20", name: "SMA 20", color: "#9ca3af", fn: (C, c) => sma(c, 20) }, { id: "sma50", name: "SMA 50", color: "#34d399", fn: (C, c) => sma(c, 50) },
    { id: "sma200", name: "SMA 200", color: "#fb923c", fn: (C, c) => sma(c, 200) },
    { id: "vwap", name: "VWAP (session)", color: "#22d3ee", fn: (C) => vwapSession(C), intraday: true },
  ];
  const PANES = [{ id: "rsi", name: "RSI 14" }, { id: "macd", name: "MACD 12 26 9" }, { id: "stoch", name: "Stochastic 14 3" }, { id: "atr", name: "ATR 14" }];
  const DEFAULT_ON = ["vol", "ema9", "ema21", "vwap", "rsi"];

  // ------------------------------------------------------------------ state
  const S = { sym: store.get("sym", "RELIANCE"), tf: store.get("tf", "5m"), type: store.get("type", "candles"), on: new Set(store.get("on", DEFAULT_ON)),
              levels: store.get("levels", true), candles: [], prevClose: null, quote: null, wl: [], filter: "all", q: "", side: "BUY", chart: null, series: {}, names: [],
              lines: [], cockpit: null, swPos: null, dock: "pos", wlTimer: null, chTimer: null, built: false, armed: false };

  { // deep links: ?tab=terminal&sym=INFY&tf=1D&ind=ema50,bb,macd
    const q = new URLSearchParams(location.search);
    if (q.get("sym")) S.sym = q.get("sym").toUpperCase();
    if (["5m", "15m", "30m", "1h", "1D", "1W"].includes(q.get("tf"))) S.tf = q.get("tf");
    if (q.get("ind")) S.on = new Set(["vol", ...q.get("ind").split(",").filter(Boolean)]);
  }

  // ------------------------------------------------------------------ DOM
  function build() {
    const root = $("pgTerminal"); if (S.built) return; S.built = true;
    root.innerHTML = `
    <div class="tm">
      <section class="tm-watch">
        <div class="tm-wl-head"><input class="tm-search" id="tmSearch" placeholder="Search Nifty 100  ( / )" autocomplete="off">
          <div class="tm-pills" id="tmPills"></div></div>
        <div class="tm-wl" id="tmWl"></div><div class="tm-foot" id="tmWlFoot"></div>
      </section>
      <section class="tm-center">
        <div class="tm-bar">
          <div class="tm-title"><b id="tmSym">—</b><span class="ltp" id="tmLtp">–</span><span class="chg" id="tmChg"></span></div>
          <div class="tm-seg" id="tmTf"></div>
          <select id="tmType" title="Chart type"><option value="candles">Candles</option><option value="hollow">Hollow candles</option><option value="ha">Heikin-Ashi</option><option value="bars">Bars</option><option value="line">Line</option><option value="area">Area</option></select>
          <button class="btn sm" id="tmInd">ƒx Indicators</button>
          <label class="muted" style="font-size:11.5px;display:flex;gap:5px;align-items:center;cursor:pointer"><input type="checkbox" id="tmLevels"> Trade levels</label>
          <span class="tm-spacer"></span><span class="muted mono" id="tmMeta" style="font-size:11px"></span>
          <button class="btn sm" id="tmFit" title="Fit all data">⤢</button>
        </div>
        <div class="tm-chartwrap" id="tmWrap"><div id="tmChart"></div><div class="tm-legend" id="tmLegend"></div><div class="tm-empty hidden" id="tmEmpty"></div></div>
      </section>
      <section class="tm-right" id="tmRight"></section>
      <section class="tm-dock">
        <div class="tm-tabs" id="tmTabs"></div><div class="tm-dockbody" id="tmDock"></div>
      </section>
    </div>`;
    // pills
    const pills = $("tmPills");
    [["all", "All"], ["ideas", "Intraday ideas"], ["swing", "Swing"], ["up", "Gainers"], ["down", "Losers"]].forEach(([k, t]) => { const b = el("button", "tm-pill" + (k === S.filter ? " on" : ""), t); b.onclick = () => { S.filter = k; pills.querySelectorAll(".tm-pill").forEach((x) => x.classList.toggle("on", x === b)); drawWl(); }; pills.appendChild(b); });
    $("tmSearch").oninput = (e) => { S.q = e.target.value.trim().toUpperCase(); drawWl(); };
    $("tmSearch").onkeydown = (e) => { if (e.key === "Enter") { const f = filtered()[0]; if (f) select(f.symbol); } };
    // timeframes
    const tfs = $("tmTf"); [["5m", "5m"], ["15m", "15m"], ["30m", "30m"], ["1h", "1H"], ["1D", "1D"], ["1W", "1W"]].forEach(([k, t]) => { const b = el("button", k === S.tf ? "on" : "", t); b.dataset.tf = k; b.onclick = () => setTf(k); tfs.appendChild(b); });
    $("tmType").value = S.type; $("tmType").onchange = (e) => { S.type = e.target.value; store.set("type", S.type); rebuildChart(); };
    $("tmLevels").checked = S.levels; $("tmLevels").onchange = (e) => { S.levels = e.target.checked; store.set("levels", S.levels); drawLevels(); };
    $("tmFit").onclick = () => S.chart && S.chart.timeScale().fitContent();
    $("tmInd").onclick = (e) => { e.stopPropagation(); openIndicators(e.currentTarget); };
    document.addEventListener("click", (e) => { const p = $("tmPop"); if (p && !p.contains(e.target)) p.remove(); });
    document.addEventListener("keydown", (e) => { if (!visible() || e.ctrlKey || e.metaKey) return; if (e.key === "/" && !e.target.matches("input,select,textarea")) { e.preventDefault(); $("tmSearch").focus(); } });
    new ResizeObserver(() => resize()).observe($("tmWrap"));
    // dock tabs
    const tabs = $("tmTabs"); [["pos", "Positions"], ["ideas", "Trade ideas"], ["act", "Activity"]].forEach(([k, t]) => { const b = el("button", "tm-tab" + (k === S.dock ? " on" : ""), t); b.dataset.k = k; b.onclick = () => { S.dock = k; tabs.querySelectorAll(".tm-tab").forEach((x) => x.classList.toggle("on", x === b)); drawDock(); }; const n = el("span", "n", "0"); n.id = "tmN_" + k; b.appendChild(n); tabs.appendChild(b); });
  }
  const visible = () => { const p = $("pgTerminal"); return p && !p.classList.contains("hidden"); };

  // ------------------------------------------------------------------ watchlist
  function filtered() {
    let r = S.wl.slice();
    if (S.q) r = r.filter((x) => x.symbol.includes(S.q) || (x.sector || "").toUpperCase().includes(S.q));
    if (S.filter === "ideas") r = r.filter((x) => x.idea); else if (S.filter === "swing") r = r.filter((x) => x.swing);
    else if (S.filter === "up") r = r.filter((x) => (x.chg_pct ?? 0) > 0).sort((a, b) => b.chg_pct - a.chg_pct);
    else if (S.filter === "down") r = r.filter((x) => (x.chg_pct ?? 0) < 0).sort((a, b) => a.chg_pct - b.chg_pct);
    return r;
  }
  function drawWl() {
    const box = $("tmWl"); box.replaceChildren();
    filtered().forEach((r) => {
      const row = el("div", "tm-row" + (r.symbol === S.sym ? " sel" : "")); row.onclick = () => select(r.symbol);
      const l = el("div"), s = el("div", "sym"); s.appendChild(el("span", "", r.symbol));
      if (r.idea) s.appendChild(el("span", "tm-badge " + (r.idea.side === "BUY" ? "buy" : "sell"), r.idea.side === "BUY" ? "B" : "S"));
      if (r.swing) s.appendChild(el("span", "tm-badge sw", "SW"));
      if (r.ca) { const b = el("span", "tm-badge ca", "CA"); b.title = r.ca === "BLOCK" ? "Split/bonus/corporate action: trading ideas paused" : "Corporate-action news: check before trading"; s.appendChild(b); }
      l.appendChild(s); l.appendChild(el("div", "sec", (r.sector || "").replace(/_/g, " ")));
      const rt = el("div"); rt.appendChild(el("div", "px", r.ltp == null ? "–" : inr(r.ltp)));
      rt.appendChild(el("div", "chg " + cls(r.chg_pct), r.chg_pct == null ? "" : sgn(r.chg_pct) + "%"));
      row.appendChild(l); row.appendChild(rt); box.appendChild(row);
    });
    if (!box.children.length) box.appendChild(el("div", "tm-none", "No symbols match."));
  }
  async function loadWl() {
    try { const j = await getJ("/api/watchlist"); S.wl = j.rows; $("tmWlFoot").textContent = (j.live ? "● LIVE Kotak feed" : "Last session " + (j.session || "?") + " (not live)") + " · " + j.rows.length + " symbols"; drawWl(); } catch (e) { $("tmWlFoot").textContent = "Watchlist unavailable: " + e.message; }
  }

  // ------------------------------------------------------------------ symbol / timeframe
  function select(sym) { S.sym = sym; store.set("sym", sym); S.quote = null; drawWl(); loadChart(true); loadQuote(); }
  function setTf(tf) { S.tf = tf; store.set("tf", tf); $("tmTf").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.tf === tf)); loadChart(true); startTimers(); }
  const intraday = () => ["5m", "15m", "30m", "1h"].includes(S.tf);

  async function loadChart(full) {
    $("tmSym").textContent = S.sym;
    try {
      const j = await getJ(`/api/chart/${S.sym}?tf=${S.tf}` + (full ? "" : "&tail=3"));
      if (full) { S.candles = j.candles; S.prevClose = j.prev_close; rebuildChart(); }
      else if (j.candles.length) mergeTail(j.candles);
      $("tmMeta").textContent = `${j.live ? "live" : j.source} · ${S.candles.length} bars`;
      $("tmEmpty").classList.toggle("hidden", S.candles.length > 0);
      if (!S.candles.length) $("tmEmpty").textContent = "No data for " + S.sym + " on this timeframe";
    } catch (e) { $("tmEmpty").classList.remove("hidden"); $("tmEmpty").textContent = e.message; if (full) { S.candles = []; rebuildChart(); } }
  }
  function mergeTail(tail) {
    const C = S.candles; let changed = false;
    tail.forEach((b) => { const last = C[C.length - 1]; if (last && b.time === last.time) { if (JSON.stringify(last) !== JSON.stringify(b)) { C[C.length - 1] = b; changed = true; } } else if (!last || b.time > last.time) { C.push(b); changed = true; } });
    if (changed) refreshSeries(true);
  }

  // ------------------------------------------------------------------ chart
  function opts(h) {
    return { autoSize: false, width: $("tmChart").clientWidth, height: h,
      layout: { background: { color: "#0e1016" }, textColor: "#8f98ad", fontFamily: "Inter, Segoe UI, sans-serif", fontSize: 11, panes: { separatorColor: "#262b3b", separatorHoverColor: "rgba(140,124,255,.3)", enableResize: true } },
      grid: { vertLines: { color: "rgba(255,255,255,.035)" }, horzLines: { color: "rgba(255,255,255,.035)" } },
      crosshair: { mode: 0, vertLine: { color: "#6b7390", labelBackgroundColor: "#262b3b" }, horzLine: { color: "#6b7390", labelBackgroundColor: "#262b3b" } },
      rightPriceScale: { borderColor: "#262b3b" }, timeScale: { borderColor: "#262b3b", timeVisible: true, secondsVisible: false, rightOffset: 6, barSpacing: 8 },
      localization: { priceFormatter: (p) => inr(p) } };
  }
  function resize() { if (S.chart) S.chart.applyOptions({ width: $("tmChart").clientWidth, height: $("tmChart").clientHeight }); }
  function paneList() { return PANES.filter((p) => S.on.has(p.id)); }

  function rebuildChart() {
    const host = $("tmChart");
    if (S.chart) { S.chart.remove(); S.chart = null; }
    S.series = {}; S.names = []; S.lines = [];
    if (!LW) { host.textContent = "Chart library failed to load"; return; }
    const h = host.clientHeight || 480;
    const ch = S.chart = LW.createChart(host, opts(h));
    const up = "#26c281", dn = "#ef5350";
    let main;
    if (S.type === "line") main = ch.addSeries(LW.LineSeries, { color: "#8c7cff", lineWidth: 2, priceLineVisible: true }, 0);
    else if (S.type === "area") main = ch.addSeries(LW.AreaSeries, { lineColor: "#8c7cff", topColor: "rgba(140,124,255,.35)", bottomColor: "rgba(140,124,255,.02)", lineWidth: 2 }, 0);
    else if (S.type === "bars") main = ch.addSeries(LW.BarSeries, { upColor: up, downColor: dn }, 0);
    else main = ch.addSeries(LW.CandlestickSeries, { upColor: S.type === "hollow" ? "rgba(0,0,0,0)" : up, downColor: dn, borderUpColor: up, borderDownColor: dn, wickUpColor: up, wickDownColor: dn, borderVisible: true }, 0);
    S.series.main = main;
    if (S.on.has("vol")) {
      const v = ch.addSeries(LW.HistogramSeries, { priceFormat: { type: "volume" }, priceScaleId: "vol", priceLineVisible: false, lastValueVisible: false }, 0);
      ch.priceScale("vol").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } }); S.series.vol = v;
    }
    OVERLAYS.forEach((o) => { if (S.on.has(o.id) && !(o.intraday && !intraday())) { S.series[o.id] = ch.addSeries(LW.LineSeries, { color: o.color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }, 0); S.names.push([o.id, o.name, o.color]); } });
    if (S.on.has("bb")) { ["bbu", "bbm", "bbl"].forEach((k, i) => { S.series[k] = ch.addSeries(LW.LineSeries, { color: i === 1 ? "rgba(140,124,255,.55)" : "rgba(140,124,255,.9)", lineWidth: 1, lineStyle: i === 1 ? 2 : 0, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }, 0); }); S.names.push(["bbm", "BB 20,2", "#8c7cff"]); }
    if (S.on.has("st")) { S.series.st = ch.addSeries(LW.LineSeries, { lineWidth: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }, 0); S.names.push(["st", "Supertrend 10,3", "#26c281"]); }
    let pi = 1;
    paneList().forEach((p) => {
      if (p.id === "rsi") { const r = ch.addSeries(LW.LineSeries, { color: "#b794f6", lineWidth: 1, priceLineVisible: false, lastValueVisible: true }, pi); r.createPriceLine({ price: 70, color: "rgba(239,83,80,.5)", lineStyle: 2, lineWidth: 1, axisLabelVisible: false, title: "" }); r.createPriceLine({ price: 30, color: "rgba(38,194,129,.5)", lineStyle: 2, lineWidth: 1, axisLabelVisible: false, title: "" }); S.series.rsi = r; S.names.push(["rsi", "RSI 14", "#b794f6"]); }
      if (p.id === "macd") { S.series.mh = ch.addSeries(LW.HistogramSeries, { priceLineVisible: false, lastValueVisible: false }, pi); S.series.mm = ch.addSeries(LW.LineSeries, { color: "#5aa9ff", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, pi); S.series.ms = ch.addSeries(LW.LineSeries, { color: "#f5b942", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, pi); S.names.push(["mm", "MACD", "#5aa9ff"], ["ms", "Signal", "#f5b942"]); }
      if (p.id === "stoch") { S.series.sk = ch.addSeries(LW.LineSeries, { color: "#5aa9ff", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, pi); S.series.sd = ch.addSeries(LW.LineSeries, { color: "#f5b942", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, pi); S.names.push(["sk", "%K", "#5aa9ff"], ["sd", "%D", "#f5b942"]); }
      if (p.id === "atr") { S.series.atr = ch.addSeries(LW.LineSeries, { color: "#fb923c", lineWidth: 1, priceLineVisible: false, lastValueVisible: true }, pi); S.names.push(["atr", "ATR 14", "#fb923c"]); }
      pi++;
    });
    try { const ps = ch.panes(); ps.forEach((p, i) => { if (i > 0) p.setHeight(Math.max(90, Math.round(h * 0.17))); }); } catch (_) {}
    ch.subscribeCrosshairMove(onCross);
    refreshSeries(false); ch.timeScale().fitContent(); if (S.candles.length > 120) ch.timeScale().setVisibleLogicalRange({ from: S.candles.length - 120, to: S.candles.length + 6 });
    drawLevels(); legendLast();
  }

  function dataFor(C) { return S.type === "ha" ? heikin(C) : C; }
  const pts = (C, arr) => { const o = []; for (let i = 0; i < C.length; i++) if (!Number.isNaN(arr[i])) o.push({ time: C[i].time, value: arr[i] }); return o; };
  function refreshSeries(live) {
    const C = S.candles, D = dataFor(C), s = S.series; if (!S.chart || !s.main) return;
    const isOHLC = !["line", "area"].includes(S.type);
    s.main.setData(isOHLC ? D.map((b) => ({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close })) : D.map((b) => ({ time: b.time, value: b.close })));
    if (s.vol) s.vol.setData(C.map((b) => ({ time: b.time, value: b.volume, color: b.close >= b.open ? "rgba(38,194,129,.45)" : "rgba(239,83,80,.45)" })));
    const close = C.map((b) => b.close);
    OVERLAYS.forEach((o) => { if (s[o.id]) s[o.id].setData(pts(C, o.fn(C, close))); });
    if (s.bbu) { const b = boll(close); s.bbu.setData(pts(C, b.up)); s.bbm.setData(pts(C, b.mid)); s.bbl.setData(pts(C, b.lo)); }
    if (s.st) { const t = supertrend(C); s.st.setData(C.map((b, i) => Number.isNaN(t.val[i]) ? null : { time: b.time, value: t.val[i], color: t.dir[i] === 1 ? "#26c281" : "#ef5350" }).filter(Boolean)); }
    if (s.rsi) s.rsi.setData(pts(C, rsi(close)));
    if (s.mm) { const m = macd(close); s.mm.setData(pts(C, m.m)); s.ms.setData(pts(C, m.sig)); s.mh.setData(C.map((b, i) => Number.isNaN(m.h[i]) ? null : { time: b.time, value: m.h[i], color: m.h[i] >= 0 ? "rgba(38,194,129,.6)" : "rgba(239,83,80,.6)" }).filter(Boolean)); }
    if (s.sk) { const k = stoch(C); s.sk.setData(pts(C, k.k)); s.sd.setData(pts(C, k.d)); }
    if (s.atr) s.atr.setData(pts(C, atr(C)));
    if (live) { legendLast(); updateHeader(); }
    else updateHeader();
    drawLevels();
  }

  // ------------------------------------------------------------------ legend / header
  function legendFor(i, t) {
    const lg = $("tmLegend"); lg.replaceChildren(); const C = S.candles; if (!C.length) return; const b = C[Math.max(0, Math.min(C.length - 1, i))];
    const chg = b.open ? (b.close - b.open) / b.open * 100 : 0, c = chg >= 0 ? "#26c281" : "#ef5350";
    const o = el("div", "ohlc");[["O", b.open], ["H", b.high], ["L", b.low], ["C", b.close]].forEach(([k, v]) => { const s = el("span"); s.style.color = c; s.textContent = `${k} ${inr(v)}`; o.appendChild(s); });
    const vs = el("span"); vs.style.color = "#8f98ad"; vs.textContent = "Vol " + Number(b.volume).toLocaleString("en-IN"); o.appendChild(vs);
    const cs = el("span"); cs.style.color = c; cs.textContent = sgn(chg) + "%"; o.appendChild(cs); lg.appendChild(o);
    const ind = el("div", "ind");
    S.names.forEach(([k, n, col]) => { const ser = S.series[k]; if (!ser) return; const d = t != null ? S.crossData && S.crossData.get(ser) : null; const v = d ? d.value : lastVal(ser); if (v == null || Number.isNaN(v)) return; const s = el("span"); s.style.color = col; s.textContent = `${n} ${inr(v)}`; ind.appendChild(s); });
    lg.appendChild(ind);
  }
  function lastVal(ser) { try { const d = ser.data(); return d.length ? d[d.length - 1].value : null; } catch (_) { return null; } }
  function legendLast() { S.crossData = null; legendFor(S.candles.length - 1, null); }
  function onCross(p) {
    if (!p || !p.time || !p.seriesData || !p.seriesData.size) { legendLast(); return; }
    S.crossData = p.seriesData; const i = S.candles.findIndex((b) => b.time === p.time); if (i >= 0) legendFor(i, p.time);
  }
  function updateHeader() {
    const C = S.candles; if (!C.length) return; const last = C[C.length - 1];
    const pc = S.quote && S.quote.prev_close || S.prevClose; $("tmLtp").textContent = inr(last.close);
    const chg = pc ? last.close - pc : null, pct = pc ? chg / pc * 100 : null;
    $("tmChg").textContent = chg == null ? "" : `${sgn(chg)} (${sgn(pct)}%)`; $("tmChg").className = "chg " + cls(chg);
    $("tmLtp").className = "ltp " + cls(chg);
  }

  // ------------------------------------------------------------------ trade levels on chart
  function drawLevels() {
    const m = S.series.main; if (!m) return;
    S.lines.forEach((l) => { try { m.removePriceLine(l); } catch (_) {} }); S.lines = [];
    const add = (price, color, title, style) => { if (price > 0) S.lines.push(m.createPriceLine({ price, color, lineWidth: 1, lineStyle: style ?? 2, axisLabelVisible: true, title })); };
    if (S.prevClose) add(S.prevClose, "#6b7390", "Prev close", 3);
    const C = S.candles;
    if (intraday() && C.length) {   // previous-day range + opening range of today's session
      const day = (t) => Math.floor(t / 86400), td = day(C[C.length - 1].time), prev = C.filter((b) => day(b.time) < td);
      if (prev.length) { const pd = day(prev[prev.length - 1].time), pr = prev.filter((b) => day(b.time) === pd); add(Math.max(...pr.map((b) => b.high)), "rgba(245,185,66,.7)", "PDH", 3); add(Math.min(...pr.map((b) => b.low)), "rgba(245,185,66,.7)", "PDL", 3); }
      if (["5m", "15m"].includes(S.tf)) { const orb = C.filter((b) => day(b.time) === td && (b.time % 86400) < 9.5 * 3600); if (orb.length) { add(Math.max(...orb.map((b) => b.high)), "rgba(34,211,238,.7)", "ORB high", 1); add(Math.min(...orb.map((b) => b.low)), "rgba(34,211,238,.7)", "ORB low", 1); } }
    }
    if (!S.levels || !S.quote) return;
    const c = S.quote.card, w = S.quote.swing && S.quote.swing.plan;
    if (c && c.entry_price) { add(c.entry_price, "#8c7cff", `Idea entry (${c.side})`, 0); add(c.sl_price, "#ef5350", "Idea SL", 0); add(c.target_price, "#26c281", "Idea target", 0); }
    if (w && w.entry_limit) { add(w.entry_limit, "#a78bfa", "Swing entry", 0); add(w.stop_loss, "#ef5350", "Swing SL", 0); add(w.target, "#26c281", "Swing target", 0); }
    const ap = S.cockpit && S.cockpit.active_position;
    if (ap && ap.symbol === S.sym) { add(ap.entry_price || ap.entry, "#f5b942", `Position ${ap.side}`, 0); add(ap.sl_price, "#ef5350", "SL", 0); }
  }

  // ------------------------------------------------------------------ indicator picker
  function openIndicators(anchor) {
    const old = $("tmPop"); if (old) { old.remove(); return; }
    const pop = el("div", "tm-pop"); pop.id = "tmPop"; const r = anchor.getBoundingClientRect(); pop.style.top = r.bottom + window.scrollY + 6 + "px"; pop.style.left = Math.min(r.left, window.innerWidth - 300) + "px";
    const row = (id, name, color) => { const l = el("label"); const cb = el("input"); cb.type = "checkbox"; cb.checked = S.on.has(id); cb.onchange = () => { cb.checked ? S.on.add(id) : S.on.delete(id); store.set("on", [...S.on]); rebuildChart(); }; l.appendChild(cb); if (color) { const sw = el("i", "sw"); sw.style.background = color; l.appendChild(sw); } l.appendChild(el("span", "", name)); pop.appendChild(l); };
    pop.appendChild(el("h4", "", "Overlays")); OVERLAYS.forEach((o) => row(o.id, o.name + (o.intraday ? " · intraday" : ""), o.color)); row("bb", "Bollinger Bands 20, 2", "#8c7cff"); row("st", "Supertrend 10, 3", "#26c281");
    pop.appendChild(el("h4", "", "Panels")); row("vol", "Volume", "#6b7390"); PANES.forEach((p) => row(p.id, p.name));
    pop.appendChild(el("h4", "", "Always shown")); pop.appendChild(el("div", "muted", "Previous close, previous-day high/low and the opening range (09:15–09:30) on intraday charts."));
    const rb = el("button", "btn sm", "Reset to default"); rb.style.marginTop = "10px"; rb.onclick = () => { S.on = new Set(DEFAULT_ON); store.set("on", [...S.on]); pop.remove(); rebuildChart(); }; pop.appendChild(rb);
    document.body.appendChild(pop);
  }

  // ------------------------------------------------------------------ quote + ticket
  async function loadQuote() {
    const sym = S.sym;
    try { const q = await getJ("/api/quote/" + sym); if (sym !== S.sym) return; S.quote = q; if (q.card && !S.sideTouched) S.side = q.card.side; drawRight(); drawLevels(); updateHeader(); } catch (e) { $("tmRight").textContent = e.message; }
  }
  function kv(pairs) { const d = el("div", "tm-kv"); pairs.forEach(([k, v, c]) => { d.appendChild(el("span", "", k)); d.appendChild(el("span", c || "", v)); }); return d; }
  function drawRight() {
    const q = S.quote, root = $("tmRight"); root.replaceChildren(); if (!q) return;
    const mock = S.cockpit && S.cockpit.feed_mode !== "KOTAK";
    // ---- corporate actions + news
    const cp = q.corp;
    if (cp && (cp.block || cp.caution || (cp.events || []).length || (cp.news || []).length)) {
      const cc = el("div", "tm-card" + (cp.block ? " tm-ca-block" : "")); cc.appendChild(el("h3", "", "News & corporate actions"));
      (cp.events || []).forEach((e) => cc.appendChild(el("span", "tm-chip ev", `${(e.kind || "").replace(/_/g, " ")} ${e.ratio ? e.ratio + ":1 " : ""}ex ${e.ex_date}`)));
      (cp.flags || []).forEach((f) => cc.appendChild(el("span", "tm-chip", f.replace(/_/g, " "))));
      (cp.reasons || []).concat(cp.notes || []).forEach((r) => cc.appendChild(el("div", "tm-hint neg", "⚠ " + r)));
      if (cp.block) cc.appendChild(el("div", "tm-hint", "The system skips this stock for new intraday and swing ideas around the event; charts are split-adjusted."));
      const ul = el("div", "tm-news");
      (cp.news || []).slice(0, 6).forEach((n) => { const a = el("a", "", n.title); a.href = n.url; a.target = "_blank"; a.rel = "noopener noreferrer"; const d = el("div", "tm-newsrow"); d.appendChild(a); d.appendChild(el("span", "muted", `${n.src || ""} · ${n.age_days === 0 ? "today" : n.age_days + "d ago"}`)); ul.appendChild(d); });
      cc.appendChild(ul); root.appendChild(cc);
    }
    // ---- ticket
    const t = el("div", "tm-card"); t.appendChild(el("h3", "", "Order ticket · " + q.symbol + " · MIS"));
    const side = el("div", "tm-side"); ["BUY", "SELL"].forEach((s) => { const b = el("button", s.toLowerCase() + (S.side === s ? " on" : ""), s); b.onclick = () => { S.side = s; S.sideTouched = true; drawRight(); }; side.appendChild(b); }); t.appendChild(side);
    const c = q.card && q.card.side === S.side ? q.card : null;
    const f = el("div", "tm-fields");
    const mk = (label, id, val, ro, ph) => { const l = el("label", "", label); const i = el("input"); i.id = id; i.type = "number"; i.step = "0.05"; if (val != null) i.value = val; if (ro) i.readOnly = true; if (ph) i.placeholder = ph; l.appendChild(i); f.appendChild(l); return i; };
    mk("Price (market, paper fill + slippage)", "tmPx", q.ltp != null ? Number(q.ltp).toFixed(2) : "", true);
    mk("Quantity (by risk engine)", "tmQty", c && c.qty ? c.qty : "", true, "auto");
    mk("Stop-loss", "tmSl", c ? c.sl_price : "", false, "auto (ATR)"); mk("Target", "tmTp", c ? c.target_price : "", false, "auto (ATR)");
    t.appendChild(f);
    const act = el("div", "tm-actions");
    const pb = el("button", "btn " + (S.side === "BUY" ? "buy" : "sell"), "Paper " + S.side); pb.onclick = () => placeOrder(false); act.appendChild(pb);
    const lb = el("button", "btn warn", "LIVE " + S.side); lb.disabled = !S.armed; lb.title = S.armed ? "Real order through the safety gates" : "Live orders are disarmed (Kotak Login → arm)"; lb.onclick = () => placeOrder(true); act.appendChild(lb);
    t.appendChild(act);
    t.appendChild(el("div", "tm-hint", mock ? "⚠ MOCK feed: prices are simulated. Connect Kotak for real prices." : S.armed ? "LIVE is armed: the model gate still has to approve the entry." : "Live orders are disarmed. Paper trades use simulated fills."));
    if (c) t.appendChild(el("div", "tm-hint", `Idea: ${c.setup || ""} · model ${c.tb_confidence || "–"}${c.tb_er != null ? ` · expected ${sgn(c.tb_er)}R` : ""}`));
    else if (q.card) t.appendChild(el("div", "tm-hint", `The current idea for ${q.symbol} is a ${q.card.side}; pick ${q.card.side} to use its levels.`));
    root.appendChild(t);
    // ---- swing plan
    if (q.swing) {
      const w = q.swing, p = w.plan || {}, sc = el("div", "tm-card"); sc.appendChild(el("h3", "", "Swing idea · CNC"));
      const box = el("div", "tm-plan"); box.appendChild(el("div", "", `${w.decision} · ${(w.state || "").replace(/_/g, " ")} · score ${w.score ?? "–"}`));
      if (p.entry_limit) box.appendChild(kv([["Entry limit", inr(p.entry_limit)], ["Stop", inr(p.stop_loss)], ["Target", inr(p.target)], ["Net R:R", p.net_rr_after_cost ?? "–"], ["Qty / risk", `${p.qty} · ₹${p.risk_inr}`]]));
      if (p.type) box.appendChild(el("div", "tm-hint", p.type)); (w.avoid || []).forEach((a) => box.appendChild(el("div", "tm-hint neg", "✕ " + a)));
      sc.appendChild(box);
      const sa = el("div", "tm-actions"); const sp = el("button", "btn", "Paper swing"); sp.onclick = () => swingEnter("PAPER"); const sl = el("button", "btn warn", "LIVE swing"); sl.onclick = () => swingEnter("LIVE"); sa.appendChild(sp); sa.appendChild(sl); sc.appendChild(sa);
      sc.appendChild(el("div", "tm-hint", "No swing strategy has passed validation, so live swing orders stay locked. Paper trading builds the evidence.")); root.appendChild(sc);
    }
    // ---- stats
    const st = el("div", "tm-card"); st.appendChild(el("h3", "", "Market stats"));
    st.appendChild(kv([["Open", inr(q.open)], ["High", inr(q.high)], ["Low", inr(q.low)], ["Prev close", inr(q.prev_close)], ["Volume", q.volume != null ? Number(q.volume).toLocaleString("en-IN") : "–"],
      ["VWAP", inr(q.vwap)], ["Avg vol (20d)", q.avg_vol20 ? Math.round(q.avg_vol20).toLocaleString("en-IN") : "–"], ["Sector", (q.sector || "").replace(/_/g, " ")]]));
    if (q.hi52 && q.lo52 && q.ltp) { const pos = Math.max(0, Math.min(100, (q.ltp - q.lo52) / (q.hi52 - q.lo52) * 100)); const rg = el("div", "tm-range"); const mk2 = el("i"); mk2.style.left = pos + "%"; rg.appendChild(mk2); st.appendChild(el("div", "muted", "52-week range")); st.appendChild(rg); const lab = el("div", "tm-rl"); lab.appendChild(el("span", "", inr(q.lo52))); lab.appendChild(el("span", "", inr(q.hi52))); st.appendChild(lab); }
    root.appendChild(st);
  }
  async function placeOrder(live) {
    const sl = parseFloat($("tmSl").value) || 0, tp = parseFloat($("tmTp").value) || 0, sym = S.sym, side = S.side;
    if (live && !confirm(`LIVE ${side} ${sym} with real money?\nSL ${sl || "auto"}  Target ${tp || "auto"}\nThe model gate may still refuse the entry.`)) return;
    try { const r = await post(live ? "/api/order/live_enter" : "/api/paper/enter", { symbol: sym, side, sl_price: sl, target_price: tp }); toast(r.message || "Order placed", "ok"); loadCockpit(); }
    catch (e) { toast(e.message, "err"); }
  }
  async function swingEnter(mode) {
    if (mode === "LIVE" && !confirm(`LIVE swing entry in ${S.sym} (CNC, real money)?`)) return;
    try { const r = await post("/api/swing/enter", { symbol: S.sym, mode }); toast(r.message || "Swing entry recorded", "ok"); loadSwingPos(); } catch (e) { toast(e.message, "err"); }
  }

  // ------------------------------------------------------------------ dock
  async function loadCockpit() { try { S.cockpit = await getJ("/api/cockpit"); S.armed = !!S.cockpit.live_orders_armed; drawDock(); if (S.quote) { const lb = document.querySelector(".tm-actions .btn.warn"); } } catch (_) {} }
  async function loadSwingPos() { try { S.swPos = await getJ("/api/swing/positions"); drawDock(); } catch (_) {} }
  function tbl(head, rows, onclick) {
    const t = el("table", "tm-table"), th = el("thead"), tr = el("tr"); head.forEach((h) => tr.appendChild(el("th", "", h))); th.appendChild(tr); t.appendChild(th);
    const tb = el("tbody"); rows.forEach((r) => { const x = el("tr", onclick ? "clk" : ""); if (onclick) x.onclick = () => onclick(r); r.cells.forEach((c) => { const td = el("td"); if (c instanceof Node) td.appendChild(c); else td.textContent = c == null ? "–" : c; x.appendChild(td); }); tb.appendChild(x); }); t.appendChild(tb); return t;
  }
  function drawDock() {
    const box = $("tmDock"); if (!box) return; box.replaceChildren(); const c = S.cockpit || {}, ap = c.active_position, sw = S.swPos;
    const ideas = c.trade_cards || [], ev = c.events || [], swOpen = (sw && sw.open) || [];
    $("tmN_pos").textContent = (ap ? 1 : 0) + swOpen.length; $("tmN_ideas").textContent = ideas.length; $("tmN_act").textContent = ev.length;
    if (S.dock === "pos") {
      const rows = [];
      if (ap) { const xb = el("button", "btn sm", "Exit"); xb.onclick = async (e) => { e.stopPropagation(); try { const r = await post(ap.mode === "LIVE" ? "/api/position/live_exit" : "/api/position/exit", { reason: "MANUAL_EXIT" }); toast(r.message || "Exit sent", "ok"); loadCockpit(); } catch (er) { toast(er.message, "err"); } };
        const pn = el("span", cls(ap.net_pre_tax_pnl), (ap.net_pre_tax_pnl >= 0 ? "+" : "") + inr(ap.net_pre_tax_pnl)); rows.push({ symbol: ap.symbol, cells: [ap.symbol + " · intraday", ap.side, ap.qty, inr(ap.entry_price || ap.entry), inr(ap.ltp), pn, ap.mode, xb] }); }
      swOpen.forEach((p) => { const xb = el("button", "btn sm", "Exit"); xb.onclick = async (e) => { e.stopPropagation(); try { const r = await post("/api/swing/exit", { id: p.id }); toast(r.message || "Exit sent", "ok"); loadSwingPos(); } catch (er) { toast(er.message, "err"); } };
        const u = p.unrealized, pn = el("span", cls(u), u == null ? "–" : (u >= 0 ? "+" : "") + inr(u)); rows.push({ symbol: p.symbol, cells: [p.symbol + " · swing", "BUY", p.qty, inr(p.entry_px || p.entry_limit), inr(p.mark), pn, p.mode, xb] }); });
      box.appendChild(rows.length ? tbl(["Symbol", "Side", "Qty", "Entry", "LTP", "P&L ₹", "Mode", ""], rows, (r) => select(r.symbol.split(" ")[0])) : el("div", "tm-none", "No open positions."));
    } else if (S.dock === "ideas") {
      box.appendChild(ideas.length ? tbl(["Symbol", "Side", "Setup", "Score", "Entry", "Stop", "Target", "Model"], ideas.map((i) => ({ symbol: i.symbol, cells: [i.symbol, i.side, (i.setup || "").replace(/_/g, " "), i.score != null ? Number(i.score).toFixed(1) : "–", inr(i.entry_price), inr(i.sl_price), inr(i.target_price), (i.tb_confidence || "–") + (i.tb_er != null ? " " + sgn(i.tb_er) + "R" : "")] })), (r) => select(r.symbol))
        : el("div", "tm-none", "No intraday setups pass the cost gate right now. Doing nothing is a valid trade."));
    } else {
      box.appendChild(ev.length ? tbl(["Time", "Level", "Category", "Message"], ev.slice(0, 60).map((e) => ({ cells: [e.ts, e.level, e.cat, e.msg] }))) : el("div", "tm-none", "No activity yet."));
    }
  }

  // ------------------------------------------------------------------ lifecycle
  function startTimers() {
    stopTimers();
    S.wlTimer = setInterval(() => { if (visible() && !document.hidden) { loadWl(); loadCockpit(); } }, 5000);
    S.chTimer = setInterval(() => { if (visible() && !document.hidden) { loadChart(false); if (S.tick = (S.tick || 0) + 1, S.tick % 5 === 0) loadQuote(); if (S.tick % 12 === 0) loadSwingPos(); } }, intraday() ? 3000 : 30000);
  }
  function stopTimers() { clearInterval(S.wlTimer); clearInterval(S.chTimer); }
  let lastTf = null;
  window.Terminal = {
    show() {
      build(); if (!S.chart) { loadWl().then(() => { if (!S.wl.some((r) => r.symbol === S.sym) && S.wl.length) S.sym = S.wl[0].symbol; loadChart(true); loadQuote(); }); loadCockpit(); loadSwingPos(); }
      else { resize(); loadWl(); loadCockpit(); }
      if (lastTf !== intraday()) { lastTf = intraday(); }
      startTimers();
    },
    hide() { stopTimers(); },
    select,
  };
})();
