/* Cross-page usability layer (no business logic): page intros, click-any-symbol-to-chart, plain-language tooltips,
   glossary, header tooltips and an Overview "movers" panel. Pure DOM; safe to remove. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x !== undefined) e.textContent = x; return e; };
  const ls = { get: (k, d) => { try { return JSON.parse(localStorage.getItem("ux." + k)) ?? d; } catch (_) { return d; } }, set: (k, v) => localStorage.setItem("ux." + k, JSON.stringify(v)) };

  // ------------------------------------------------------------ page intros
  const INTRO = {
    pgOverview: ["Overview", "Your day at a glance: market direction, today's ideas, and what (if anything) is stopping real-money trading. Start here, press Sync, then follow “What to do next”."],
    intradayTab: ["Intraday", "Same-day trades, closed by 15:00. The screener re-ranks every 5-minute bar and shows only ideas that still pay after costs. These ideas are unvalidated, so practise with paper trades."],
    swingTab: ["Swing", "Multi-day ideas from daily charts. Cards are research only until a strategy passes validation: paper-trade them to build evidence. Click a stock name to open its chart."],
    pgPortfolio: ["Portfolio", "What you hold and how it is doing: risk limits, equity curve, open positions, history and an audit trail of every action that moves money or modes."],
    pgResearch: ["Research", "The evidence behind the system: which strategies were tested, which failed, and how good the models really are. Hover dotted terms for plain-language meanings."],
    pgOps: ["Operations", "Health of the machinery: data feed, live-order safety, alerts, backups, data quality and the log of every Sync."],
  };
  function intros() {
    Object.entries(INTRO).forEach(([id, [t, d]]) => {
      const m = $(id); if (!m || m.querySelector(":scope > .pg-head")) return;
      const h = el("div", "pg-head" + (ls.get("hide." + id, false) ? " compact" : "")); const l = el("div"); l.appendChild(el("h1", "", t)); l.appendChild(el("p", "", d)); h.appendChild(l);
      const x = el("button", "x", "▴"); x.title = "Hide / show the description"; x.onclick = () => { const c = h.classList.toggle("compact"); ls.set("hide." + id, c); x.textContent = c ? "▾" : "▴"; }; if (ls.get("hide." + id, false)) x.textContent = "▾"; h.appendChild(x);
      m.insertBefore(h, m.firstChild);
    });
  }

  // ------------------------------------------------------------ glossary / tooltips
  const GL = {
    "AUC": "How well a model ranks winners above losers. 0.50 is a coin flip, 1.00 is perfect. Real trading models land around 0.55–0.65.",
    "OOS": "Out-of-sample: tested on data the model never saw while learning. The only number that counts.",
    "Win rate": "Share of closed trades that made money. Meaningless without the average win and loss.",
    "Expectancy": "Average profit per trade measured in R (units of risk). Positive means the approach makes money over many trades.",
    "Exp (R)": "Average profit per trade in R (units of risk). Needs to be above 0.1R after costs to pass the gate.",
    "PF": "Profit factor: total profit divided by total loss. Above 1 makes money; the gate asks for 1.2 or more.",
    "Profit factor": "Total profit divided by total loss. Above 1 makes money.",
    "DSR": "Deflated Sharpe ratio: how likely the result is real after allowing for trying many variations. Gate: 0.9 or more.",
    "PBO": "Probability of backtest overfitting: the chance the best-looking setting is just luck. Gate: 0.5 or less.",
    "Max drawdown": "The biggest peak-to-valley fall in account value. It shows how bad the worst stretch felt.",
    "Max DD": "The biggest peak-to-valley fall.", "Sharpe": "Return per unit of risk. Above 1 is good, above 2 is excellent.",
    "CAGR": "Compound annual growth rate: the steady yearly return that would give the same result.",
    "R:R": "Reward to risk: how much you stand to gain for each rupee you risk.", "Net R:R": "Reward-to-risk after brokerage, taxes and slippage.",
    "Net R:R after cost": "Reward-to-risk after brokerage, taxes and slippage.",
    "MIS": "Intraday product: must be closed the same day (Kotak squares off at 15:05).", "CNC": "Delivery product: shares are held in your demat account for days or weeks.",
    "VWAP": "Volume-weighted average price for the day: the average price paid by everyone so far. Price above it is strength, below it is weakness.",
    "ATR": "Average true range: how far a stock normally moves in one bar. Used to size stops.", "RSI": "Momentum gauge from 0 to 100. Above 70 is stretched, below 30 is oversold.",
    "RVOL": "Relative volume: today's volume versus normal. Above 1.5 means unusual interest.", "ORB": "Opening range breakout: a trade taken when price breaks the first 15 minutes' high or low.",
    "Cooldown": "A short pause after a trade so you don't revenge-trade.", "COOLDOWN": "A short pause after a trade so you don't revenge-trade. Ideas return when it ends.",
    "SCREENER": "The engine is scanning for ideas.", "IN_TRADE": "A position is open.", "LOCKED_FOR_DAY": "The daily loss limit was hit: no more trades today.",
    "VETO": "The model rejects this idea.", "TAKE_AT_OPEN": "The setup is confirmed: place the entry at the next open.", "WATCH_TRIGGER": "Not a buy yet: wait for the trigger condition on the card.",
    "AVOID": "The system advises against this idea; the reason is on the card.", "Half size": "Market conditions are only partly supportive, so trade at half your normal size.",
    "Stand aside": "The market is not in an uptrend: no new long ideas.", "Paper": "A simulated trade with no real money. Use it to build evidence.",
    "Paper trade": "A simulated trade with no real money.", "Drift": "The data the model sees now has moved away from what it learned on. Retrain when this flags.",
    "Slippage": "The gap between the price you expected and the price you actually got.", "Spread": "The gap between the best buy and sell price.",
    "STCG": "Short-term capital gains tax on delivery shares held under 12 months.", "Heat": "Total money at risk if every open stop-loss is hit.",
    "Strategy validation": "Whether any strategy has proven itself on unseen data after costs. Required before live or Auto trading.",
    "Model health": "Live check of the model's recent calls. It needs 30 resolved ideas before it can judge.",
    "Reconciliation": "Comparing the app's records with the broker's. A mismatch freezes live orders.",
  };
  const TIP_SEL = ".lbl, .k, th, .chip, .stat span, .kpi .k, .seg button, .vpill, .tm-pill, label, b, .pill, .panel-head span, .count";
  function tips(root) {
    (root || document).querySelectorAll(TIP_SEL).forEach((n) => {
      if (n.children.length || n.classList.contains("has-tip") || n.closest("#pgTerminal")) return;
      const raw = n.textContent.trim(); const k = raw.replace(/[:：]\s*$/, ""); const hit = GL[k] || GL[Object.keys(GL).find((g) => g.toLowerCase() === k.toLowerCase())];
      if (hit && !n.title) { n.title = hit; n.classList.add("has-tip"); }
    });
  }
  function glossary() {
    if ($("glBack")) return; const back = el("div", "gl-back"); back.id = "glBack"; const card = el("div", "gl-card"); const h = el("header", "", "Glossary & help"); const x = el("button", "btn sm", "×"); x.onclick = () => back.remove(); h.appendChild(x); card.appendChild(h);
    const body = el("div", "gl-body"); const q = el("input"); q.placeholder = "Search terms…"; body.appendChild(q); const list = el("div");
    const draw = () => { list.replaceChildren(); Object.entries(GL).filter(([k, v]) => !q.value || (k + v).toLowerCase().includes(q.value.toLowerCase())).sort().forEach(([k, v]) => { const i = el("div", "gl-item"); i.appendChild(el("b", "", k)); i.appendChild(el("span", "", v)); list.appendChild(i); }); };
    q.oninput = draw; draw(); body.appendChild(list); card.appendChild(body); back.appendChild(card); back.onclick = (e) => { if (e.target === back) back.remove(); }; document.body.appendChild(back); q.focus();
    document.addEventListener("keydown", function esc(e) { if (e.key === "Escape") { back.remove(); document.removeEventListener("keydown", esc); } });
  }

  // ------------------------------------------------------------ click any symbol -> chart
  let SYMS = new Set();
  fetch("/api/watchlist").then((r) => r.json()).then((j) => { SYMS = new Set(j.rows.map((r) => r.symbol)); link(document.body); }).catch(() => {});
  const SKIP = "INPUT,TEXTAREA,SELECT,OPTION,BUTTON,A,SCRIPT,STYLE,CANVAS,TITLE";
  function eligible(n) { const p = n.parentElement; return p && !p.closest(SKIP.split(",").join(",")) && !p.closest("#pgTerminal, .gl-back, .modal, #kotakModal, .tm-pop") && !p.classList.contains("sym-link"); }
  function link(root) {
    if (!SYMS.size || !root) return;
    const w = document.createTreeWalker(root.nodeType === 3 ? root.parentNode : root, NodeFilter.SHOW_TEXT, null); const hits = []; let n;
    if (root.nodeType === 3) { if (SYMS.has(root.nodeValue.trim()) && eligible(root)) hits.push(root); }
    else while ((n = w.nextNode())) { if (n.nodeValue.length < 14 && SYMS.has(n.nodeValue.trim()) && eligible(n)) hits.push(n); }
    hits.forEach((t) => { const s = el("span", "sym-link", t.nodeValue); s.dataset.sym = t.nodeValue.trim(); s.title = "Open " + s.dataset.sym + " chart"; t.parentNode.replaceChild(s, t); });
  }
  document.addEventListener("click", (e) => { const s = e.target.closest && e.target.closest(".sym-link"); if (!s) return; e.stopPropagation(); openChart(s.dataset.sym); }, true);
  function openChart(sym) {
    document.querySelector('.tab[data-tab="terminal"]').click();
    if (window.Terminal) setTimeout(() => window.Terminal.select(sym), 0);
  }
  window.openChart = openChart;

  // ------------------------------------------------------------ header chips
  function header() {
    const T = { roChip: "Live-order safety switch. DISARMED = no real order can be sent. Arm it from Kotak Login only when you mean to trade real money.",
      clockChip: "Verified Indian market time, read from online servers (never from this PC's clock).", niftyChip: "NIFTY 50 level and trend regime. When the index price is unavailable it shows breadth: the share of stocks above VWAP.",
      feedChip: "Price feed. MOCK = simulated prices (for practice only). KOTAK = real broker prices. Click to log in.",
      phaseChip: "What the intraday engine is doing: SCREENER = looking for ideas · IN_TRADE = a position is open · COOLDOWN = paused after a trade · LOCKED_FOR_DAY = daily loss limit reached." };
    Object.entries(T).forEach(([id, t]) => { const n = $(id); if (n) n.title = t; });
    const f = $("feedChip"); if (f && !f.dataset.ux) { f.dataset.ux = 1; f.onclick = () => $("btnKotak") && $("btnKotak").click(); }
    const r = $("roChip"); if (r && !r.dataset.ux) { r.dataset.ux = 1; r.onclick = () => $("btnKotak") && $("btnKotak").click(); }
    const more = $("morePop"); if (more && !$("btnGlossary")) { const b = el("button", "btn ghost", "Glossary & help"); b.id = "btnGlossary"; b.onclick = () => { more.classList.add("hidden"); glossary(); }; more.insertBefore(b, more.firstChild); }
  }

  // ------------------------------------------------------------ overview: top movers
  async function movers() {
    const pg = $("pgOverview"); if (!pg || pg.classList.contains("hidden")) return;
    try {
      const j = await (await fetch("/api/watchlist")).json(); const rows = j.rows.filter((r) => r.chg_pct != null);
      let box = $("ovMovers"); if (!box) { box = el("section", "panel"); box.id = "ovMovers"; pg.appendChild(box); }
      box.replaceChildren(); const hd = el("div", "panel-head"); hd.appendChild(el("span", "", "Market movers · Nifty 100")); const up = rows.filter((r) => r.chg_pct > 0).length;
      hd.appendChild(el("span", "muted", `${up} up · ${rows.length - up} down · ${j.live ? "live" : "last session " + (j.session || "")}`)); box.appendChild(hd);
      const body = el("div", "pbody"), g = el("div", "ov-movers"); const col = (title, arr) => { const c = el("div"); c.appendChild(el("div", "muted", title)); arr.forEach((r) => { const m = el("div", "mv"); m.appendChild(el("b", "", r.symbol)); m.appendChild(el("span", "mono " + (r.chg_pct >= 0 ? "pos" : "neg"), (r.chg_pct >= 0 ? "+" : "") + r.chg_pct.toFixed(2) + "%  ·  ₹" + Number(r.ltp).toLocaleString("en-IN"))); c.appendChild(m); }); return c; };
      const s = rows.slice().sort((a, b) => b.chg_pct - a.chg_pct); g.appendChild(col("Top gainers", s.slice(0, 6))); g.appendChild(col("Top losers", s.slice(-6).reverse())); body.appendChild(g); box.appendChild(body);
    } catch (_) {}
  }

  // ------------------------------------------------------------ boot
  let t = null;
  const obs = new MutationObserver((muts) => {
    clearTimeout(t); const added = []; muts.forEach((m) => m.addedNodes.forEach((n) => { if (n.nodeType === 1 || n.nodeType === 3) added.push(n); }));
    t = setTimeout(() => { added.forEach((n) => { try { if (document.contains(n)) { link(n); if (n.nodeType === 1) tips(n); } } catch (_) {} }); header(); }, 200);
  });
  function boot() { intros(); header(); tips(); link(document.body); obs.observe(document.body, { childList: true, subtree: true }); movers(); setInterval(movers, 30000); document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => setTimeout(() => { movers(); tips(); link(document.body); }, 400))); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
})();
