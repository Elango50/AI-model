(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    selectedSym: "RELIANCE",
    tf: "1m",
    sortKey: "signal_score",
    sortDir: -1,
    snapshot: null,
    bars: [],
    activeTab: "positions",
    ws: null,
    sectorsLoaded: false,
    hoverIdx: -1,
  };

  const fmtINR = (v) => {
    const n = Number(v || 0);
    const sign = n < 0 ? "-" : "";
    return `${sign}₹${Math.abs(n).toLocaleString("en-IN", { maximumFractionDigits: 1, minimumFractionDigits: 0 })}`;
  };
  const fmtSigned = (v) => `${Number(v) >= 0 ? "+" : ""}${fmtINR(v)}`;
  const clsPnL = (v) => (Number(v) >= 0 ? "pos" : "neg");

  function setMsg(text, kind = "") {
    const el = $("ticketMsg");
    el.textContent = text;
    el.className = `ob-msg ${kind}`;
  }

  async function api(path, opts = {}) {
    const r = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    return data;
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    state.ws = ws;
    ws.onopen = () => $("connDot").classList.remove("off");
    ws.onmessage = (ev) => {
      try {
        renderState(JSON.parse(ev.data));
      } catch (_) {}
    };
    ws.onclose = () => {
      $("connDot").classList.add("off");
      setTimeout(connectWS, 2000);
    };
    ws.onerror = () => ws.close();
  }

  function renderState(s) {
    state.snapshot = s;
    const { clock, data, engine, kpis, breadth, db, kotak, regime } = s;

    const clkEl = $("sessionMeta");
    clkEl.textContent = `${clock.ist_time} IST · ${clock.phase}`;
    clkEl.className = `clock-inline ${clock.synced ? "" : "unverified"}`;
    clkEl.title = `Verified online clock: ${clock.source || "unknown"} (local PC clock never used)`;

    const feedEl = $("feedChip");
    feedEl.textContent = engine.feed_mode;
    feedEl.className = `chip ${
      engine.feed_mode === "KOTAK" ? "live"
      : engine.feed_mode === "YF_LIVE" ? "yf-live"
      : engine.feed_mode === "YF_HIST" ? "yf-hist"
      : "sim"
    }`;
    feedEl.title = data?.status || engine.feed_mode;

    $("sessDateChip").textContent = data?.session_date ? `${data.session_date} · ${data.interval}` : "----";
    const regEl = $("regimeChip");
    if (regime && regime.available) {
      const arrow = regime.nifty_trend === 1 ? "NIFTY ↑" : regime.nifty_trend === -1 ? "NIFTY ↓" : "NIFTY ·";
      const vixTxt = regime.vix_close !== null && regime.vix_close !== undefined ? ` VIX ${Number(regime.vix_close).toFixed(1)}` : "";
      regEl.textContent = `${arrow}${vixTxt}`;
      regEl.className = `chip ${regime.nifty_trend === 1 ? "paper" : regime.nifty_trend === -1 ? "live" : "subtle"}`;
      regEl.title = `Prior-session daily context (${regime.trade_date}): Nifty vs EMA20 & India VIX`;
    } else {
      regEl.textContent = "REGIME --";
    }
    $("btnToggleSim").textContent = engine.feed_mode === "SIM" ? "Real" : "SIM";
    $("btnToggleSim").classList.toggle("active", engine.feed_mode === "SIM");

    const execEl = $("execChip");
    execEl.textContent = engine.exec_mode;
    execEl.className = `chip ${engine.exec_mode === "LIVE" ? "live" : "paper"}`;

    $("tpsChip").textContent = `${engine.ticks_per_sec.toFixed(1)} t/s`;
    $("killBanner").classList.toggle("hidden", !engine.killed);
    $("btnKill").textContent = engine.killed ? "Reset" : "Kill";
    $("btnToggleRun").textContent = engine.running ? "Pause" : "Start";

    const autoBtn = $("btnAuto");
    autoBtn.textContent = `Auto: ${engine.auto_exec ? "ON" : "OFF"}`;
    autoBtn.classList.toggle("active", engine.auto_exec);

    // Compact KPI ribbon
    $("kEquity").textContent = fmtINR(kpis.equity);
    $("kCapital").textContent = `/ ${fmtINR(kpis.capital)}`;
    $("kRealized").textContent = fmtSigned(kpis.realized_pnl);
    $("kRealized").className = `k-val ${clsPnL(kpis.realized_pnl)}`;
    $("kWinRate").textContent = `${kpis.win_rate}% W`;

    $("kUnrealized").textContent = fmtSigned(kpis.unrealized_pnl);
    $("kUnrealized").className = `k-val ${clsPnL(kpis.unrealized_pnl)}`;
    $("kLev").textContent = `${kpis.leverage_used.toFixed(1)}x/${kpis.max_leverage}x`;

    $("kBuffer").textContent = fmtINR(kpis.daily_loss_buffer);
    $("kBuffer").className = `k-val ${kpis.daily_loss_buffer > kpis.daily_loss_limit * 0.25 ? "pos" : "neg"}`;
    $("kLimit").textContent = `-${fmtINR(kpis.daily_loss_limit)}`;

    $("kPos").textContent = `${kpis.open_positions}/${kpis.max_positions}`;
    $("kTrades").textContent = `${kpis.trades_today} trd`;
    $("kBreadth").textContent = `${breadth.adv}A/${breadth.dec}D`;
    const pct = breadth.total > 0 ? (breadth.adv / breadth.total) * 100 : 50;
    $("breadthFill").style.width = `${pct.toFixed(1)}%`;

    $("tabPosCount").textContent = `(${s.positions.length})`;
    $("tabSigCount").textContent = s.signals.length ? `(${s.signals.length})` : "";
    $("dbMeta").textContent = `${db.bars_1m} bars · ${db.trades} trd`;

    if (!state.sectorsLoaded && s.watchlist.length) {
      const sectors = [...new Set(s.watchlist.map((r) => r.sector))].sort();
      const sel = $("sectorFilter");
      sectors.forEach((sec) => {
        const o = document.createElement("option");
        o.value = sec;
        o.textContent = sec;
        sel.appendChild(o);
      });
      state.sectorsLoaded = true;
    }

    const cur = s.watchlist.find((r) => r.symbol === state.selectedSym);
    if (cur) {
      $("chartSym").textContent = cur.symbol;
      $("chartLtp").textContent = `₹${cur.ltp.toFixed(2)}`;
      $("chartChg").textContent = `${cur.chg_pct >= 0 ? "+" : ""}${cur.chg_pct.toFixed(2)}%`;
      $("chartChg").className = `sym-chg ${clsPnL(cur.chg_pct)}`;
      const orbTxt = cur.orb_state === "ABOVE_ORB" ? "HI+" : cur.orb_state === "BELOW_ORB" ? "LO-" : "IN";
      $("chartMeta").textContent = `VWAP ${cur.vwap.toFixed(1)} · RSI ${cur.rsi.toFixed(0)} · RV ${cur.rvol.toFixed(1)}x · ORB ${orbTxt}`;
    }

    const kc = kotak.creds;
    $("kotakCredInfo").textContent = kc.configured
      ? `Credentials found in .env (env=${kc.environment}, auto-TOTP=${kc.auto_totp_available ? "YES" : "manual"})`
      : `Missing in .env: ${kc.missing.join(", ")}`;

    renderWatchlist(s.watchlist);
    renderPositions(s.positions);
    if (state.activeTab === "signals") renderSignals(s.signals);
    if (state.activeTab === "events") renderEvents(s.events);
  }

  function renderWatchlist(rows) {
    const q = $("searchInput").value.trim().toUpperCase();
    const sec = $("sectorFilter").value;
    const filtered = rows
      .filter((r) => (!q || r.symbol.includes(q)) && (!sec || r.sector === sec))
      .sort((a, b) => {
        const av = a[state.sortKey];
        const bv = b[state.sortKey];
        if (typeof av === "string") return av.localeCompare(bv) * state.sortDir;
        return ((Number(av) || 0) - (Number(bv) || 0)) * state.sortDir;
      });

    const tb = $("watchlistBody");
    tb.innerHTML = filtered
      .map((r) => {
        const sig = r.signal
          ? `<span class="pill ${r.signal.startsWith("BUY") ? "buy" : "sell"}">${r.signal.startsWith("BUY") ? "B" : "S"} ${r.signal_score.toFixed(0)}</span>`
          : `<span class="muted">·</span>`;
        const tip = `${r.sector} | VWAP: ${r.vwap.toFixed(2)} (${r.vwap_dist_pct >= 0 ? "+" : ""}${r.vwap_dist_pct.toFixed(2)}%) | RSI: ${r.rsi.toFixed(1)} | ORB: ${r.orb_state}`;
        return `
          <tr class="${r.symbol === state.selectedSym ? "selected" : ""}" data-sym="${r.symbol}" title="${tip}">
            <td><div class="sym-cell"><strong>${r.symbol}</strong><span class="sec-tag">${r.sector.slice(0, 3)}</span></div></td>
            <td class="num">${r.ltp.toFixed(1)}</td>
            <td class="num ${clsPnL(r.chg_pct)}">${r.chg_pct >= 0 ? "+" : ""}${r.chg_pct.toFixed(2)}</td>
            <td class="num muted">${r.rvol.toFixed(1)}x</td>
            <td class="num">${sig}</td>
          </tr>`;
      })
      .join("");

    tb.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        state.selectedSym = tr.dataset.sym;
        $("ordSym").value = tr.dataset.sym;
        loadBars();
        if (state.snapshot) renderWatchlist(state.snapshot.watchlist);
      });
    });
  }

  function renderPositions(rows) {
    const tb = $("positionsBody");
    if (!rows.length) {
      tb.innerHTML = `<tr><td colspan="12" class="muted">No open positions</td></tr>`;
      return;
    }
    tb.innerHTML = rows
      .map(
        (p) => `
      <tr>
        <td><strong>${p.symbol}</strong></td>
        <td><span class="pill ${p.side === "BUY" ? "buy" : "sell"}">${p.side}</span></td>
        <td class="num">${p.qty}</td>
        <td class="num">${p.entry_price.toFixed(2)}</td>
        <td class="num">${p.ltp.toFixed(2)}</td>
        <td class="num">${p.sl.toFixed(2)}</td>
        <td class="num">${p.tp.toFixed(2)}</td>
        <td class="num ${clsPnL(p.unrealized_pnl)}">${fmtSigned(p.unrealized_pnl)}</td>
        <td class="num ${clsPnL(p.r_multiple)}">${p.r_multiple >= 0 ? "+" : ""}${p.r_multiple.toFixed(2)}R</td>
        <td>${p.setup}</td>
        <td><span class="pill ${p.mode === "LIVE" ? "sell" : "neutral"}">${p.mode}</span></td>
        <td><button class="btn xs sell" data-close="${p.symbol}">Exit</button></td>
      </tr>`
      )
      .join("");

    tb.querySelectorAll("button[data-close]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const r = await api(`/api/positions/${btn.dataset.close}/close`, { method: "POST" });
          setMsg(r.message, "ok");
        } catch (e) {
          setMsg(`Error: ${e.message}`, "err");
        }
      });
    });
  }

  function renderSignals(rows) {
    const tb = $("signalsBody");
    if (!rows.length) {
      tb.innerHTML = `<tr><td colspan="12" class="muted">No signals yet</td></tr>`;
      return;
    }
    tb.innerHTML = rows
      .map(
        (s) => {
          const mlTxt = s.ml_prob !== null && s.ml_prob !== undefined
            ? `${Math.round(Number(s.ml_prob) * 100)}%`
            : "·";
          const mlCls = s.ml_prob >= 0.55 ? "pos" : (s.ml_prob !== null && s.ml_prob < 0.45 ? "neg" : "muted");
          return `
      <tr>
        <td class="num">${String(s.ts).slice(-8)}</td>
        <td><strong>${s.symbol}</strong></td>
        <td><span class="pill ${s.side === "BUY" ? "buy" : "sell"}">${s.side}</span></td>
        <td>${s.setup}</td>
        <td class="num">${Number(s.score).toFixed(0)}</td>
        <td class="num ${mlCls}">${mlTxt}</td>
        <td class="num">${Number(s.price).toFixed(2)}</td>
        <td class="num">${Number(s.sl).toFixed(2)}</td>
        <td class="num">${Number(s.tp).toFixed(2)}</td>
        <td class="num">${Number(s.rvol).toFixed(2)}x</td>
        <td class="muted">${s.reason}</td>
        <td><span class="pill ${s.status === "EXECUTED" ? "buy" : s.status.startsWith("VETO") ? "warn" : "neutral"}">${s.status}</span></td>
      </tr>`;
        }
      )
      .join("");
  }

  async function loadTrades() {
    const r = await api("/api/trades?limit=80");
    const tb = $("tradesBody");
    if (!r.items.length) {
      tb.innerHTML = `<tr><td colspan="12" class="muted">No closed trades in DuckDB yet</td></tr>`;
      return;
    }
    tb.innerHTML = r.items
      .map(
        (t) => `
      <tr>
        <td class="num">${String(t.exit_ts).replace("T", " ").slice(5, 19)}</td>
        <td><strong>${t.symbol}</strong></td>
        <td><span class="pill ${t.side === "BUY" ? "buy" : "sell"}">${t.side}</span></td>
        <td class="num">${t.qty}</td>
        <td class="num">${Number(t.entry_price).toFixed(2)}</td>
        <td class="num">${Number(t.exit_price).toFixed(2)}</td>
        <td class="num ${clsPnL(t.gross_pnl)}">${fmtSigned(t.gross_pnl)}</td>
        <td class="num muted">${fmtINR(t.charges)}</td>
        <td class="num ${clsPnL(t.net_pnl)}">${fmtSigned(t.net_pnl)}</td>
        <td class="num ${clsPnL(t.r_multiple)}">${Number(t.r_multiple) >= 0 ? "+" : ""}${Number(t.r_multiple).toFixed(2)}R</td>
        <td>${t.setup}</td>
        <td>${t.exit_reason}</td>
      </tr>`
      )
      .join("");
  }

  function renderEvents(rows) {
    const tb = $("eventsBody");
    tb.innerHTML = rows
      .map((e) => {
        const p = e.level === "ERR" ? "sell" : e.level === "WARN" ? "warn" : e.level === "OK" || e.level === "TRADE" ? "buy" : "neutral";
        return `
        <tr>
          <td class="num">${String(e.ts).slice(-8)}</td>
          <td><span class="pill ${p}">${e.level}</span></td>
          <td>${e.category}</td>
          <td>${e.message}</td>
        </tr>`;
      })
      .join("");
  }

  // ---- Responsive Canvas Chart ----
  async function loadBars() {
    try {
      const r = await api(`/api/bars/${encodeURIComponent(state.selectedSym)}?timeframe=${state.tf}&limit=90`);
      state.bars = r.bars || [];
      drawChart(state.hoverIdx);
    } catch (_) {}
  }

  function drawChart(hoverIdx = -1) {
    const canvas = $("candleCanvas");
    const rect = canvas.parentElement.getBoundingClientRect();
    if (rect.width < 50 || rect.height < 50) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);
    const bars = state.bars;
    if (!bars.length) {
      ctx.fillStyle = "#64748b";
      ctx.font = "11px Consolas, monospace";
      ctx.fillText("Waiting for bars...", 14, 28);
      return;
    }

    const padL = 6, padR = 54, padT = 12, padB = 18;
    const chartH = (H - padT - padB) * 0.8;
    const volTop = padT + chartH + 6;
    const volH = H - padB - volTop;
    const chartW = W - padL - padR;

    let hi = -Infinity, lo = Infinity, maxV = 1;
    bars.forEach((b) => {
      hi = Math.max(hi, b.high, b.orb_high || b.high);
      lo = Math.min(lo, b.low, b.orb_low || b.low);
      maxV = Math.max(maxV, b.volume || 1);
    });
    const span = Math.max(hi - lo, hi * 0.002);
    hi += span * 0.05;
    lo -= span * 0.05;

    const y = (p) => padT + ((hi - p) / (hi - lo)) * chartH;
    const step = chartW / Math.max(bars.length, 1);
    const bodyW = Math.max(2, step * 0.62);

    ctx.strokeStyle = "rgba(148,163,184,0.1)";
    ctx.fillStyle = "#64748b";
    ctx.font = "10px Consolas, monospace";
    for (let i = 0; i <= 4; i++) {
      const val = lo + ((hi - lo) * i) / 4;
      const py = y(val);
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
      ctx.fillText(val.toFixed(1), W - padR + 5, py + 3);
    }

    const oh = bars[bars.length - 1].orb_high;
    const ol = bars[bars.length - 1].orb_low;
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(148,163,184,0.45)";
    ctx.beginPath(); ctx.moveTo(padL, y(oh)); ctx.lineTo(W - padR, y(oh)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(padL, y(ol)); ctx.lineTo(W - padR, y(ol)); ctx.stroke();
    ctx.restore();

    bars.forEach((b, i) => {
      const cx = padL + i * step + step * 0.5;
      const up = b.close >= b.open;
      const col = up ? "#10b981" : "#f43f5e";
      ctx.strokeStyle = col;
      ctx.beginPath(); ctx.moveTo(cx, y(b.high)); ctx.lineTo(cx, y(b.low)); ctx.stroke();
      const oy = y(b.open), cy = y(b.close);
      ctx.fillStyle = col;
      ctx.fillRect(cx - bodyW / 2, Math.min(oy, cy), bodyW, Math.max(1.5, Math.abs(cy - oy)));
      const vh = ((b.volume || 0) / maxV) * volH;
      ctx.fillStyle = up ? "rgba(16,185,129,0.28)" : "rgba(244,63,94,0.28)";
      ctx.fillRect(cx - bodyW / 2, volTop + volH - vh, bodyW, vh);
      const labelStep = Math.max(1, Math.floor(bars.length / 8));
      const nearEnd = i < bars.length - 1 && (bars.length - 1 - i) < Math.max(2, Math.ceil(labelStep * 0.6));
      if ((i % labelStep === 0 && !nearEnd) || i === bars.length - 1) {
        ctx.fillStyle = "#64748b";
        ctx.fillText(b.ts, cx - 14, H - 4);
      }
    });

    const line = (key, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      bars.forEach((b, i) => {
        const cx = padL + i * step + step * 0.5;
        const py = y(b[key]);
        if (i === 0) ctx.moveTo(cx, py);
        else ctx.lineTo(cx, py);
      });
      ctx.stroke();
    };
    line("vwap", "#f59e0b");
    line("ema9", "#22d3ee");
    line("ema21", "#a78bfa");

    const tip = $("chartTip");
    if (hoverIdx >= 0 && hoverIdx < bars.length) {
      const b = bars[hoverIdx];
      const cx = padL + hoverIdx * step + step * 0.5;
      ctx.strokeStyle = "rgba(226,232,240,0.28)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, H - padB); ctx.stroke();
      tip.textContent = `${b.ts} O:${b.open} H:${b.high} L:${b.low} C:${b.close} VWAP:${b.vwap} V:${b.volume}`;
      tip.classList.remove("hidden");
    } else {
      tip.classList.add("hidden");
    }
  }

  $("candleCanvas").addEventListener("mousemove", (ev) => {
    if (!state.bars.length) return;
    const rect = ev.target.getBoundingClientRect();
    const x = ev.clientX - rect.left - 6;
    const idx = Math.floor((x / (rect.width - 60)) * state.bars.length);
    state.hoverIdx = Math.max(0, Math.min(state.bars.length - 1, idx));
    drawChart(state.hoverIdx);
  });
  $("candleCanvas").addEventListener("mouseleave", () => {
    state.hoverIdx = -1;
    drawChart(-1);
  });

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => drawChart(state.hoverIdx)).observe($("candleCanvas").parentElement);
  } else {
    window.addEventListener("resize", () => drawChart(state.hoverIdx));
  }

  // ---- Keyboard shortcuts ----
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && document.activeElement.tagName !== "INPUT") {
      e.preventDefault();
      $("searchInput").focus();
    } else if (e.key === "Escape") {
      $("kotakModal").classList.add("hidden");
    }
  });

  // ---- Dock collapse ----
  $("btnDockToggle").addEventListener("click", () => {
    const dock = $("dockPanel");
    dock.classList.toggle("collapsed");
    $("btnDockToggle").textContent = dock.classList.contains("collapsed") ? "▴" : "▾";
  });

  // ---- Controls ----
  $("btnToggleRun").addEventListener("click", async () => {
    const running = state.snapshot?.engine?.running;
    await api(running ? "/api/engine/stop" : "/api/engine/start", { method: "POST" });
  });
  $("btnRefreshData").addEventListener("click", async () => {
    setMsg("Refreshing real NSE data via yfinance...", "");
    try {
      const r = await api("/api/data/refresh", { method: "POST" });
      setMsg(`Loaded ${r.session_date} (${r.interval}, ${r.loaded}/50 symbols)`, "ok");
      loadBars();
    } catch (e) {
      setMsg(`Data error: ${e.message}`, "err");
    }
  });
  $("btnToggleSim").addEventListener("click", async () => {
    const isSim = state.snapshot?.engine?.feed_mode === "SIM";
    setMsg(isSim ? "Switching to real yfinance data..." : "Switching to offline SIM...", "");
    try {
      const r = await api("/api/engine/mode", {
        method: "POST",
        body: JSON.stringify({ feed_mode: isSim ? "YF" : "SIM" }),
      });
      setMsg(r.message, isSim ? "ok" : "");
      loadBars();
    } catch (e) {
      setMsg(`Blocked: ${e.message}`, "err");
    }
  });
  $("btnAuto").addEventListener("click", async () => {
    const enabled = !state.snapshot?.engine?.auto_exec;
    try {
      await api("/api/engine/auto", { method: "POST", body: JSON.stringify({ enabled }) });
      setMsg(`Auto execution ${enabled ? "ON" : "OFF"}`, "ok");
    } catch (e) {
      setMsg(`Guardrail: ${e.message}`, "err");
    }
  });
  $("btnFlatten").addEventListener("click", async () => {
    const r = await api("/api/engine/flatten", { method: "POST" });
    setMsg(`Flattened ${r.closed.length} pos`, "ok");
  });
  $("btnKill").addEventListener("click", async () => {
    if (state.snapshot?.engine?.killed) {
      await api("/api/engine/reset_kill", { method: "POST" });
      setMsg("Kill switch reset", "ok");
    } else {
      await api("/api/engine/kill", { method: "POST" });
      setMsg("Kill switch active — flattened all", "err");
    }
  });

  async function submitOrder(side) {
    const symbol = $("ordSym").value.trim().toUpperCase();
    const qtyRaw = $("ordQty").value.trim();
    const sl = Number($("ordSl").value || 0);
    const tp = Number($("ordTp").value || 0);
    try {
      const r = await api("/api/orders/manual", {
        method: "POST",
        body: JSON.stringify({ symbol, side, qty: qtyRaw ? Number(qtyRaw) : null, sl, tp }),
      });
      setMsg(r.message, "ok");
    } catch (e) {
      setMsg(`Blocked: ${e.message}`, "err");
    }
  }
  $("btnBuy").addEventListener("click", () => submitOrder("BUY"));
  $("btnSell").addEventListener("click", () => submitOrder("SELL"));

  document.querySelectorAll(".tf-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".tf-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.tf = b.dataset.tf;
      loadBars();
    });
  });

  document.querySelectorAll(".watch-panel th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.sortKey === k) state.sortDir *= -1;
      else { state.sortKey = k; state.sortDir = k === "symbol" ? 1 : -1; }
      if (state.snapshot) renderWatchlist(state.snapshot.watchlist);
    });
  });

  $("searchInput").addEventListener("input", () => state.snapshot && renderWatchlist(state.snapshot.watchlist));
  $("sectorFilter").addEventListener("change", () => state.snapshot && renderWatchlist(state.snapshot.watchlist));

  document.querySelectorAll(".tab").forEach((t) => {
    t.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
      t.classList.add("active");
      state.activeTab = t.dataset.tab;
      // Auto-expand dock if collapsed when clicking a tab
      $("dockPanel").classList.remove("collapsed");
      $("btnDockToggle").textContent = "▾";
      document.querySelectorAll(".tab-body").forEach((b) => b.classList.add("hidden"));
      $(`tab-${state.activeTab}`).classList.remove("hidden");
      if (state.activeTab === "trades") loadTrades();
      if (state.activeTab === "signals" && state.snapshot) renderSignals(state.snapshot.signals);
      if (state.activeTab === "events" && state.snapshot) renderEvents(state.snapshot.events);
      if (state.activeTab === "ml") loadMlStatus();
      if (state.activeTab === "edge") loadEdgeStatus();
      if (state.activeTab === "ops") loadPreflight(false);
      if (state.activeTab === "ai") checkOllama();
    });
  });

  async function loadMlStatus() {
    try {
      const r = await api("/api/ml/status");
      const ds = r.dataset || {};
      $("mlDataset").textContent = ds.rows ? `${ds.sessions}d · ${ds.rows} bars` : "0 bars";
      $("mlDataset").title = ds.first_date ? `${ds.first_date} to ${ds.last_date} (${ds.symbols} syms)` : "";
      $("mlModeSel").value = r.mode || "shadow";
      $("mlProbInput").value = Number(r.min_prob || 0.5).toFixed(2);
      $("mlModeVal").textContent = `${String(r.mode || "shadow").toUpperCase()} (${Number(r.min_prob || 0.5).toFixed(2)})`;
      $("mlTaskMsg").textContent = r.task_msg || (r.busy ? "Running..." : "Ready");

      if (r.loaded && r.meta && r.meta.metrics) {
        const m = r.meta.metrics;
        $("mlModelName").textContent = `${m.model_name} (${r.meta.samples} trd)`;
        $("mlAuc").textContent = `${Number(m.oos_auc).toFixed(3)}`;
        $("mlAuc").className = `ml-val ${m.oos_auc >= 0.55 ? "pos" : ""}`;
        $("mlUnfilt").textContent = `${m.unfiltered.win_rate}% · PF ${m.unfiltered.pf}`;
        $("mlFilt").textContent = `${m.filtered.win_rate}% · PF ${m.filtered.pf} (${m.filtered.trades})`;
        $("mlFilt").title = `OOS filtered expectancy: ${m.filtered.exp_r}R | max DD: ${m.filtered.max_dd_r}R`;
      } else {
        $("mlModelName").textContent = "none";
        $("mlAuc").textContent = "--";
        $("mlUnfilt").textContent = "--";
        $("mlFilt").textContent = "--";
      }
    } catch (_) {}
  }

  $("btnMlBackfill").addEventListener("click", async () => {
    $("mlTaskMsg").textContent = "Backfilling 60d real 5m bars...";
    try {
      await api("/api/ml/backfill", { method: "POST", body: JSON.stringify({ source: "yf" }) });
      await loadMlStatus();
    } catch (e) {
      $("mlTaskMsg").textContent = `Error: ${e.message}`;
    }
  });
  $("btnMlBackfillKotak").addEventListener("click", async () => {
    $("mlTaskMsg").textContent = "Backfilling 180d via Kotak Neo...";
    try {
      await api("/api/ml/backfill", { method: "POST", body: JSON.stringify({ source: "kotak", days: 180 }) });
      await loadMlStatus();
    } catch (e) {
      $("mlTaskMsg").textContent = `Blocked: ${e.message}`;
    }
  });
  $("btnMlTrain").addEventListener("click", async () => {
    $("mlTaskMsg").textContent = "Training walk-forward model...";
    try {
      await api("/api/ml/train", { method: "POST" });
      await loadMlStatus();
    } catch (e) {
      $("mlTaskMsg").textContent = `Error: ${e.message}`;
    }
  });
  $("btnMlApply").addEventListener("click", async () => {
    try {
      const r = await api("/api/ml/mode", {
        method: "POST",
        body: JSON.stringify({ mode: $("mlModeSel").value, min_prob: Number($("mlProbInput").value) }),
      });
      $("mlTaskMsg").textContent = r.message;
      await loadMlStatus();
    } catch (e) {
      $("mlTaskMsg").textContent = `Blocked: ${e.message}`;
    }
  });

  async function loadEdgeStatus() {
    try {
      const r = await api("/api/edge/status");
      $("edgeTaskMsg").textContent = r.task_msg || "Idle";
      const rep = r.report;
      const tb = $("edgeBody");
      if (!rep || !rep.results || !rep.results.length) {
        tb.innerHTML = `<tr><td colspan="11" class="muted">No Edge Lab report yet. Click Run Edge Lab.</td></tr>`;
        return;
      }
      $("edgeMeta").textContent = `Train ${rep.train_dates} · OOS ${rep.oos_dates} · Active: ${r.active_preset}`;
      tb.innerHTML = rep.results
        .map((x) => {
          const isAct = x.preset_id === r.active_preset;
          const vCls = x.verdict === "PASS" ? "buy" : "sell";
          return `
            <tr class="${isAct ? "selected" : ""}">
              <td><strong>${x.label}</strong></td>
              <td class="muted">${x.setups.map((s) => s.split("_")[0]).join("+")}</td>
              <td class="num ${x.train.pf >= 1.05 ? "pos" : "neg"}">${Number(x.train.pf).toFixed(2)}</td>
              <td class="num ${clsPnL(x.train.exp_r)}">${x.train.exp_r >= 0 ? "+" : ""}${Number(x.train.exp_r).toFixed(3)}R</td>
              <td class="num">${x.oos.trades}</td>
              <td class="num">${Number(x.oos.win_rate).toFixed(1)}%</td>
              <td class="num ${x.oos.pf >= 1.05 ? "pos" : "neg"}">${Number(x.oos.pf).toFixed(2)}</td>
              <td class="num ${clsPnL(x.oos.exp_r)}">${x.oos.exp_r >= 0 ? "+" : ""}${Number(x.oos.exp_r).toFixed(3)}R</td>
              <td class="num muted">${Number(x.oos.max_dd_r).toFixed(1)}R</td>
              <td><span class="pill ${vCls}">${x.verdict}</span></td>
              <td><button class="btn xs ${isAct ? "active" : ""}" data-apply="${x.preset_id}">${isAct ? "Active" : "Apply"}</button></td>
            </tr>`;
        })
        .join("");

      tb.querySelectorAll("button[data-apply]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            const res = await api("/api/edge/apply", {
              method: "POST",
              body: JSON.stringify({ preset_id: btn.dataset.apply }),
            });
            $("edgeTaskMsg").textContent = res.message;
            setMsg(res.message, "ok");
            await loadEdgeStatus();
          } catch (e) {
            $("edgeTaskMsg").textContent = `Error: ${e.message}`;
          }
        });
      });
    } catch (_) {}
  }

  $("btnEdgeRun").addEventListener("click", async () => {
    $("edgeTaskMsg").textContent = "Running Train/OOS sweep...";
    try {
      await api("/api/edge/run", { method: "POST" });
      await loadEdgeStatus();
    } catch (e) {
      $("edgeTaskMsg").textContent = `Error: ${e.message}`;
    }
  });

  async function loadPreflight(checkIp = false) {
    try {
      const r = await api(`/api/preflight?check_ip=${checkIp ? "true" : "false"}`);
      const ov = $("opsOverall");
      ov.textContent = r.overall;
      ov.className = `chip ${r.overall === "GO" ? "paper" : r.overall === "NO-GO" ? "live" : "sim"}`;
      $("opsMsg").textContent = `${r.checks.length - r.fails - r.warns} OK · ${r.warns} WARN · ${r.fails} FAIL`;
      $("opsBody").innerHTML = r.checks
        .map((c) => {
          const cls = c.status === "OK" ? "buy" : c.status === "FAIL" ? "sell" : "warn";
          return `<tr><td><strong>${c.name}</strong></td><td><span class="pill ${cls}">${c.status}</span></td><td class="muted">${c.detail}</td></tr>`;
        })
        .join("");
    } catch (e) {
      $("opsMsg").textContent = `Error: ${e.message}`;
    }
  }
  $("btnRunPreflight").addEventListener("click", () => {
    $("opsMsg").textContent = "Running preflight + IP check...";
    loadPreflight(true);
  });
  $("btnReconcile").addEventListener("click", async () => {
    $("opsMsg").textContent = "Reconciling with Kotak Neo...";
    try {
      const r = await api("/api/kotak/reconcile", { method: "POST" });
      $("opsMsg").textContent = r.detail;
    } catch (e) {
      $("opsMsg").textContent = `Error: ${e.message}`;
    }
  });

  async function checkOllama() {
    const r = await api("/api/ollama/status");
    $("ollamaStatusText").textContent = r.available
      ? `Online (${r.model_present ? r.model : "pull " + r.model})`
      : `${r.state} (optional — live engine unaffected)`;
  }
  $("btnAiSummarize").addEventListener("click", async () => {
    $("ollamaOutput").textContent = "Generating summary...";
    const r = await api("/api/ollama/summarize", { method: "POST" });
    $("ollamaOutput").textContent = r.summary;
  });

  $("btnKotakModal").addEventListener("click", () => $("kotakModal").classList.remove("hidden"));
  $("btnCloseModal").addEventListener("click", () => $("kotakModal").classList.add("hidden"));
  $("btnKotakConnect").addEventListener("click", async () => {
    $("kotakModalMsg").textContent = "Connecting to Kotak Neo...";
    try {
      const totp = $("kotakTotp").value.trim() || null;
      const r = await api("/api/kotak/connect", { method: "POST", body: JSON.stringify({ totp }) });
      $("kotakModalMsg").textContent = `Connected! Mapped ${r.mapped}/50 (${r.diag.ws_state}).`;
      $("kotakTotp").value = "";
    } catch (e) {
      $("kotakModalMsg").textContent = `Error: ${e.message}`;
    }
  });
  $("btnKotakDisconnect").addEventListener("click", async () => {
    await api("/api/kotak/disconnect", { method: "POST" });
    $("kotakModalMsg").textContent = "Disconnected. Back to SIM / PAPER.";
  });
  $("btnEnableLive").addEventListener("click", async () => {
    try {
      const r = await api("/api/engine/mode", {
        method: "POST",
        body: JSON.stringify({ exec_mode: "LIVE", confirm_phrase: $("liveConfirmInput").value.trim() }),
      });
      $("kotakModalMsg").textContent = r.message;
    } catch (e) {
      $("kotakModalMsg").textContent = `Blocked: ${e.message}`;
    }
  });
  $("btnBackPaper").addEventListener("click", async () => {
    const r = await api("/api/engine/mode", { method: "POST", body: JSON.stringify({ exec_mode: "PAPER" }) });
    $("kotakModalMsg").textContent = r.message;
  });

  connectWS();
  loadBars();
  setInterval(loadBars, 4000);
})();
