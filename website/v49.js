(() => {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const COLORS = {
    ink: "#1c1c1a",
    muted: "#6e6c65",
    line: "#e6e2d9",
    teal: "#1f6f63",
    slate: "#4a6484",
    rust: "#b45f3c",
    paleTeal: "#e7f1ec",
  };
  const DELTA = 5 / 12 / 0.94868;
  const ETA = 0.94868;
  const DT = 1 / 12;

  const $ = (id) => document.getElementById(id);
  const fmt = (x, d = 2) =>
    Number(x).toLocaleString("en-AU", {
      minimumFractionDigits: d,
      maximumFractionDigits: d,
    });

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attrs)) {
      el.setAttribute(key, String(value));
    }
    return el;
  }

  function clear(svg) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
  }

  function add(svg, tag, attrs = {}) {
    const el = svgEl(tag, attrs);
    svg.appendChild(el);
    return el;
  }

  function line(svg, x1, y1, x2, y2, stroke = COLORS.line, width = 1, dash = "") {
    return add(svg, "line", {
      x1, y1, x2, y2, stroke, "stroke-width": width,
      "stroke-dasharray": dash,
    });
  }

  function text(svg, x, y, value, opts = {}) {
    const el = add(svg, "text", {
      x, y,
      fill: opts.fill || COLORS.muted,
      "font-size": opts.size || 10,
      "font-family": "Helvetica, Arial, sans-serif",
      "text-anchor": opts.anchor || "start",
      "font-weight": opts.weight || 400,
    });
    el.textContent = value;
    return el;
  }

  function path(values, x0, y0, w, h, yMin, yMax) {
    if (!values.length) return "";
    const n = values.length;
    const span = Math.max(1e-9, yMax - yMin);
    return values
      .map((v, i) => {
        const x = x0 + (w * i) / Math.max(1, n - 1);
        const y = y0 + h * (1 - (v - yMin) / span);
        return `${i === 0 ? "M" : "L"}${x.toFixed(2)} ${y.toFixed(2)}`;
      })
      .join(" ");
  }

  function axis(svg, opts) {
    const { x0, y0, w, h, yMin, yMax, ticks = 5, labels = [] } = opts;
    for (let i = 0; i <= ticks; i += 1) {
      const value = yMin + ((yMax - yMin) * i) / ticks;
      const y = y0 + h * (1 - i / ticks);
      line(svg, x0, y, x0 + w, y, COLORS.line, 1);
      text(svg, x0 - 8, y + 3, opts.format ? opts.format(value) : value.toFixed(1), {
        anchor: "end", size: 9,
      });
    }
    labels.forEach((label, i) => {
      const x = x0 + (w * i) / Math.max(1, labels.length - 1);
      text(svg, x, y0 + h + 18, label, { anchor: "middle", size: 9 });
    });
  }

  // Boundary Lab ---------------------------------------------------------
  const allowances = (E, R) => Math.min(DELTA, Math.max(0, E - R));
  const ruleReserve = (E, k) =>
    Math.max(0, Math.min(20, 16 - k * Math.max(0, E - 16)));
  const toPower = (allowance) => (allowance * ETA) / DT;

  function renderBoundary() {
    const soc = $("soc");
    const slope = $("slope");
    if (!soc || !slope) return;
    const E = Number(soc.value);
    const k = Number(slope.value);
    $("socText").textContent = `${E.toFixed(3)} MWh`;
    $("slopeText").textContent = k.toFixed(2);
    const p16 = toPower(allowances(E, 16));
    const p158 = toPower(allowances(E, 15.8));
    const prule = toPower(allowances(E, ruleReserve(E, k)));
    $("v16").textContent = `${p16.toFixed(2)} MW`;
    $("v158").textContent = `${p158.toFixed(2)} MW`;
    $("vrule").textContent = `${prule.toFixed(2)} MW`;

    const svg = $("boundaryChart");
    clear(svg);
    const box = { x0: 58, y0: 28, w: 670, h: 286 };
    const xMin = 15.7;
    const xMax = 16.55;
    const yMin = 0;
    const yMax = 5.2;
    const sx = (x) => box.x0 + ((x - xMin) / (xMax - xMin)) * box.w;
    const sy = (y) => box.y0 + box.h * (1 - y / yMax);
    const labels = ["15.7", "15.8", "15.9", "16.0", "16.1", "16.2", "16.3", "16.4", "16.5"];
    axis(svg, { ...box, yMin, yMax, ticks: 5, labels, format: (v) => v.toFixed(0) });

    add(svg, "rect", {
      x: sx(16), y: box.y0, width: sx(16 + DELTA) - sx(16), height: box.h,
      fill: COLORS.paleTeal, opacity: 0.85,
    });
    text(svg, sx(16) + 8, box.y0 + 16, "effective boundary layer", {
      fill: COLORS.teal, size: 10, weight: 600,
    });
    line(svg, sx(E), box.y0, sx(E), box.y0 + box.h, COLORS.ink, 1.1, "4 4");

    const curve = (fn, color, dashed = "") => {
      const pts = [];
      for (let i = 0; i < 420; i += 1) {
        const e = xMin + ((xMax - xMin) * i) / 419;
        pts.push([sx(e), sy(toPower(fn(e)))]);
      }
      const d = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(2)} ${p[1].toFixed(2)}`).join(" ");
      add(svg, "path", {
        d, fill: "none", stroke: color, "stroke-width": 2.6,
        "stroke-dasharray": dashed,
      });
    };
    curve((e) => allowances(e, 16), COLORS.slate);
    curve((e) => allowances(e, 15.8), COLORS.rust, "6 4");
    curve((e) => allowances(e, ruleReserve(e, k)), COLORS.teal);

    [
      [p16, COLORS.slate],
      [p158, COLORS.rust],
      [prule, COLORS.teal],
    ].forEach(([p, color]) => {
      add(svg, "circle", {
        cx: sx(E), cy: sy(p), r: 4.5, fill: color, stroke: "#fff", "stroke-width": 1.5,
      });
    });

    text(svg, box.x0 + box.w, box.y0 + box.h + 38, "Stored energy E (MWh) →", {
      anchor: "end", size: 10,
    });
    text(svg, box.x0 - 44, box.y0 + 10, "MW", { size: 9 });
  }

  // Shared chart helpers -------------------------------------------------
  function chartBox(svg, opts) {
    clear(svg);
    const box = { x0: 46, y0: 18, w: 690, h: opts.h || 150 };
    const yMin = opts.yMin;
    const yMax = opts.yMax;
    const labels = opts.labels || [];
    axis(svg, { ...box, yMin, yMax, ticks: opts.ticks || 4, labels, format: opts.format });
    return { box, yMin, yMax };
  }

  function drawCursor(svg, x, y0, h) {
    line(svg, x, y0, x, y0 + h, "#9f9a8e", 1, "3 3");
  }

  // Replay Lab -----------------------------------------------------------
  const replay = {
    data: null,
    eventKey: null,
    day: 0,
    interval: 0,
    timer: null,
    show: { scalar: true, constant: true, rule: true },
  };
  const policyOrder = ["scalar", "constant", "rule"];
  const policyColors = {
    scalar: COLORS.slate,
    constant: COLORS.rust,
    rule: COLORS.teal,
  };
  const policyNames = {
    scalar: "Scalar R = 16",
    constant: "Constant R = 15.80",
    rule: "V46 release",
  };

  function currentEvent() {
    return replay.data.events[replay.eventKey];
  }

  function dayStart() {
    return replay.day * 288;
  }

  function dayLabel(event, day) {
    const index = Math.min(event.times.length - 1, day * 288);
    const d = new Date(event.times[index]);
    return `Day ${day + 1} · ${d.toLocaleDateString("en-AU", {
      day: "2-digit", month: "short",
    })}`;
  }

  function populateEventSelect() {
    const select = $("eventSelect");
    select.innerHTML = "";
    Object.entries(replay.data.events).forEach(([key, event]) => {
      const option = document.createElement("option");
      option.value = key;
      option.textContent = event.label;
      select.appendChild(option);
    });
    replay.eventKey = Object.keys(replay.data.events)[0];
    select.value = replay.eventKey;
    populateDaySelect();
  }

  function populateDaySelect() {
    const select = $("daySelect");
    select.innerHTML = "";
    const event = currentEvent();
    const days = Math.ceil(event.steps / 288);
    for (let day = 0; day < days; day += 1) {
      const option = document.createElement("option");
      option.value = String(day);
      option.textContent = dayLabel(event, day);
      select.appendChild(option);
    }
    replay.day = 0;
    select.value = "0";
  }

  function slice(values) {
    const start = dayStart();
    return values.slice(start, start + 288);
  }

  function renderReplay() {
    const event = currentEvent();
    if (!event) return;
    const start = dayStart();
    const n = Math.min(288, event.steps - start);
    const price = event.prices.slice(start, start + n);
    const index = start + Math.min(replay.interval, n - 1);
    const priceMin = Math.min(...price);
    const priceMax = Math.max(...price);
    const pad = Math.max(1, (priceMax - priceMin) * 0.08);
    const timeLabels = [0, 72, 144, 216, 288].map((i) => {
      const t = new Date(event.times[Math.min(start + i, start + n - 1)]);
      return t.toLocaleTimeString("en-AU", { hour: "2-digit", minute: "2-digit", hour12: false });
    });
    const timeValue = new Date(event.times[index]).toLocaleTimeString("en-AU", {
      hour: "2-digit", minute: "2-digit", hour12: false,
    });
    $("timeText").textContent = timeValue;

    // Price chart
    {
      const svg = $("priceChart");
      const { box, yMin, yMax } = chartBox(svg, {
        yMin: Math.max(0, Math.floor(priceMin - pad)),
        yMax: Math.ceil(priceMax + pad),
        h: 150,
        ticks: 4,
        labels: timeLabels,
        format: (v) => `$${fmt(v, 0)}`,
      });
      const sx = (i) => box.x0 + (box.w * i) / Math.max(1, n - 1);
      const sy = (v) => box.y0 + box.h * (1 - (v - yMin) / Math.max(1e-9, yMax - yMin));
      const d = price.map((v, i) => `${i ? "L" : "M"}${sx(i).toFixed(2)} ${sy(v).toFixed(2)}`).join(" ");
      add(svg, "path", { d, fill: "none", stroke: COLORS.slate, "stroke-width": 1.8 });
      if (yMax > 5000 && yMin < 5000) {
        line(svg, box.x0, sy(5000), box.x0 + box.w, sy(5000), COLORS.rust, 1, "5 4");
        text(svg, box.x0 + box.w - 4, sy(5000) - 4, "5,000 AUD/MWh threshold", {
          anchor: "end", size: 8, fill: COLORS.rust,
        });
      }
      drawCursor(svg, sx(replay.interval), box.y0, box.h);
    }

    // Energy chart
    {
      const svg = $("energyChart");
      const { box } = chartBox(svg, {
        yMin: 8, yMax: 20, h: 170, ticks: 4, labels: timeLabels,
        format: (v) => `${v.toFixed(0)}`,
      });
      const sx = (i) => box.x0 + (box.w * i) / Math.max(1, n - 1);
      const sy = (v) => box.y0 + box.h * (1 - (v - 8) / 12);
      line(svg, box.x0, sy(16), box.x0 + box.w, sy(16), COLORS.line, 1, "4 4");
      text(svg, box.x0 + 6, sy(16) - 4, "16 MWh", { size: 8 });
      policyOrder.forEach((policy) => {
        if (!replay.show[policy]) return;
        const values = slice(event.policies[policy].trace.energy);
        const d = values.map((v, i) => `${i ? "L" : "M"}${sx(i).toFixed(2)} ${sy(v).toFixed(2)}`).join(" ");
        add(svg, "path", {
          d, fill: "none", stroke: policyColors[policy], "stroke-width": 1.9,
        });
      });
      drawCursor(svg, sx(replay.interval), box.y0, box.h);
      text(svg, box.x0 + box.w, box.y0 + box.h + 36, "Stored energy (MWh)", {
        anchor: "end", size: 9,
      });
    }

    // Cumulative difference chart
    {
      const svg = $("diffChart");
      const scalarCum = event.policies.scalar.trace.cumulative;
      const series = {};
      let lo = 0;
      let hi = 0;
      policyOrder.forEach((policy) => {
        if (!replay.show[policy]) return;
        series[policy] = slice(event.policies[policy].trace.cumulative).map(
          (value, i) => value - slice(scalarCum)[i]
        );
        series[policy].forEach((v) => {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        });
      });
      const pad = Math.max(10, (hi - lo) * 0.08);
      const { box, yMin, yMax } = chartBox(svg, {
        yMin: Math.floor(lo - pad), yMax: Math.ceil(hi + pad), h: 170,
        ticks: 4, labels: timeLabels,
        format: (v) => `${v >= 0 ? "+" : ""}${Math.round(v)}`,
      });
      const sx = (i) => box.x0 + (box.w * i) / Math.max(1, n - 1);
      const sy = (v) => box.y0 + box.h * (1 - (v - yMin) / Math.max(1e-9, yMax - yMin));
      line(svg, box.x0, sy(0), box.x0 + box.w, sy(0), COLORS.muted, 1);
      policyOrder.forEach((policy) => {
        if (!series[policy]) return;
        const d = series[policy].map((v, i) => `${i ? "L" : "M"}${sx(i).toFixed(2)} ${sy(v).toFixed(2)}`).join(" ");
        add(svg, "path", {
          d, fill: "none", stroke: policyColors[policy], "stroke-width": 1.9,
        });
      });
      drawCursor(svg, sx(replay.interval), box.y0, box.h);
      text(svg, box.x0 + box.w, box.y0 + box.h + 36, "AUD versus scalar", {
        anchor: "end", size: 9,
      });
    }

    // Readout
    const items = [];
    items.push(["Event", event.label]);
    items.push(["Day", dayLabel(event, replay.day)]);
    items.push(["Time", timeValue]);
    items.push(["Price", `${fmt(event.prices[index], 0)} AUD/MWh`]);
    policyOrder.forEach((policy) => {
      if (!replay.show[policy]) return;
      const trace = event.policies[policy].trace;
      items.push([`${policyNames[policy]} · SOC`, `${fmt(trace.energy[index], 2)} MWh`]);
    });
    policyOrder.forEach((policy) => {
      if (!replay.show[policy]) return;
      const trace = event.policies[policy].trace;
      items.push([`${policyNames[policy]} · discharge`, `${fmt(trace.discharge[index], 2)} MW`]);
    });
    const baseline = event.policies.scalar.trace.cumulative[index];
    policyOrder.forEach((policy) => {
      if (!replay.show[policy] || policy === "scalar") return;
      const diff = event.policies[policy].trace.cumulative[index] - baseline;
      items.push([`${policyNames[policy]} · Δ`, `${diff >= 0 ? "+" : ""}${fmt(diff, 1)} AUD`]);
    });
    $("replayReadout").innerHTML = items
      .map(([label, value]) => `<div><span>${label}</span><strong>${value}</strong></div>`)
      .join("");
    $("replayStatus").textContent = `${event.label} · ${n} saved intervals · browser reads precomputed traces only.`;
  }

  function stopPlay() {
    if (replay.timer) clearInterval(replay.timer);
    replay.timer = null;
    const btn = $("playBtn");
    if (btn) btn.textContent = "Play day";
  }

  function togglePlay() {
    if (replay.timer) {
      stopPlay();
      return;
    }
    const btn = $("playBtn");
    btn.textContent = "Pause";
    replay.timer = setInterval(() => {
      replay.interval += 1;
      if (replay.interval > 287) {
        replay.interval = 287;
        stopPlay();
      }
      $("timeSlider").value = String(replay.interval);
      renderReplay();
    }, 90);
  }

  function initReplay(data) {
    replay.data = data;
    populateEventSelect();
    $("eventSelect").addEventListener("change", (event) => {
      replay.eventKey = event.target.value;
      populateDaySelect();
      replay.interval = 0;
      $("timeSlider").value = "0";
      renderReplay();
    });
    $("daySelect").addEventListener("change", (event) => {
      replay.day = Number(event.target.value);
      replay.interval = 0;
      $("timeSlider").value = "0";
      renderReplay();
    });
    $("timeSlider").addEventListener("input", (event) => {
      replay.interval = Number(event.target.value);
      renderReplay();
    });
    ["scalar", "constant", "rule"].forEach((policy) => {
      const el = $(`show${policy[0].toUpperCase()}${policy.slice(1)}`);
      el.addEventListener("change", () => {
        replay.show[policy] = el.checked;
        renderReplay();
      });
    });
    $("playBtn").addEventListener("click", togglePlay);
    renderReplay();
  }

  // Counterfactual fork --------------------------------------------------
  const fork = { data: null, key: "t443", interval: 0 };

  function renderFork() {
    const cf = fork.data.counterfactuals[fork.key];
    if (!cf) return;
    const event = fork.data.events["2024_02_cluster"];
    const offset = cf.event_index;
    const prices = event.prices.slice(offset, offset + cf.reference.horizon);
    const n = cf.reference.horizon;
    const index = Math.min(fork.interval, n - 1);
    const time = new Date(event.times[offset + index]).toLocaleTimeString("en-AU", {
      hour: "2-digit", minute: "2-digit", hour12: false,
    });
    $("cfTime").textContent = time;
    $("forkCard").innerHTML = `
      <div class="big ${cf.advantage_aud >= 0 ? "gain" : "loss"}">${cf.advantage_aud >= 0 ? "+" : ""}${fmt(cf.advantage_aud, 2)} AUD</div>
      <dl>
        <div><dt>Full-event advantage</dt><dd>${cf.advantage_aud >= 0 ? "+" : ""}${fmt(cf.advantage_aud, 2)}</dd></div>
        <div><dt>Reserve shadow</dt><dd>${fmt(cf.shadow_aud_mwh, 2)} AUD/MWh</dd></div>
        <div><dt>Cleared Δ at fork</dt><dd>${fmt(cf.cleared_delta_mw, 3)} MW</dd></div>
        <div><dt>Initial energy</dt><dd>${fmt(cf.energy0, 3)} MWh</dd></div>
        <div><dt>Price at fork</dt><dd>${fmt(cf.price0, 0)} AUD/MWh</dd></div>
      </dl>`;

    document.querySelectorAll(".fork-choice").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.cf === fork.key);
    });

    // Energy chart
    {
      const svg = $("cfEnergyChart");
      const { box } = chartBox(svg, {
        yMin: 0, yMax: 20, h: 170, ticks: 4,
        labels: ["0", "72", "144", "216", "288"],
        format: (v) => `${v.toFixed(0)}`,
      });
      const sx = (i) => box.x0 + (box.w * i) / Math.max(1, n - 1);
      const sy = (v) => box.y0 + box.h * (1 - v / 20);
      [["reference", COLORS.slate], ["intervention", COLORS.teal]].forEach(([key, color]) => {
        const values = cf[key].energy;
        const d = values.map((v, i) => `${i ? "L" : "M"}${sx(i).toFixed(2)} ${sy(v).toFixed(2)}`).join(" ");
        add(svg, "path", { d, fill: "none", stroke: color, "stroke-width": 2 });
      });
      drawCursor(svg, sx(index), box.y0, box.h);
      text(svg, box.x0 + 6, box.y0 + 12, "reference", { size: 9, fill: COLORS.slate });
      text(svg, box.x0 + 6, box.y0 + 26, "intervention", { size: 9, fill: COLORS.teal });
      text(svg, box.x0 + box.w, box.y0 + box.h + 36, "Intervals after fork", {
        anchor: "end", size: 9,
      });
    }

    // Difference chart
    {
      const svg = $("cfDiffChart");
      const diff = cf.intervention.cumulative.map(
        (v, i) => v - cf.reference.cumulative[i]
      );
      const lo = Math.min(0, ...diff);
      const hi = Math.max(0, ...diff);
      const pad = Math.max(10, (hi - lo) * 0.08);
      const { box, yMin, yMax } = chartBox(svg, {
        yMin: Math.floor(lo - pad), yMax: Math.ceil(hi + pad), h: 170,
        ticks: 4, labels: ["0", "72", "144", "216", "288"],
        format: (v) => `${v >= 0 ? "+" : ""}${Math.round(v)}`,
      });
      const sx = (i) => box.x0 + (box.w * i) / Math.max(1, n - 1);
      const sy = (v) => box.y0 + box.h * (1 - (v - yMin) / Math.max(1e-9, yMax - yMin));
      line(svg, box.x0, sy(0), box.x0 + box.w, sy(0), COLORS.muted, 1);
      const d = diff.map((v, i) => `${i ? "L" : "M"}${sx(i).toFixed(2)} ${sy(v).toFixed(2)}`).join(" ");
      add(svg, "path", { d, fill: "none", stroke: COLORS.teal, "stroke-width": 2 });
      drawCursor(svg, sx(index), box.y0, box.h);
      text(svg, box.x0 + box.w, box.y0 + box.h + 36, "AUD", {
        anchor: "end", size: 9,
      });
    }

    const eRef = cf.reference.energy[index];
    const eInt = cf.intervention.energy[index];
    const dRef = cf.reference.discharge[index];
    const dInt = cf.intervention.discharge[index];
    const cumDiff = cf.intervention.cumulative[index] - cf.reference.cumulative[index];
    const items = [
      ["Time", time],
      ["Price", `${fmt(prices[index], 0)} AUD/MWh`],
      ["SOC · reference", `${fmt(eRef, 2)} MWh`],
      ["SOC · intervention", `${fmt(eInt, 2)} MWh`],
      ["Δ SOC", `${eInt - eRef >= 0 ? "+" : ""}${fmt(eInt - eRef, 3)} MWh`],
      ["Discharge · reference", `${fmt(dRef, 2)} MW`],
      ["Discharge · intervention", `${fmt(dInt, 2)} MW`],
      ["Cumulative Δ", `${cumDiff >= 0 ? "+" : ""}${fmt(cumDiff, 1)} AUD`],
      ["Window", "24 h after fork"],
    ];
    $("cfReadout").innerHTML = items
      .map(([label, value]) => `<div><span>${label}</span><strong>${value}</strong></div>`)
      .join("");
  }

  function initFork(data) {
    fork.data = data;
    document.querySelectorAll(".fork-choice").forEach((button) => {
      button.addEventListener("click", () => {
        fork.key = button.dataset.cf;
        fork.interval = 0;
        $("cfSlider").value = "0";
        renderFork();
      });
    });
    $("cfSlider").addEventListener("input", (event) => {
      fork.interval = Number(event.target.value);
      renderFork();
    });
    renderFork();
  }

  // Reveal motion --------------------------------------------------------
  function initReveal() {
    const items = document.querySelectorAll(".reveal");
    if (!("IntersectionObserver" in window)) {
      items.forEach((item) => item.classList.add("is-visible"));
      return;
    }
    document.body.classList.add("reveal-ready");
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { rootMargin: "0px 0px -8% 0px", threshold: 0.08 }
    );
    items.forEach((item) => observer.observe(item));
  }

  async function init() {
    renderBoundary();
    $("soc").addEventListener("input", renderBoundary);
    $("slope").addEventListener("input", renderBoundary);
    initReveal();
    try {
      const response = await fetch("v49_data.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      initReplay(data);
      initFork(data);
    } catch (error) {
      const status = $("replayStatus");
      if (status) {
        status.textContent = "Saved trajectories could not load. Serve this page over HTTP so the browser can fetch v49_data.json.";
      }
      console.error("V49 data failed to load", error);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
