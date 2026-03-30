// ================================================================
//  SmartBin ML API Connector
//  Drop this file in the same folder as your dashboard HTML
//  Then add: <script src="ml_connector.js"></script>
//  in your dashboard <head> section
//
//  When the Python API is running → uses REAL ML predictions
//  When API is offline             → falls back to rule-based logic
// ================================================================

const ML_API = "http://localhost:5000";
let   ML_ONLINE = false;

// ── Check if API is alive on page load ────────────────────────
async function checkMLConnection() {
  try {
    const res = await fetch(`${ML_API}/api/health`,
                            { signal: AbortSignal.timeout(2000) });
    if (res.ok) {
      ML_ONLINE = true;
      console.log("✅ ML API connected — using real predictions");
      showMLBadge(true);
    }
  } catch {
    ML_ONLINE = false;
    console.warn("⚠️ ML API offline — using fallback logic");
    showMLBadge(false);
  }
}

function showMLBadge(online) {
  // Insert a small badge in the header showing ML status
  const existing = document.getElementById("ml-status-badge");
  if (existing) existing.remove();

  const badge = document.createElement("div");
  badge.id = "ml-status-badge";
  badge.style.cssText = `
    display:flex;align-items:center;gap:6px;
    background:${online
      ? "rgba(46,204,113,.1)"
      : "rgba(244,197,66,.1)"};
    border:1px solid ${online
      ? "rgba(46,204,113,.3)"
      : "rgba(244,197,66,.3)"};
    border-radius:30px;padding:5px 12px;
    font-size:.72rem;font-weight:800;
    color:${online ? "#2ecc71" : "#f4c542"};
    font-family:'Nunito',sans-serif;
  `;
  badge.innerHTML = `
    <div style="width:7px;height:7px;border-radius:50%;
      background:${online ? "#2ecc71" : "#f4c542"};
      ${online
        ? "animation:lpulse .9s ease-in-out infinite;"
        : ""}">
    </div>
    ${online ? "🤖 ML Active" : "⚡ Rule-Based Mode"}
  `;
  const headerRight = document.querySelector(".header-right");
  if (headerRight) headerRight.prepend(badge);
}


// ================================================================
//  1. FILL PREDICTION
//     Pass in array of hourly readings → get real ML prediction
// ================================================================
async function mlPredictFill(history) {
  if (!ML_ONLINE) return fallbackFillPrediction(history);

  try {
    const res = await fetch(`${ML_API}/api/predict/fill`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ history }),
      signal:  AbortSignal.timeout(3000),
    });
    const json = await res.json();
    if (json.status === "success") return json.data;
  } catch {
    ML_ONLINE = false;
    showMLBadge(false);
  }
  return fallbackFillPrediction(history);
}

function fallbackFillPrediction(history) {
  // Simple linear rate from last 2 readings
  const rate = history.length >= 2
    ? history[history.length - 1] - history[history.length - 2]
    : 0;
  const current = history[history.length - 1] ?? 0;
  const remaining = 100 - current;
  return {
    predicted_1h:       Math.min(100, current + rate),
    predicted_3h:       Math.min(100, current + rate * 3),
    hours_until_full:   rate > 0 ? +(remaining / rate).toFixed(1) : null,
    fill_rate_per_hour: rate,
    confidence:         "Low (offline)",
    status:             rate > 0 ? "rising" : "stable",
  };
}


// ================================================================
//  2. PRIORITY CLASSIFICATION
//     Pass bin sensor values → get ML priority + score
// ================================================================
async function mlPredictPriority(fillPct, fillRate,
                                  gasPpm, batteryPct, tempC) {
  if (!ML_ONLINE) return fallbackPriority(fillPct, fillRate);

  try {
    const res = await fetch(`${ML_API}/api/predict/priority`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({
        fill_pct:    fillPct,
        fill_rate:   fillRate,
        gas_ppm:     gasPpm,
        battery_pct: batteryPct,
        temp_c:      tempC,
      }),
      signal: AbortSignal.timeout(3000),
    });
    const json = await res.json();
    if (json.status === "success") return json.data;
  } catch {
    ML_ONLINE = false;
    showMLBadge(false);
  }
  return fallbackPriority(fillPct, fillRate);
}

function fallbackPriority(level, rate) {
  let priority, score;
  if (level > 80 || rate > 15) { priority = "HIGH";   score = 80 + level * 0.2; }
  else if (level > 50)          { priority = "MEDIUM"; score = 40 + level * 0.4; }
  else                           { priority = "LOW";    score = level * 0.5;      }
  return {
    priority,
    score:          Math.min(100, Math.round(score)),
    confidence_pct: 0,
    top_factor:     "rule-based",
    probabilities:  {},
  };
}


// ================================================================
//  3. ROUTE OPTIMIZATION
//     Pass truck + bins array → get ordered pickup route
// ================================================================
async function mlOptimizeRoute(truck, bins) {
  if (!ML_ONLINE) return fallbackRoute(truck, bins);

  try {
    const res = await fetch(`${ML_API}/api/optimize/route`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ truck, bins }),
      signal:  AbortSignal.timeout(5000),
    });
    const json = await res.json();
    if (json.status === "success") return json.data;
  } catch {
    ML_ONLINE = false;
    showMLBadge(false);
  }
  return fallbackRoute(truck, bins);
}

function fallbackRoute(truck, bins) {
  // Nearest-neighbour fallback in pure JS
  function dist(a, b) {
    const dx = a.lat - b.lat, dy = a.lng - b.lng;
    return Math.sqrt(dx * dx + dy * dy) * 111; // rough km
  }
  const sorted = [...bins].sort(
    (a, b) => (b.priority_score ?? 0) - (a.priority_score ?? 0)
  );
  let cur = truck, total = 0, stop = 0;
  const route = sorted.map(bin => {
    const d = dist(cur, bin);
    total += d; cur = bin; stop++;
    return {
      ...bin,
      stop_number:             stop,
      distance_from_prev_km:   +d.toFixed(2),
      eta_minutes:             Math.round((d / 30) * 60),
      cumulative_eta_min:      Math.round((total / 30) * 60),
    };
  });
  return {
    route,
    total_km:           +total.toFixed(2),
    stops:              route.length,
    est_total_minutes:  Math.round((total / 30) * 60),
  };
}


// ================================================================
//  4. FULL BIN ANALYSIS  (fill + priority in one call)
// ================================================================
async function mlAnalyzeBin(bin) {
  if (!ML_ONLINE) {
    // Compose from individual fallbacks
    const history = bin.hourlyHistory ?? [bin.previousLevel, bin.level];
    const fill     = fallbackFillPrediction(history);
    const rate     = fill.fill_rate_per_hour;
    const priority = fallbackPriority(bin.level, rate);
    return { bin_id: bin.bin_id, fill, priority };
  }

  try {
    const history = bin.hourlyHistory ?? [bin.previousLevel, bin.level];
    const res = await fetch(`${ML_API}/api/analyze/bin`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({
        bin_id:  bin.bin_id,
        level:   bin.level,
        temp:    bin.temp,
        humidity:bin.humidity,
        gas:     bin.gas,
        battery: bin.battery,
        history,
      }),
      signal: AbortSignal.timeout(4000),
    });
    const json = await res.json();
    if (json.status === "success") return json.data;
  } catch {
    ML_ONLINE = false;
    showMLBadge(false);
  }

  // Final fallback
  const history = bin.hourlyHistory ?? [bin.previousLevel, bin.level];
  const fill     = fallbackFillPrediction(history);
  const priority = fallbackPriority(bin.level, fill.fill_rate_per_hour);
  return { bin_id: bin.bin_id, fill, priority };
}


// ── Boot ──────────────────────────────────────────────────────
checkMLConnection();
