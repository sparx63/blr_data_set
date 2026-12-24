const stateColors = {
  KNOWN: "#7dce82",
  NOVEL: "#e8c872",
  NOISE: "#8aa0b8",
  AMBIGUOUS: "#e39a6a",
};

const store = {
  records: [],
  metrics: {},
  umap: [],
  clusters: [],
  health: null,
  bundled: {
    audioOgg: new Set(),
    audioMp3: new Set(),
    spectrogram: new Set(),
    image: new Set(),
    crop: new Set(),
  },
  filter: "ALL",
};

function $(sel) { return document.querySelector(sel); }
function $all(sel) { return [...document.querySelectorAll(sel)]; }

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function showTab(name) {
  $all(".tab").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === name));
  $all(".panel").forEach((panel) => panel.classList.toggle("active", panel.id === name));
}

function badge(state) {
  return `<span class="badge ${esc(state)}">${esc(state)}</span>`;
}

const DEMO_PROXY_SITES = new Set(["Sigur", "Avalanche", "Ooty_Shola", "Pykara", "Coonoor", "Mudumalai"]);
function proxySiteBadge(site, flag) {
  const isProxy = flag === true || DEMO_PROXY_SITES.has(String(site || ""));
  return isProxy ? ` <span class="badge NOISE" title="Assigned demo site label — not the true recording GPS">PROXY SITE LABEL</span>` : "";
}

function setStatusStrip(mode, pillText, metaText) {
  const pill = $("#status-pill");
  const meta = $("#status-meta");
  if (pill) {
    pill.className = `status-pill ${mode}`;
    pill.textContent = pillText;
  }
  if (meta) meta.textContent = metaText || "";
}

function renderAudioPlayerHtml(rec) {
  const oid = rec.obs_id;
  const hasOgg = store.bundled.audioOgg.has(oid);
  const hasMp3 = store.bundled.audioMp3.has(oid);
  if (!hasOgg && !hasMp3) {
    return `<p class="muted media-note">audio not included in this deployment</p>`;
  }
  const sources = [];
  if (hasOgg) sources.push(`<source src="/api/media/audio/${esc(oid)}.ogg" type="audio/ogg">`);
  if (hasMp3) sources.push(`<source src="/api/media/audio/${esc(oid)}.mp3" type="audio/mpeg">`);
  return `
    <div class="audio-wrap" data-audio-wrap="${esc(oid)}">
      <audio controls preload="auto" data-obs-audio="${esc(oid)}">
        ${sources.join("")}
      </audio>
      <p class="media-err" hidden></p>
    </div>
  `;
}

function bindMediaDiagnostics(container) {
  if (!container) return;
  container.querySelectorAll("audio[data-obs-audio]").forEach((audioEl) => {
    const wrap = audioEl.closest(".audio-wrap");
    const errEl = wrap ? wrap.querySelector(".media-err") : null;
    const sources = [...audioEl.querySelectorAll("source")];
    let failedSources = 0;

    const showErr = (badUrl) => {
      if (!errEl) return;
      errEl.textContent = `Audio failed to load: ${badUrl || audioEl.currentSrc || "unknown URL"}`;
      errEl.hidden = false;
    };

    audioEl.addEventListener("canplay", () => {
      if (errEl) errEl.hidden = true;
    });
    audioEl.addEventListener("error", () => {
      showErr(audioEl.currentSrc || sources[0]?.getAttribute("src"));
    });
    sources.forEach((srcEl) => {
      srcEl.addEventListener("error", () => {
        failedSources += 1;
        if (failedSources >= sources.length) {
          showErr(srcEl.getAttribute("src"));
        }
      });
    });
  });

  container.querySelectorAll("img[data-media-img]").forEach((imgEl) => {
    imgEl.addEventListener("error", () => {
      const note = imgEl.nextElementSibling;
      imgEl.style.display = "none";
      if (note && note.classList.contains("media-err")) {
        note.textContent = `Image failed to load: ${imgEl.getAttribute("src")}`;
        note.hidden = false;
      }
    });
  });
}

function openDrawer(rec) {
  const drawer = $("#drawer");
  const oid = rec.obs_id;
  const audioHtml = rec.audio ? renderAudioPlayerHtml(rec) : "";
  const specHtml = rec.audio && store.bundled.spectrogram.has(oid)
    ? `<img class="spec" data-media-img src="/api/media/spectrogram/${esc(oid)}.png" alt="Mel spectrogram" /><p class="media-err" hidden></p>`
    : (rec.audio ? `<p class="muted media-note">spectrogram not included in this deployment</p>` : "");
  const imageHtml = rec.image && store.bundled.image.has(oid)
    ? `<img data-media-img src="/api/media/image/${esc(oid)}.jpg" alt="Camera trap frame" /><p class="media-err" hidden></p>`
    : (rec.image ? `<p class="muted media-note">image not included in this deployment</p>` : "");
  const hab = rec.habitat || {};

  $("#drawer-body").innerHTML = `
    <p class="eyebrow">${esc(oid)} · ${esc(rec.site)}${proxySiteBadge(rec.site, rec.site_is_proxy)}</p>
    <h2>${esc(rec.fusion.species || rec.fusion.state)}</h2>
    <p>${badge(rec.fusion.state)} · confidence ${Number(rec.fusion.confidence || 0).toFixed(2)}</p>
    <p>${esc(rec.explanation)}</p>
    ${imageHtml}${specHtml}${audioHtml}
    <p class="muted">Habitat ${esc(hab.habitat || "unknown")} · LST ${hab.lst_c ?? "—"} C · NDVI ${hab.ndvi ?? "—"}</p>
    <p class="muted">${esc(hab.note || "Satellite telemetry provides habitat context only.")}</p>
    <div class="row">
      <button class="speak" data-speak="${esc(oid)}">Speak explanation</button>
      <button class="drop" data-whatif="${esc(oid)}" data-drop="audio">Drop audio</button>
      <button class="drop" data-whatif="${esc(oid)}" data-drop="image">Drop image</button>
    </div>
    <p id="whatif-note" class="muted"></p>
  `;
  bindMediaDiagnostics($("#drawer-body"));
  drawer.hidden = false;
}

async function speak(obsId) {
  const noteEl = $("#whatif-note");
  try {
    const res = await fetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ obs_id: obsId }),
    });
    if (!res.ok) {
      if (noteEl) noteEl.textContent = `Speak request failed (/api/speak · HTTP ${res.status}).`;
      return;
    }
    const data = await res.json();
    if (data.mode === "elevenlabs" && data.url) {
      new Audio(data.url).play();
      return;
    }
    if (noteEl && data.reason) noteEl.textContent = data.reason;
    if ("speechSynthesis" in window) {
      const utter = new SpeechSynthesisUtterance(data.text || "");
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(utter);
    }
  } catch (err) {
    if (noteEl) noteEl.textContent = `Speak request failed (/api/speak · ${err.message}).`;
  }
}

function renderOverview() {
  const counts = { KNOWN: 0, NOVEL: 0, NOISE: 0, AMBIGUOUS: 0 };
  store.records.forEach((r) => {
    const st = r.fusion?.state || "AMBIGUOUS";
    counts[st] = (counts[st] || 0) + 1;
  });
  const species = new Set(store.records.filter((r) => r.fusion?.state === "KNOWN" && r.fusion?.species).map((r) => r.fusion.species));
  const m = store.metrics || {};
  $("#overview").innerHTML = `
    <div class="grid-2">
      <div>
        <p class="eyebrow">Field board</p>
        <h2>What the forest is willing to say</h2>
        <p class="muted">Four states stay visible. Unknown animals are never forced into a known name.</p>
        <div class="cards">
          ${Object.entries(counts).map(([k, v]) => `<article class="card"><div class="label">${k}</div><div class="value ${k}">${v}</div></article>`).join("")}
        </div>
        <article class="card">
          <h3>Honest scores on the frozen test split</h3>
          <p>Strict end-to-end accuracy: <strong>${fmt(m.strict_end_to_end)}</strong> · candidate-inclusive: <strong>${fmt(m.candidate_including_ambiguous ?? m.known_accuracy)}</strong> · ungated: <strong>${fmt(m.ungated_closed_set)}</strong></p>
          <p>Accepted macro-F1: <strong>${fmt(m.known_macro_f1)}</strong> · Open-set AUROC: <strong>${fmt(m.openset_auroc)}</strong> · unknown recall: <strong>${fmt(m.unknown_recall_novel_or_ambiguous ?? m.unknown_recall)}</strong></p>
          <p>Noise catch rate: <strong>${fmt(m.noise_f1)}</strong> · known species named: <strong>${species.size}</strong></p>
          <p class="muted">Proxy evaluation pack (ESC-50 + Caltech Camera Traps); small n (&lt;30) slices are indicative only.</p>
        </article>
      </div>
      <aside class="card">
        <img src="/static/theme/rune-gate.jpg" alt="Rune gate opening onto a forest path" />
        <h3>How to read a trail</h3>
        <p>Known means a confident match. Novel means a biological pattern far from the reference bank. Noise is wind, rain, engines, or empty frames. Ambiguous asks a person to look again.</p>
      </aside>
    </div>
  `;
}

function renderSpecies() {
  const rows = store.records.filter((r) => store.filter === "ALL" || r.fusion.state === store.filter);
  $("#species").innerHTML = `
    <p class="eyebrow">Recognition</p>
    <h2>Named only when the evidence holds</h2>
    <div class="row" style="margin-bottom:1rem">
      ${["ALL", "KNOWN", "NOVEL", "NOISE", "AMBIGUOUS"].map((s) => `<button class="tab ${store.filter === s ? "active" : ""}" data-filter="${s}">${s}</button>`).join("")}
    </div>
    <div class="card" style="overflow:auto">
      <table>
        <thead><tr><th>Observation</th><th>State</th><th>Species</th><th>Confidence</th><th>Plausibility</th><th>Why</th></tr></thead>
        <tbody>
          ${rows.slice(0, 80).map((r) => `
            <tr data-obs="${esc(r.obs_id)}">
              <td>${esc(r.obs_id)}<div class="muted">${esc(r.site)}${proxySiteBadge(r.site, r.site_is_proxy)}</div></td>
              <td>${badge(r.fusion.state)}</td>
              <td>${esc(r.fusion.species || "—")}</td>
              <td>${Number(r.fusion.confidence || 0).toFixed(2)}</td>
              <td>${Number(r.fusion.plausibility ?? 0).toFixed(2)}</td>
              <td>${esc(r.explanation)}</td>
            </tr>`).join("")}
        </tbody>
      </table>
    </div>
  `;
}

function diverse(records, keyFn, limit) {
  const buckets = new Map();
  records.forEach((rec) => {
    const key = keyFn(rec) || "unknown";
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(rec);
  });
  const out = [];
  let added = true;
  while (out.length < limit && added) {
    added = false;
    for (const group of buckets.values()) {
      if (group.length && out.length < limit) {
        out.push(group.shift());
        added = true;
      }
    }
  }
  return out;
}

function renderAcoustic() {
  const audioRecs = store.records.filter((r) => r.audio);
  const bundled = audioRecs.filter((r) => store.bundled.audioOgg.has(r.obs_id) || store.bundled.audioMp3.has(r.obs_id));
  const unbundled = audioRecs.filter((r) => !store.bundled.audioOgg.has(r.obs_id) && !store.bundled.audioMp3.has(r.obs_id));
  const rows = [...diverse(bundled, (r) => r.fusion.state, 20), ...unbundled.slice(0, 2)];

  $("#acoustic").innerHTML = `
    <p class="eyebrow">Bioacoustics</p>
    <h2>Echoes, noise, and overlapping calls</h2>
    <p class="muted">Playable &le;5 s OGG + MP3 clips from the curated bundle (${bundled.length} bundled of ${audioRecs.length} audio observations).</p>
    <div class="gallery">
      ${rows.map((r) => {
        const oid = r.obs_id;
        const specHtml = store.bundled.spectrogram.has(oid)
          ? `<img data-media-img src="/api/media/spectrogram/${esc(oid)}.png" alt="Spectrogram for ${esc(oid)}" /><p class="media-err" hidden></p>`
          : `<p class="muted media-note">spectrogram not included in this deployment</p>`;
        return `
          <article class="tile" data-obs="${esc(oid)}">
            ${specHtml}
            ${renderAudioPlayerHtml(r)}
            <p>${badge(r.fusion.state)} ${esc(oid)}</p>
            <p class="muted">${esc(r.fusion.species || r.fusion.candidate || "review")} · noise ratio ${Number(r.audio.noise_ratio || 0).toFixed(2)} · overlap ${Number(r.audio.overlap_count || 0)}</p>
          </article>
        `;
      }).join("")}
    </div>
  `;
  bindMediaDiagnostics($("#acoustic"));
}

function renderCamera() {
  const imgRecs = store.records.filter((r) => r.image);
  const bundled = imgRecs.filter((r) => store.bundled.image.has(r.obs_id));
  const unbundled = imgRecs.filter((r) => !store.bundled.image.has(r.obs_id));
  const rows = [...diverse(bundled, (r) => r.fusion.species || r.true_species || r.fusion.state, 22), ...unbundled.slice(0, 2)];

  $("#camera").innerHTML = `
    <p class="eyebrow">Camera traps</p>
    <h2>Frames that survived blur, night, and empty triggers</h2>
    <p class="muted">Curated camera-trap thumbnails (${bundled.length} bundled of ${imgRecs.length} visual observations).</p>
    <div class="gallery">
      ${rows.map((r) => {
        const oid = r.obs_id;
        const imgHtml = store.bundled.image.has(oid)
          ? `<img data-media-img loading="lazy" src="/api/media/image/${esc(oid)}.jpg" alt="Camera trap ${esc(oid)}" /><p class="media-err" hidden></p>`
          : `<p class="muted media-note">image not included in this deployment</p>`;
        return `
          <article class="tile" data-obs="${esc(oid)}">
            ${imgHtml}
            <p>${badge(r.fusion.state)} ${esc(r.fusion.species || r.fusion.candidate || "review")}</p>
            <p class="muted">quality ${Number(r.image.quality || 0).toFixed(2)}</p>
          </article>
        `;
      }).join("")}
    </div>
  `;
  bindMediaDiagnostics($("#camera"));
}

function drawScatter() {
  const canvas = $("#scatter");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!store.umap.length) {
    ctx.fillStyle = "#d7e4d2";
    ctx.fillText("No unnamed observations to plot yet.", 24, 40);
    return;
  }
  const xs = store.umap.map((p) => Number(p.x));
  const ys = store.umap.map((p) => Number(p.y));
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  store.umap.forEach((p) => {
    const x = 40 + ((Number(p.x) - minX) / (maxX - minX + 1e-6)) * (canvas.width - 80);
    const y = 30 + ((Number(p.y) - minY) / (maxY - minY + 1e-6)) * (canvas.height - 60);
    ctx.beginPath();
    ctx.fillStyle = p.artefact === true || p.artefact === "True" ? "#e39a6a" : stateColors[p.state] || "#e8c872";
    ctx.arc(x, canvas.height - y, 6, 0, Math.PI * 2);
    ctx.fill();
  });
  const notes = store.umap.filter((p) => p.artefact === true || p.artefact === "True").slice(0, 5);
  $("#cluster-notes").innerHTML = notes.length
    ? notes.map((p) => `<p class="muted">${esc(p.obs_id)} sits in an artefact-flagged cluster.</p>`).join("")
    : `<p class="muted">No artefact-dominated cluster is flagged in this run.</p>`;
}

function renderClusters() {
  const clHtml = (store.clusters || []).map((c) => `
    <article class="obs">
      <p class="eyebrow">${esc(c.cluster_id)} · ${esc(c.modality_space)} · n=${esc(c.size)}</p>
      <h3>coherence ${Number(c.coherence || 0).toFixed(2)} · artefact=${Boolean(c.artefact_flag)}</h3>
      <p class="muted">sites: ${esc((c.top_sites || []).join(", "))}</p>
    </article>
  `).join("");
  $("#clusters").innerHTML = `
    <div class="grid-2">
      <div>
        <p class="eyebrow">Discovery</p>
        <h2>Unnamed groves</h2>
        <p class="muted">Novel and ambiguous observations are clustered per modality. A grove tied to one recorder is flagged as a possible artefact.</p>
        <canvas id="scatter" class="scatter" width="800" height="420"></canvas>
      </div>
      <aside class="card">
        <img src="/static/theme/shola-ruins.jpg" alt="Misty shola ruins" />
        <h3>What a cluster is not</h3>
        <p>A cluster is a recurring pattern, not a newly named species. Scientists still inspect the audio and frames.</p>
        <div id="cluster-notes"></div>
        <div class="priority-list" style="margin-top:0.8rem">${clHtml}</div>
      </aside>
    </div>
  `;
  drawScatter();
}

function heatColor(lst) {
  const num = Number(lst);
  const t = Number.isFinite(num) ? Math.max(0, Math.min(1, (num - 12) / 20)) : 0.4;
  const r = Math.round(80 + t * 150);
  const g = Math.round(170 - t * 80);
  const b = Math.round(90 - t * 40);
  return `rgb(${r},${g},${b})`;
}

function renderEcology() {
  const sites = {};
  store.records.forEach((r) => {
    if (r.site && r.habitat) sites[r.site] = r.habitat;
  });
  const anomalies = store.records.filter((r) => Number(r.eco_anomaly || 0) >= 0.6).slice(0, 8);
  $("#ecology").innerHTML = `
    <p class="eyebrow">Habitat context</p>
    <h2>Heat and canopy, not animal sightings from space</h2>
    <p class="muted">Land-surface temperature and NDVI tell us whether a species claim fits the site. A 100 m to 1 km thermal pixel cannot see an elephant under the canopy.</p>
    <div class="habitat-map">
      ${Object.entries(sites).map(([site, h]) => `
        <article class="heat" style="background:${heatColor(h.lst_c)}">
          <div>${esc(site)}${proxySiteBadge(site, true)}</div>
          <div>LST ${h.lst_c ?? "—"} C</div>
          <div>NDVI ${h.ndvi ?? "—"}</div>
          <div>${esc(h.habitat || "—")}</div>
        </article>`).join("")}
    </div>
    <article class="card" style="margin-top:1rem">
      <h3>Ecological anomalies</h3>
      ${anomalies.length ? anomalies.map((r) => `<p>${esc(r.obs_id)}: ${esc(r.explanation)}</p>`).join("") : `<p class="muted">No confident but implausible calls in this slice.</p>`}
    </article>
  `;
}

function renderPriority() {
  const rows = [...store.records].sort((a, b) => Number(b.priority || 0) - Number(a.priority || 0)).slice(0, 20);
  $("#priority").innerHTML = `
    <p class="eyebrow">Investigation queue</p>
    <h2>What a scientist should open first</h2>
    <div class="priority-list">
      ${rows.map((r, i) => `
        <article class="obs" data-obs="${esc(r.obs_id)}">
          <p class="eyebrow">Trail ${String(i + 1).padStart(2, "0")} · ${esc(r.site)}${proxySiteBadge(r.site, r.site_is_proxy)} · score ${Number(r.priority || 0).toFixed(3)}</p>
          <h3>${esc(r.fusion.state)}${r.fusion.species ? " · " + esc(r.fusion.species) : ""}</h3>
          <p>${esc(r.explanation)}</p>
        </article>`).join("")}
    </div>
  `;
}

function fmt(v) {
  return v === null || v === undefined ? "—" : Number(v).toFixed(3);
}

function renderAll() {
  renderOverview();
  renderSpecies();
  renderAcoustic();
  renderCamera();
  renderClusters();
  renderEcology();
  renderPriority();
}

const V2_STATE_MAP = {
  known: "KNOWN",
  potential_unknown: "NOVEL",
  noise: "NOISE",
  ambiguous: "AMBIGUOUS",
};

function adaptV2Record(r) {
  const st = V2_STATE_MAP[r.state] || V2_STATE_MAP[r.fusion?.state] || String(r.state || "").toUpperCase();
  const audio = r.audio ? { ...r.audio, spectrogram: r.audio.spectrogram_url || r.audio.spectrogram } : r.audio;
  return {
    ...r,
    fusion: { ...(r.fusion || {}), state: st },
    priority: r.investigation_priority ?? r.priority ?? 0,
    eco_anomaly: r.habitat?.eco_anomaly ?? r.eco_anomaly ?? 0,
    audio,
  };
}

function adaptV2Point(p) {
  return {
    ...p,
    state: V2_STATE_MAP[p.state] || String(p.state || "").toUpperCase(),
    artefact: p.artefact_flag ?? p.artefact ?? false,
  };
}

async function fetchJsonStrict(url, timeoutMs = 15000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, { signal: ctrl.signal });
    if (!res.ok) {
      throw { url, status: res.status, detail: res.statusText || `HTTP ${res.status}` };
    }
    return await res.json();
  } catch (err) {
    if (err && err.url) throw err;
    throw { url, status: err?.name === "AbortError" ? "TIMEOUT" : "NETWORK_ERROR", detail: err?.message || "Request failed" };
  } finally {
    clearTimeout(timer);
  }
}

async function fetchHealthWithWakeRetry(maxWaitMs = 60000) {
  const start = Date.now();
  let lastErr = null;
  while (Date.now() - start < maxWaitMs) {
    const elapsedS = Math.round((Date.now() - start) / 1000);
    setStatusStrip("waking", `Waking server (${elapsedS}s / 60s)`, "Render free-tier cold start or initial health check...");
    try {
      return await fetchJsonStrict("/api/health", 12000);
    } catch (err) {
      lastErr = err;
      const retryable = err.status === "TIMEOUT" || err.status === "NETWORK_ERROR" || Number(err.status) >= 500;
      if (!retryable) throw err;
      const remainMs = maxWaitMs - (Date.now() - start);
      if (remainMs <= 0) break;
      await new Promise((r) => setTimeout(r, Math.min(3500, remainMs)));
    }
  }
  throw lastErr || { url: "/api/health", status: "TIMEOUT", detail: "Timed out after 60s" };
}

async function boot() {
  try {
    const health = await fetchHealthWithWakeRetry(60000);
    store.health = health;
    const dashLink = $("#dashboard-link");
    if (dashLink && health.dashboard_url) {
      dashLink.href = health.dashboard_url;
      dashLink.hidden = false;
    }

    const [preds, metrics, umap, clusters, attr] = await Promise.all([
      fetchJsonStrict("/api/predictions?limit=1000"),
      fetchJsonStrict("/api/metrics"),
      fetchJsonStrict("/api/umap"),
      fetchJsonStrict("/api/clusters").catch(() => ({ clusters: [] })),
      fetchJsonStrict("/api/media/attribution").catch(() => ({ items: [] })),
    ]);

    store.bundled = {
      audioOgg: new Set(),
      audioMp3: new Set(),
      spectrogram: new Set(),
      image: new Set(),
      crop: new Set(),
    };
    (attr.items || []).forEach((it) => {
      const oid = String(it.obs_id || "");
      const bp = String(it.bundle_path || "").toLowerCase();
      if (!oid) return;
      if (it.media_kind === "audio" && bp.endsWith(".mp3")) store.bundled.audioMp3.add(oid);
      else if (it.media_kind === "audio") store.bundled.audioOgg.add(oid);
      else if (it.media_kind === "spectrogram") store.bundled.spectrogram.add(oid);
      else if (it.media_kind === "image") store.bundled.image.add(oid);
      else if (it.media_kind === "crop") store.bundled.crop.add(oid);
    });

    const rawItems = Array.isArray(preds) ? preds : (preds.items || []);
    store.records = rawItems.map(adaptV2Record);
    store.metrics = {
      ...metrics,
      unknown_recall_novel_or_ambiguous: metrics.unknown_recall_novel_or_ambiguous ?? metrics.unknown_recall,
    };
    store.umap = (Array.isArray(umap) ? umap : []).map(adaptV2Point);
    store.clusters = clusters.clusters || [];

    setStatusStrip(
      health.status === "ok" ? "ok" : "waking",
      `API ${String(health.status || "ok").toUpperCase()}`,
      `commit ${health.git_commit || "unknown"} · ${health.record_count ?? store.records.length} records`
    );
    renderAll();
  } catch (err) {
    const failUrl = err?.url || "/api/health";
    const failStatus = err?.status ?? "ERROR";
    const failDetail = err?.detail || String(err || "Unknown error");
    setStatusStrip("err", `API Error (${failStatus})`, `Failed URL: ${failUrl}`);
    $("#overview").innerHTML = `
      <div class="empty">
        <h2>API request failed</h2>
        <p><strong>Failing URL:</strong> <code>${esc(failUrl)}</code></p>
        <p><strong>Status:</strong> <code>${esc(failStatus)}</code> (${esc(failDetail)})</p>
        <p class="muted">If running on Render free tier, reload after ~60s once cold-start finishes.</p>
      </div>`;
  }
}

document.addEventListener("click", async (event) => {
  if (event.target.closest("audio")) return;
  const tab = event.target.closest("[data-tab]");
  if (tab) showTab(tab.dataset.tab);
  const filter = event.target.closest("[data-filter]");
  if (filter) {
    store.filter = filter.dataset.filter;
    renderSpecies();
  }
  const obs = event.target.closest("[data-obs]");
  if (obs) {
    const rec = store.records.find((r) => r.obs_id === obs.dataset.obs);
    if (rec) openDrawer(rec);
  }
  if (event.target.id === "close-drawer") $("#drawer").hidden = true;
  const speakBtn = event.target.closest("[data-speak]");
  if (speakBtn) speak(speakBtn.dataset.speak);
  const whatif = event.target.closest("[data-whatif]");
  if (whatif) {
    const whatifUrl = `/api/whatif/${whatif.dataset.whatif}?drop=${whatif.dataset.drop}`;
    const noteEl = $("#whatif-note");
    try {
      const data = await fetchJsonStrict(whatifUrl);
      if (noteEl) noteEl.textContent = `${data.note} New state: ${data.state}${data.species ? " / " + data.species : ""}.`;
    } catch (err) {
      if (noteEl) noteEl.textContent = `What-if failed (${err.url} · HTTP ${err.status}).`;
    }
  }
});

boot();
