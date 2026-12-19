const stateColors = {
  KNOWN: "#7dce82",
  NOVEL: "#e8c872",
  NOISE: "#8aa0b8",
  AMBIGUOUS: "#e39a6a",
};

const store = { records: [], metrics: {}, umap: [], filter: "ALL" };

function $(sel) { return document.querySelector(sel); }
function $all(sel) { return [...document.querySelectorAll(sel)]; }

function showTab(name) {
  $all(".tab").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === name));
  $all(".panel").forEach((panel) => panel.classList.toggle("active", panel.id === name));
}

function badge(state) {
  return `<span class="badge ${state}">${state}</span>`;
}

function mediaUrl(kind, file) {
  if (!file) return "";
  if (kind === "spectrogram") return `/media/spectrogram/${file.split("/").pop()}`;
  return `/media/${kind}/${file}`;
}

function openDrawer(rec) {
  const drawer = $("#drawer");
  const audio = rec.audio?.file ? `<audio controls src="${mediaUrl("audio", rec.audio.file)}"></audio>` : "";
  const spec = rec.audio?.spectrogram ? `<img class="spec" src="${mediaUrl("spectrogram", rec.audio.spectrogram)}" alt="Mel spectrogram" />` : "";
  const image = rec.image?.file ? `<img src="${mediaUrl("image", rec.image.file)}" alt="Camera trap frame" />` : "";
  $("#drawer-body").innerHTML = `
    <p class="eyebrow">${rec.obs_id} · ${rec.site}</p>
    <h2>${rec.fusion.species || rec.fusion.state}</h2>
    <p>${badge(rec.fusion.state)} · confidence ${Number(rec.fusion.confidence).toFixed(2)}</p>
    <p>${rec.explanation}</p>
    ${image}${spec}${audio}
    <p class="muted">Habitat ${rec.habitat.habitat} · LST ${rec.habitat.lst_c} C · NDVI ${rec.habitat.ndvi}</p>
    <p class="muted">${rec.habitat.note}</p>
    <div class="row">
      <button class="speak" data-speak="${rec.obs_id}">Speak explanation</button>
      <button class="drop" data-whatif="${rec.obs_id}" data-drop="audio">Drop audio</button>
      <button class="drop" data-whatif="${rec.obs_id}" data-drop="image">Drop image</button>
    </div>
    <p id="whatif-note" class="muted"></p>
  `;
  drawer.hidden = false;
}

async function speak(obsId) {
  const res = await fetch("/api/speak", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ obs_id: obsId }),
  });
  const data = await res.json();
  if (data.mode === "elevenlabs" && data.url) {
    new Audio(data.url).play();
    return;
  }
  const utter = new SpeechSynthesisUtterance(data.text || "");
  speechSynthesis.cancel();
  speechSynthesis.speak(utter);
}

function renderOverview() {
  const counts = { KNOWN: 0, NOVEL: 0, NOISE: 0, AMBIGUOUS: 0 };
  store.records.forEach((r) => { counts[r.fusion.state] = (counts[r.fusion.state] || 0) + 1; });
  const species = new Set(store.records.filter((r) => r.fusion.state === "KNOWN").map((r) => r.fusion.species));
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
          <p>Known top-1 accuracy: <strong>${fmt(m.candidate_accuracy)}</strong> · named-and-accepted accuracy: <strong>${fmt(m.known_accuracy)}</strong></p>
          <p>Candidate macro-F1: <strong>${fmt(m.candidate_macro_f1)}</strong> · accepted macro-F1: <strong>${fmt(m.known_macro_f1)}</strong></p>
          <p>Open-set AUROC: <strong>${fmt(m.openset_auroc)}</strong> · unknown recall: <strong>${fmt(m.unknown_recall_novel_or_ambiguous)}</strong></p>
          <p>Noise F1: <strong>${fmt(m.noise_f1)}</strong> · known species named: <strong>${species.size}</strong></p>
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
            <tr data-obs="${r.obs_id}">
              <td>${r.obs_id}<div class="muted">${r.site}</div></td>
              <td>${badge(r.fusion.state)}</td>
              <td>${r.fusion.species || "—"}</td>
              <td>${Number(r.fusion.confidence).toFixed(2)}</td>
              <td>${Number(r.fusion.plausibility).toFixed(2)}</td>
              <td>${r.explanation}</td>
            </tr>`).join("")}
        </tbody>
      </table>
    </div>
  `;
}

function renderAcoustic() {
  const rows = diverse(store.records.filter((r) => r.audio?.spectrogram), (r) => r.fusion.state, 24);
  $("#acoustic").innerHTML = `
    <p class="eyebrow">Bioacoustics</p>
    <h2>Echoes, noise, and overlapping calls</h2>
    <div class="gallery">
      ${rows.map((r) => `
        <article class="tile" data-obs="${r.obs_id}">
          ${r.audio.spectrogram ? `<img src="${mediaUrl("spectrogram", r.audio.spectrogram)}" alt="Spectrogram for ${r.obs_id}" />` : ""}
          <p>${badge(r.fusion.state)} ${r.obs_id}</p>
          <p class="muted">noise ratio ${Number(r.audio.noise_ratio).toFixed(2)} · overlap ${r.audio.overlap_count}</p>
        </article>`).join("")}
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

function renderCamera() {
  const rows = diverse(store.records.filter((r) => r.image), (r) => r.fusion.species || r.true_species || r.fusion.state, 24);
  $("#camera").innerHTML = `
    <p class="eyebrow">Camera traps</p>
    <h2>Frames that survived blur, night, and empty triggers</h2>
    <div class="gallery">
      ${rows.map((r) => `
        <article class="tile" data-obs="${r.obs_id}">
          <img src="${mediaUrl("image", r.image.file)}" alt="Camera trap ${r.obs_id}" />
          <p>${badge(r.fusion.state)} ${r.fusion.species || r.fusion.candidate || "review"}</p>
          <p class="muted">quality ${Number(r.image.quality).toFixed(2)}</p>
        </article>`).join("")}
    </div>
  `;
}

function renderClusters() {
  $("#clusters").innerHTML = `
    <div class="grid-2">
      <div>
        <p class="eyebrow">Discovery</p>
        <h2>Unnamed groves</h2>
        <p class="muted">Novel and ambiguous observations are clustered. A grove tied to one recorder is flagged as a possible artefact.</p>
        <canvas id="scatter" class="scatter" width="800" height="420"></canvas>
      </div>
      <aside class="card">
        <img src="/static/theme/shola-ruins.jpg" alt="Misty shola ruins" />
        <h3>What a cluster is not</h3>
        <p>A cluster is a recurring pattern, not a newly named species. Scientists still have to inspect the audio and frames.</p>
        <div id="cluster-notes"></div>
      </aside>
    </div>
  `;
  drawScatter();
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
    ? notes.map((p) => `<p class="muted">${p.obs_id} sits in an artefact-flagged cluster.</p>`).join("")
    : `<p class="muted">No artefact-dominated cluster is flagged in this run.</p>`;
}

function heatColor(lst) {
  const t = Math.max(0, Math.min(1, (lst - 12) / 20));
  const r = Math.round(80 + t * 150);
  const g = Math.round(170 - t * 80);
  const b = Math.round(90 - t * 40);
  return `rgb(${r},${g},${b})`;
}

function renderEcology() {
  const sites = {};
  store.records.forEach((r) => {
    sites[r.site] = r.habitat;
  });
  const anomalies = store.records.filter((r) => r.eco_anomaly >= 0.6).slice(0, 8);
  $("#ecology").innerHTML = `
    <p class="eyebrow">Habitat context</p>
    <h2>Heat and canopy, not animal sightings from space</h2>
    <p class="muted">Land-surface temperature and NDVI tell us whether a species claim fits the site. A 100 m to 1 km thermal pixel cannot see an elephant under the canopy.</p>
    <div class="habitat-map">
      ${Object.entries(sites).map(([site, h]) => `
        <article class="heat" style="background:${heatColor(h.lst_c)}">
          <div>${site}</div>
          <div>LST ${h.lst_c} C</div>
          <div>NDVI ${h.ndvi}</div>
          <div>${h.habitat}</div>
        </article>`).join("")}
    </div>
    <article class="card" style="margin-top:1rem">
      <h3>Ecological anomalies</h3>
      ${anomalies.length ? anomalies.map((r) => `<p>${r.obs_id}: ${r.explanation}</p>`).join("") : `<p class="muted">No confident but implausible calls in this slice.</p>`}
    </article>
  `;
}

function renderPriority() {
  const rows = [...store.records].sort((a, b) => b.priority - a.priority).slice(0, 20);
  $("#priority").innerHTML = `
    <p class="eyebrow">Investigation queue</p>
    <h2>What a scientist should open first</h2>
    <div class="priority-list">
      ${rows.map((r, i) => `
        <article class="obs" data-obs="${r.obs_id}">
          <p class="eyebrow">Trail ${String(i + 1).padStart(2, "0")} · score ${Number(r.priority).toFixed(3)}</p>
          <h3>${r.fusion.state}${r.fusion.species ? " · " + r.fusion.species : ""}</h3>
          <p>${r.explanation}</p>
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

async function boot() {
  try {
    const [preds, metrics, umap] = await Promise.all([
      fetch("/api/predictions").then((r) => r.json()),
      fetch("/api/metrics").then((r) => r.json()),
      fetch("/api/umap").then((r) => r.json()),
    ]);
    store.records = preds;
    store.metrics = metrics;
    store.umap = umap;
    renderAll();
  } catch (err) {
    $("#overview").innerHTML = `<div class="empty"><h2>The clearing is still quiet</h2><p>Run the pipeline, then refresh this page.</p></div>`;
  }
}

document.addEventListener("click", async (event) => {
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
    const res = await fetch(`/api/whatif/${whatif.dataset.whatif}?drop=${whatif.dataset.drop}`);
    const data = await res.json();
    $("#whatif-note").textContent = `${data.note} New state: ${data.state}${data.species ? " / " + data.species : ""}.`;
  }
});

boot();
