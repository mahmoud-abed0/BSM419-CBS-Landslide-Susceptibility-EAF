// Landslide DSS front end: Leaflet map + calls to the Flask API.
let META = null, current = null, overlay = null, marker = null;

const fmt = (v, d = 2) => (v === null || v === undefined || isNaN(v)) ? '–' : Number(v).toFixed(d);
const pct = p => `${(p * 100).toFixed(1)}%`;
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

async function api(url, opts) {
  const r = await fetch(url, opts);
  if (r.status === 401) { location.href = '/login'; return null; }
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || r.statusText);
  return body;
}

// ── Map ──────────────────────────────────────────────────────────────────────
const map = L.map('map', {zoomControl: true}).setView([37.8, 37.7], 10);
const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 18, attribution: '© OpenStreetMap contributors'}).addTo(map);
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom: 18, attribution: 'Imagery © Esri'});
const layers = L.control.layers({'Streets': osm, 'Satellite': sat}, {}, {position: 'topleft'}).addTo(map);

let AOI_BOUNDS = null;
document.getElementById('btn-town').onclick = () => AOI_BOUNDS && map.fitBounds(AOI_BOUNDS);
document.getElementById('opacity').oninput = e => overlay && overlay.setOpacity(+e.target.value);

// ── Tabs ─────────────────────────────────────────────────────────────────────
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('active', x === b));
  document.querySelectorAll('.tab').forEach(t => t.hidden = t.id !== 'tab-' + b.dataset.tab);
});

// ── Load metadata, overlay, statistics ──────────────────────────────────────
async function init() {
  META = await api('/api/meta');
  if (!META) return;
  const [lon0, lat0, lon1, lat1] = META.aoi;
  AOI_BOUNDS = [[lat0, lon0], [lat1, lon1]];
  map.fitBounds(AOI_BOUNDS);
  fetch('/static/faults_turkiye.geojson').then(r => r.json()).then(g => {
    const f = L.geoJSON(g, {style: {color: '#b30000', weight: 2}, interactive: false}).addTo(map);
    layers.addOverlay(f, 'Active faults (GEM)');
  }).catch(() => {});
  L.rectangle([[lat0, lon0], [lat1, lon1]], {color: '#0b6e99', weight: 2, fill: false, dashArray: '6 4'})
    .addTo(map).bindTooltip('Study area');
  document.getElementById('model-badge').textContent = META.model.name ? `Model: ${META.model.name}` : 'model not trained';
  document.getElementById('about-event').textContent = `Study area: ${META.study_area}. Reference event: ${META.event}.`;

  const s = META.susceptibility;
  if (s) {
    overlay = L.imageOverlay('/static/data/susceptibility_overlay.png?v=' + Date.now(), s.bounds,
      {opacity: +document.getElementById('opacity').value, interactive: false}).addTo(map);
    layers.addOverlay(overlay, 'Landslide susceptibility');
    map.fitBounds(s.bounds);
    document.getElementById('legend').innerHTML = '<b>Landslide susceptibility</b>' +
      s.classes.map((c, i) => `<div><i style="background:${s.colors[i]}"></i>${esc(c)}</div>`).join('');
    const maxPct = Math.max(...s.stats.map(x => x.area_pct));
    document.getElementById('class-bars').innerHTML = s.stats.map((x, i) => `
      <div class="bar-row"><span>${esc(x.class)}</span>
        <div class="bar" style="width:${Math.max(2, 100 * x.area_pct / maxPct)}%;background:${s.colors[i]}"></div>
        <span class="num">${fmt(x.area_km2, 1)} km² · ${fmt(x.area_pct, 1)}%</span></div>`).join('');
    const hv = s.stats[3].area_pct + s.stats[4].area_pct;
    document.getElementById('stats-note').textContent =
      `Total mapped area ${fmt(s.total_area_km2, 1)} km². High + Very High: ${fmt(hv, 1)}%.`;
    if (s.stats[0].frequency_ratio !== undefined) {
      document.getElementById('fr-table').innerHTML = '<tr><th>Class</th><th class="num">Area %</th><th class="num">Landslide pts %</th><th class="num">FR</th></tr>' +
        s.stats.map(x => `<tr><td>${esc(x.class)}</td><td class="num">${fmt(x.area_pct, 1)}</td><td class="num">${fmt(x.event_points_pct, 1)}</td><td class="num">${fmt(x.frequency_ratio, 2)}</td></tr>`).join('');
    }
  } else {
    document.getElementById('legend').textContent = 'No susceptibility map yet – run src/susceptibility_map.py';
  }

  const lc = document.getElementById('landcover');
  lc.innerHTML = Object.entries(META.landcover_classes).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join('');

  document.getElementById('sources-table').innerHTML = META.features.map(f => {
    const i = META.feature_info[f];
    return `<tr><td><b>${esc(f)}</b><br><span class="muted small">${esc(i.description)}</span></td><td>${esc(i.source)}</td></tr>`;
  }).join('');

  loadMetrics();
}

async function loadMetrics() {
  let m;
  try { m = await api('/api/metrics'); } catch { return; }
  if (!m) return;
  const cols = ['Accuracy', 'F1', 'AUC', 'Kappa'];
  let html = `<tr><th>Model</th><th>Round</th>${cols.map(c => `<th class="num">${c}</th>`).join('')}</tr>`;
  for (const name of Object.keys(m.round2)) {
    for (const [r, label] of [['round1', 'Default'], ['round2', 'PSO']]) {
      const best = r === 'round2' && name === m.best;
      html += `<tr class="${best ? 'best' : ''}"><td>${r === 'round1' ? esc(name) : (best ? '★ selected' : '')}</td><td>${label}</td>` +
        cols.map(c => `<td class="num">${fmt(m[r][name][c], 3)}</td>`).join('') + '</tr>';
    }
  }
  document.getElementById('metrics-table').innerHTML = html;
  const imp = m.importance.slice(0, 8), top = Math.max(...imp.map(x => x.importance), 1e-9);
  document.getElementById('importance').innerHTML = imp.map(x =>
    `<div class="imp-row"><span>${esc(x.factor)}</span><div class="imp-bar" style="width:${Math.max(1, 100 * x.importance / top)}%"></div></div>`).join('');
}

// ── Point analysis ──────────────────────────────────────────────────────────
map.on('click', async e => {
  const {lat, lng} = e.latlng;
  if (marker) marker.remove();
  marker = L.circleMarker([lat, lng], {radius: 7, color: '#12263a', weight: 2, fillColor: '#fff', fillOpacity: 1}).addTo(map);
  document.querySelector('[data-tab=point]').click();
  try {
    current = await api(`/api/point?lat=${lat}&lon=${lng}`);
  } catch (err) {
    current = null;
    document.getElementById('point-result').hidden = true;
    const h = document.getElementById('point-hint');
    h.hidden = false; h.textContent = err.message;
    return;
  }
  if (!current) return;
  document.getElementById('point-hint').hidden = true;
  document.getElementById('point-result').hidden = false;
  document.getElementById('point-coords').textContent = `${lat.toFixed(5)}° N, ${lng.toFixed(5)}° E`;
  showClass(document.getElementById('point-class'), current.class);
  document.getElementById('point-prob').textContent = pct(current.probability);
  document.getElementById('gauge-fill').style.left = `calc(${current.probability * 100}% - 2px)`;
  marker.bindTooltip(`${current.class.name} · ${pct(current.probability)}`).openTooltip();

  document.getElementById('factor-table').innerHTML = META.features.map(f => {
    const i = META.feature_info[f];
    let v = current.factors[f];
    v = f === 'landcover' ? (META.landcover_classes[Math.round(v)] || v) : fmt(v, Math.abs(v) < 10 ? 3 : 1);
    return `<tr><td>${esc(f)} <span class="muted small">${esc(i.unit)}</span></td><td class="num">${esc(v)}</td></tr>`;
  }).join('');

  document.getElementById('rain').value = 100;
  document.getElementById('pga').value = 100;
  const lc = document.getElementById('landcover');
  const code = String(Math.round(current.factors.landcover));
  if (![...lc.options].some(o => o.value === code)) lc.add(new Option(`Class ${code}`, code));
  lc.value = code;
  runScenario();
});

function showClass(el, c) {
  el.textContent = c.name;
  el.style.background = c.color;
  el.style.color = c.index >= 5 ? '#fff' : '#12263a';
}

let timer = null;
function runScenario() {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    if (!current) return;
    const mult = +document.getElementById('rain').value / 100;
    const pmult = +document.getElementById('pga').value / 100;
    document.getElementById('rain-label').textContent = `${Math.round(mult * 100)}% (${fmt(current.factors.rainfall * mult, 0)} mm/yr)`;
    document.getElementById('pga-label').textContent = `${Math.round(pmult * 100)}% (${fmt(current.factors.pga * pmult, 1)} %g)`;
    const factors = {...current.factors, rainfall: current.factors.rainfall * mult, pga: current.factors.pga * pmult,
                     landcover: +document.getElementById('landcover').value};
    try {
      const r = await api('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                          body: JSON.stringify({factors})});
      document.getElementById('scenario-prob').textContent = pct(r.probability);
      const d = r.probability - current.probability;
      document.getElementById('scenario-class').textContent =
        `→ ${r.class.name} (${d >= 0 ? '+' : ''}${(d * 100).toFixed(1)} pts)`;
    } catch (err) {
      document.getElementById('scenario-prob').textContent = err.message;
    }
  }, 150);
}
document.getElementById('rain').oninput = runScenario;
document.getElementById('pga').oninput = runScenario;
document.getElementById('landcover').onchange = runScenario;

init();
