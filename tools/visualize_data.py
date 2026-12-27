#!/usr/bin/env python3
"""Self-contained offline Web Data Atlas generator & optional local server (Phase 1-C).

Generates a single serverless HTML containing all 4 interactive views:
  1. Asset Gallery & Reverse-Reference DAG (--impact highlight)
  2. Game Data, Campaign Frontline Graph, AI Curves/AffectDrive & 2D Sprite Preview
  3. Audio Audition (<audio>), Waveform/Zero-Crossing Zoom, LUFS/3-Band & .scd Viewer
  4. EN/KR Localization, Diagnostics, Telemetry & 3x4 TemporalFilmstrip Viewer
"""
import argparse
import functools
import http.server
import json
import os
import sys

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ubuntunux-engine Data Atlas</title>
<style>
  :root {
    --bg: #0f131a; --panel: #171d27; --border: #283244; --text: #e6ecf5;
    --muted: #8ea0b8; --accent: #f2b834; --ok: #42c680; --warn: #f59e0b; --err: #ef4444; --blue: #4a9cf5;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; align-items: center; justify-content: space-between; padding: 14px 20px; background: #121721; border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10; }
  header h1 { margin: 0; font-size: 16px; color: var(--accent); letter-spacing: 0.4px; }
  nav { display: flex; gap: 8px; flex-wrap: wrap; }
  nav button { background: var(--panel); color: var(--text); border: 1px solid var(--border); padding: 7px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px; }
  nav button.active { background: var(--accent); color: #141820; border-color: var(--accent); }
  main { padding: 18px 20px; max-width: 1480px; margin: 0 auto; }
  .view { display: none; } .view.active { display: block; }
  .grid { display: grid; gap: 14px; } .g2 { grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
  .card h2 { margin: 0 0 10px; font-size: 14px; color: var(--accent); }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 11px; margin-right: 4px; background: #222c3c; color: var(--muted); }
  .badge.ok { color: var(--ok); } .badge.warn { color: var(--warn); } .badge.err { color: var(--err); } .badge.gold { color: var(--accent); }
  input[type=text] { background: #10151e; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; width: 100%; max-width: 340px; margin-bottom: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  tr.clickable { cursor: pointer; } tr.clickable:hover { background: #1f2735; }
  .kpi { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
  .kpi .pill { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; min-width: 130px; }
  .kpi .val { font-size: 20px; font-weight: 700; color: var(--accent); } .kpi .lbl { font-size: 11px; color: var(--muted); }
  pre { background: #0c1016; border: 1px solid var(--border); border-radius: 6px; padding: 10px; overflow: auto; max-height: 240px; font-size: 11px; color: #b7c8e0; }
  canvas, svg { max-width: 100%; background: #0c1016; border: 1px solid var(--border); border-radius: 6px; }
  img.sheet { max-width: 100%; border: 1px solid var(--border); border-radius: 6px; }
</style>
</head>
<body>
<header>
  <h1>ubuntunux-engine · Data Atlas</h1>
  <nav>
    <button data-tab="assets" class="active">1. Assets & DAG</button>
    <button data-tab="gamedata">2. Game Data & Campaign</button>
    <button data-tab="audio">3. Audio Audition</button>
    <button data-tab="qa">4. L10n · Diagnostics · Filmstrip</button>
  </nav>
</header>
<main>
  <section id="tab-assets" class="view active">
    <div class="kpi" id="asset-kpis"></div>
    <input type="text" id="asset-filter" placeholder="Filter logical path or tag..." />
    <div class="grid g2">
      <div class="card"><h2>Asset Manifest Gallery</h2><div style="max-height:460px;overflow:auto"><table id="asset-table"><thead><tr><th>Path</th><th>Kind</th><th>Size</th><th>VRAM</th><th>Tags</th></tr></thead><tbody></tbody></table></div></div>
      <div class="card"><h2>Reverse-Reference DAG (--impact)</h2><p style="font-size:12px;color:var(--muted)" id="impact-label">Click any asset row to highlight direct & transitive dependents.</p><svg id="dag-svg" width="640" height="380" viewBox="0 0 640 380"></svg></div>
    </div>
  </section>

  <section id="tab-gamedata" class="view">
    <div class="grid g2">
      <div class="card"><h2>Campaign Frontline Node Graph</h2><svg id="campaign-svg" width="640" height="340" viewBox="0 0 640 340"></svg></div>
      <div class="card"><h2>Key NPCs & Boss Rewards</h2><div id="npc-reward-panel"></div></div>
    </div>
    <div class="grid g2" style="margin-top:14px">
      <div class="card"><h2>Weapons & Archetypes</h2><div id="combat-table"></div></div>
      <div class="card"><h2>AI AffectDrive Radar & 2D Sprite Preview</h2><canvas id="radar-canvas" width="320" height="220"></canvas><div id="sprite-preview" style="margin-top:10px"></div></div>
    </div>
  </section>

  <section id="tab-audio" class="view">
    <div id="audio-panels" class="grid g2"></div>
  </section>

  <section id="tab-qa" class="view">
    <div class="grid g2">
      <div class="card"><h2>EN / KR Localization Table</h2><div style="max-height:360px;overflow:auto"><table id="l10n-table"><thead><tr><th>Key</th><th>EN</th><th>KR</th></tr></thead><tbody></tbody></table></div></div>
      <div class="card"><h2>Diagnostics & Tension Wave</h2><div id="diag-list"></div><canvas id="tension-canvas" width="540" height="170" style="margin-top:10px"></canvas></div>
    </div>
    <div class="card" style="margin-top:14px"><h2>TemporalFilmstrip (3x4 Contact Sheet & BBox Telemetry)</h2><div id="filmstrip-panel"></div></div>
  </section>
</main>
<script>
const ATLAS = __ATLAS_BUNDLE_JSON__;
document.querySelectorAll('nav button').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  };
});

// 1. Assets & DAG
const entries = Object.values((ATLAS.manifest && ATLAS.manifest.entries) || {});
const rev = {};
entries.forEach(e => (e.dependencies || []).forEach(d => { (rev[d] = rev[d] || []).push(e.logical_path); }));
const totalSize = entries.reduce((a,e)=>a+(e.size_bytes||0),0);
const totalVram = entries.reduce((a,e)=>a+((e.metrics&&e.metrics.vram_bytes)||0),0);
const brokenCount = (ATLAS.broken_references || []).length;
document.getElementById('asset-kpis').innerHTML = [
  ['Entries', entries.length],
  ['Total Disk', (totalSize/1024).toFixed(1)+' KB'],
  ['Total VRAM', (totalVram/1024).toFixed(1)+' KB'],
  ['Broken Refs', brokenCount]
].map(([l,v])=>`<div class="pill"><div class="val" style="color:${l==='Broken Refs'&&v>0?'var(--err)':'var(--accent)'}">${v}</div><div class="lbl">${l}</div></div>`).join('');

function computeImpact(target) {
  const direct = new Set(rev[target] || []);
  const trans = new Set();
  const q = [...direct];
  const seen = new Set([target, ...direct]);
  while (q.length) {
    const cur = q.shift();
    (rev[cur] || []).forEach(p => { if (!seen.has(p)) { seen.add(p); trans.add(p); q.push(p); } });
  }
  return { target, direct, trans };
}

function renderDag(selected) {
  const svg = document.getElementById('dag-svg');
  const imp = selected ? computeImpact(selected) : { target: null, direct: new Set(), trans: new Set() };
  if (selected) document.getElementById('impact-label').textContent = `Impact for ${selected}: ${imp.direct.size} direct, ${imp.trans.size} transitive.`;
  const show = entries.slice(0, 18);
  const pos = {};
  show.forEach((e, i) => {
    const col = i % 3, row = Math.floor(i / 3);
    pos[e.logical_path] = [105 + col * 210, 42 + row * 56];
  });
  let html = '';
  show.forEach(e => {
    const [x1,y1] = pos[e.logical_path];
    (e.dependencies || []).forEach(d => {
      if (!pos[d]) return;
      const [x2,y2] = pos[d];
      const hi = selected && (d === selected || imp.direct.has(d) || e.logical_path === selected);
      html += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${hi?'#f2b834':'#2f3c52'}" stroke-width="${hi?2.2:1}" />`;
    });
  });
  show.forEach(e => {
    const [x,y] = pos[e.logical_path];
    const fill = e.logical_path === imp.target ? '#f2b834' : imp.direct.has(e.logical_path) ? '#f59e0b' : imp.trans.has(e.logical_path) ? '#4a9cf5' : '#1f2937';
    const tc = e.logical_path === imp.target ? '#111' : '#e6ecf5';
    const label = e.logical_path.split('/').pop().slice(0,22);
    html += `<g style="cursor:pointer" onclick="renderDag('${e.logical_path}')"><rect x="${x-88}" y="${y-16}" width="176" height="32" rx="6" fill="${fill}" stroke="#394963"/><text x="${x}" y="${y+4}" text-anchor="middle" font-size="10" fill="${tc}">${label}</text></g>`;
  });
  svg.innerHTML = html;
}

function renderAssetTable(filter) {
  const tbody = document.querySelector('#asset-table tbody');
  const q = (filter || '').toLowerCase();
  tbody.innerHTML = entries.filter(e => !q || e.logical_path.toLowerCase().includes(q) || (e.tags||[]).join(',').toLowerCase().includes(q))
    .map(e => `<tr class="clickable" onclick="renderDag('${e.logical_path}')"><td>${e.logical_path}</td><td><span class="badge">${e.kind}</span></td><td>${e.size_bytes}B</td><td>${(e.metrics&&e.metrics.vram_bytes)||0}B</td><td>${(e.tags||[]).slice(0,3).map(t=>`<span class="badge">${t}</span>`).join('')}</td></tr>`).join('');
}
document.getElementById('asset-filter').oninput = e => renderAssetTable(e.target.value);
renderAssetTable(''); renderDag(entries.length ? entries[0].logical_path : null);

// 2. Game Data & Campaign
const cat = ATLAS.catalog || {};
const regs = Object.values(cat.regions || {});
const cSvg = document.getElementById('campaign-svg');
if (regs.length) {
  const byId = Object.fromEntries(regs.map(r => [r.id, r]));
  const color = c => c==='allied'?'#42c680':c==='crater_core'?'#ef4444':c==='contested'?'#f2b834':'#7c4dff';
  let h = '';
  regs.forEach(r => (r.adjacent_regions||[]).forEach(n => {
    const t = byId[n]; if (!t || r.id > n) return;
    h += `<line x1="${r.map_pos_norm[0]*560+40}" y1="${r.map_pos_norm[1]*260+40}" x2="${t.map_pos_norm[0]*560+40}" y2="${t.map_pos_norm[1]*260+40}" stroke="#4b5c78" stroke-width="2.5"/>`;
  }));
  regs.forEach(r => {
    const cx = r.map_pos_norm[0]*560+40, cy = r.map_pos_norm[1]*260+40;
    h += `<circle cx="${cx}" cy="${cy}" r="22" fill="${color(r.initial_control)}" stroke="#0f131a" stroke-width="3"/>`;
    h += `<text x="${cx}" y="${cy+36}" text-anchor="middle" font-size="11" fill="#e6ecf5">${r.id}</text>`;
  });
  cSvg.innerHTML = h;
}
document.getElementById('npc-reward-panel').innerHTML =
  '<h3>Key NPCs</h3>' + Object.values(cat.key_npcs||{}).map(n => `<div style="margin-bottom:6px"><span class="badge gold">${n.id}</span> home: <b>${n.home_region_id}</b> · death turn: <b>${n.death_turn_threshold}</b></div>`).join('') +
  '<h3 style="margin-top:12px">Boss Rewards</h3>' + Object.values(cat.boss_rewards||{}).map(r => `<div style="margin-bottom:6px"><span class="badge ok">${r.id}</span> ${r.source_region_id} → <b>${r.weapon_id||r.kind}</b></div>`).join('');
document.getElementById('combat-table').innerHTML = '<table><thead><tr><th>Archetype</th><th>HP</th><th>Poise</th><th>Weapon</th></tr></thead><tbody>' +
  Object.values(cat.archetypes||{}).map(a => `<tr><td>${a.id}</td><td>${a.stats.max_hp}</td><td>${a.stats.max_poise}</td><td><span class="badge ${a.weapon_id==='golden_hammer'?'err':'gold'}">${a.weapon_id}</span></td></tr>`).join('') + '</tbody></table>';

// AffectDrive radar preview
const rc = document.getElementById('radar-canvas').getContext('2d');
const drives = [['Surv',0.82],['Safe',0.6],['Warm',0.45],['Bond',0.7],['Care',0.65],['Mast',0.9],['Rest',0.5],['Dist',0.35]];
rc.translate(160,110);
rc.strokeStyle='#2f3c52'; rc.beginPath(); rc.arc(0,0,75,0,Math.PI*2); rc.stroke();
rc.beginPath();
drives.forEach(([lbl,v],i)=>{
  const a = (i/drives.length)*Math.PI*2 - Math.PI/2;
  const x = Math.cos(a)*75*v, y = Math.sin(a)*75*v;
  if(i===0) rc.moveTo(x,y); else rc.lineTo(x,y);
  rc.fillStyle='#8ea0b8'; rc.font='10px sans-serif';
  rc.fillText(lbl, Math.cos(a)*88-12, Math.sin(a)*88+4);
});
rc.closePath(); rc.fillStyle='rgba(242,184,52,0.28)'; rc.fill(); rc.strokeStyle='#f2b834'; rc.stroke();

if ((ATLAS.sprites||[]).length) {
  document.getElementById('sprite-preview').innerHTML = ATLAS.sprites.map(s => `<div><div class="badge">${s.name}</div><br/><img class="sheet" src="data:image/png;base64,${s.png_base64}" /></div>`).join('');
}

// 3. Audio Audition
const ap = document.getElementById('audio-panels');
if (!(ATLAS.audio_banks||[]).length) {
  ap.innerHTML = '<div class="card"><p style="color:var(--muted)">No cooked .bank files found under assets/audio/.</p></div>';
} else {
  ap.innerHTML = ATLAS.audio_banks.map((b, idx) => {
    const a = b.after || {};
    const audioEl = b.audio_ogg_base64 ? `<audio controls src="data:audio/ogg;base64,${b.audio_ogg_base64}" style="width:100%;margin:8px 0"></audio>` : '';
    const scd = (b.scd_recipes||[]).map(r => `<details><summary>${r.file}</summary><pre>${r.source.replace(/</g,'&lt;')}</pre></details>`).join('');
    return `<div class="card"><h2>${b.bank_id}</h2>${audioEl}
      <div><span class="badge gold">LUFS: ${(a.integrated_lufs||0).toFixed(2)}</span><span class="badge ok">Peak: ${(a.true_peak_dbtp||0).toFixed(2)} dBTP</span><span class="badge">Crest: ${(a.crest_factor_db||0).toFixed(1)} dB</span><span class="badge">ZC Err: ${(a.loop_zero_crossing_error||0).toFixed(4)}</span></div>
      <div style="margin:6px 0;font-size:11px;color:var(--muted)">Low: ${((a.low_band_ratio||0)*100).toFixed(1)}% · Mid: ${((a.mid_band_ratio||0)*100).toFixed(1)}% · High: ${((a.high_band_ratio||0)*100).toFixed(1)}%</div>
      <canvas id="wf-${idx}" width="520" height="100"></canvas>${scd}</div>`;
  }).join('');
  ATLAS.audio_banks.forEach((b, idx) => {
    const cv = document.getElementById('wf-' + idx);
    if (!cv) return;
    const ctx = cv.getContext('2d');
    const peaks = b.waveform_peaks || [];
    ctx.fillStyle = '#0c1016'; ctx.fillRect(0,0,cv.width,cv.height);
    ctx.fillStyle = '#4a9cf5';
    peaks.forEach((p, i) => {
      const x = (i / Math.max(1, peaks.length)) * cv.width;
      const h = p * (cv.height - 8);
      ctx.fillRect(x, (cv.height - h) / 2, Math.max(1, cv.width / peaks.length - 1), h);
    });
  });
}

// 4. L10n, Diagnostics, Tension Wave & Filmstrip
const l10n = cat.localization || {};
document.querySelector('#l10n-table tbody').innerHTML = Object.entries(l10n).map(([k,v]) => `<tr><td><code>${k}</code></td><td>${v.en||''}</td><td>${v.kr||''}</td></tr>`).join('');
const allDiags = [...(ATLAS.diagnostics||[])];
(ATLAS.audio_banks||[]).forEach(b => ((b.after&&b.after.diagnostics)||[]).forEach(d => allDiags.push(d)));
document.getElementById('diag-list').innerHTML = allDiags.length ? allDiags.map(d => `<div><span class="badge ${d.severity==='error'?'err':'warn'}">${d.code}</span> ${d.message}</div>`).join('') : '<span class="badge ok">0 warnings / 0 errors</span>';

const tc = document.getElementById('tension-canvas').getContext('2d');
const fpData = ATLAS.fun_proxy || null;
const wave = (fpData && fpData.personas && fpData.personas[0] && fpData.personas[0].tension_wave && fpData.personas[0].tension_wave.length)
  ? fpData.personas[0].tension_wave : [0.2,0.35,0.6,0.85,0.4,0.55,0.92,0.45,0.75,1.0,0.6];
tc.strokeStyle='#f2b834'; tc.lineWidth=2.5; tc.beginPath();
wave.forEach((v,i)=>{ const x = 20 + i*(500/Math.max(1,wave.length-1)), y = 150 - Math.min(1,Math.max(0,v))*120; if(i===0)tc.moveTo(x,y); else tc.lineTo(x,y); });
tc.stroke();

if (ATLAS.sim_balance && ATLAS.sim_balance.routes) {
  const rows = ATLAS.sim_balance.routes.map(r => `<tr><td>${r.scenario_id}</td><td>${(r.win_rate*100).toFixed(1)}%</td><td>${r.avg_enemy_occupied.toFixed(2)}</td><td>${r.avg_surviving_npcs.toFixed(2)}</td><td>${r.avg_rewards.toFixed(2)}</td><td>${r.avg_final_boss_ttk_ticks.toFixed(1)}</td></tr>`).join('');
  document.getElementById('diag-list').innerHTML += `<h3 style="margin:10px 0 4px;font-size:12px;color:var(--accent)">Monte Carlo Route Balance (${ATLAS.sim_balance.total_runs} runs)</h3><table><thead><tr><th>Route</th><th>Win</th><th>Enemy Nodes</th><th>VIPs Alive</th><th>Rewards</th><th>Boss TTK</th></tr></thead><tbody>${rows}</tbody></table>`;
}
if (fpData && fpData.personas) {
  const prow = fpData.personas.map(p => `<span class="badge gold">${p.persona}: H=${(p.action_entropy_bits||0).toFixed(2)}b</span>`).join(' ');
  document.getElementById('diag-list').innerHTML += `<div style="margin-top:8px">${prow}</div>`;
}

const fp = document.getElementById('filmstrip-panel');
if (ATLAS.filmstrip && ATLAS.filmstrip.png_base64) {
  const m = ATLAS.filmstrip.meta || {};
  fp.innerHTML = `<div style="margin-bottom:8px"><span class="badge gold">${m.cols||4}x${m.rows||3}</span><span class="badge ok">AOV: ${m.aov_mode||'lit'}</span><span class="badge ok">VVL Err: ${m.validation_error_count||0}</span></div><img class="sheet" src="data:image/png;base64,${ATLAS.filmstrip.png_base64}" />`;
} else {
  fp.innerHTML = '<p style="color:var(--muted)">No filmstrip attached. Pass --filmstrip-png to engine_cli atlas.</p>';
}
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out-html", required=True)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    with open(args.bundle, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    html = HTML_TEMPLATE.replace("__ATLAS_BUNDLE_JSON__", json.dumps(bundle, ensure_ascii=False))
    os.makedirs(os.path.dirname(os.path.abspath(args.out_html)), exist_ok=True)
    with open(args.out_html, "w", encoding="utf-8") as f:
        f.write(html)

    if args.serve:
        serve_dir = os.path.dirname(os.path.abspath(args.out_html))
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=serve_dir)
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
            print(f"Serving Data Atlas at http://127.0.0.1:{args.port}/{os.path.basename(args.out_html)}", flush=True)
            httpd.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
