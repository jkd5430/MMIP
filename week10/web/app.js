// MMIP week 10 UI — three chatbots sharing one small chat helper. History lives in the browser and is sent
// with every turn, so the server stays stateless and multi-turn context is explicit.
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
// light markdown: the LLM sometimes answers with **bold** and # headings
const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/^#{1,4}\s*/gm, '');
let INFO = {};

document.querySelectorAll('.tab').forEach(b => b.onclick = () => {
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x === b));
  document.querySelectorAll('.pane').forEach(p => p.classList.toggle('active', p.id === 'pane-' + b.dataset.tab));
  if (b.dataset.tab === 'graph') loadGraph();
});

async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({ error: 'HTTP ' + r.status }));
  if (!r.ok || j.error) throw new Error(j.error || 'HTTP ' + r.status);
  return j;
}

function chat({ form, input, msgs, clear, send, render }) {
  const history = [];
  const add = (cls, html) => { const d = document.createElement('div'); d.className = 'msg ' + cls; d.innerHTML = html; msgs.appendChild(d); msgs.scrollTop = msgs.scrollHeight; return d; };
  async function submit(text) {
    text = text.trim(); if (!text) return;
    add('user', esc(text)); input.value = '';
    const wait = add('bot typing', '');
    try {
      const out = await send(history, text);
      wait.classList.remove('typing');
      wait.innerHTML = render(out);
      history.push({ role: 'user', content: text }, { role: 'assistant', content: out.answer });
    } catch (e) { wait.className = 'msg bot err'; wait.textContent = '錯誤：' + e.message; }
    msgs.scrollTop = msgs.scrollHeight;
  }
  form.onsubmit = e => { e.preventDefault(); submit(input.value); };
  input.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(input.value); } };
  clear.onclick = () => { history.length = 0; msgs.querySelectorAll('.msg').forEach(m => m.remove()); };
  msgs.addEventListener('click', e => { if (e.target.classList.contains('chip')) submit(e.target.textContent); });
}

const meta = out => `<span class="meta">${(out.latency_s || 0).toFixed(1)} 秒 · ${out.usage ? out.usage.in_tokens + '+' + out.usage.out_tokens + ' tokens' : ''}</span>`;

// ------------------------------------------------------------------ RAG
function linkCites(text, prefix) {
  return md(text).replace(/\[(\d+)\]/g, (m, n) => `<a class="cite" data-ref="${prefix}${n}">[${n}]</a>`);
}
document.addEventListener('click', e => {
  const a = e.target.closest('.cite'); if (!a) return;
  const el = document.getElementById(a.dataset.ref); if (!el) return;
  el.scrollIntoView({ behavior: 'smooth', block: 'center' }); el.classList.add('flash'); setTimeout(() => el.classList.remove('flash'), 1200);
});

chat({
  form: $('#r-form'), input: $('#r-input'), msgs: $('#r-msgs'), clear: $('#r-clear'),
  send: (history, text) => {
    const size = +$('#r-size').value;
    return post('/api/rag/chat', { history, text, settings: {
      size, overlap: Math.round(size * +$('#r-overlap').value), top_k: +$('#r-topk').value,
      mode: $('#r-mode').value, pipeline: $('#r-pipe').value } });
  },
  render: out => {
    $('#r-trace').classList.remove('muted');
    $('#r-trace').innerHTML = `<div>獨立問題：<code>${esc(out.standalone)}</code></div>
      <div>檢索查詢（${out.queries.length}）：${out.queries.map(q => `<code>${esc(q.slice(0, 80))}</code>`).join(' ')}</div>
      <div class="muted">${esc(out.pipeline)} · chunk ${out.settings.size}/${out.settings.overlap} · top-${out.settings.top_k} · ${out.settings.mode} · 共 ${out.settings.chunks} 個 chunk</div>`;
    $('#r-refs').innerHTML = out.references.map(r => `<div class="ref ${r.cited ? 'cited' : ''}" id="ref${r.n}">
      <div class="h">[${r.n}] <a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)}</a> <span class="muted">${esc(r.section)}</span>${r.cited ? '<span class="badge">已引用</span>' : ''}</div>
      <div class="t">${esc(r.text)}</div></div>`).join('') || '<div class="muted">（本輪不需要檢索）</div>';
    return linkCites(out.answer, 'ref') + meta(out);
  }
});

// ------------------------------------------------------------------ VIDEO
const fmt = t => { t = Math.floor(t); return String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(t % 60).padStart(2, '0'); };
function seek(vid, t) {
  const p = $('#v-player');
  const src = '/video_file/' + vid;
  if (!p.src.endsWith(src)) p.src = src;
  const go = () => { p.currentTime = Math.max(0, t); p.play().catch(() => {}); };
  if (p.readyState >= 1) go(); else p.onloadedmetadata = go;
}
document.addEventListener('click', e => { const s = e.target.closest('[data-seek]'); if (s) seek(s.dataset.vid, +s.dataset.seek); });

chat({
  form: $('#v-form'), input: $('#v-input'), msgs: $('#v-msgs'), clear: $('#v-clear'),
  send: (history, text) => post('/api/video/chat', { history, text, selector: $('#v-sel').value }),
  render: out => {
    $('#v-frames').classList.remove('muted');
    $('#v-frames').innerHTML = out.frames.map(f => `<figure data-seek="${f.t}" data-vid="${esc(f.vid)}"><img src="${esc(f.url)}" alt=""><figcaption>${esc(f.title)} ${fmt(f.t)}</figcaption></figure>`).join('') || '—';
    $('#v-refs').innerHTML = out.references.map(r => `<div class="ref" data-seek="${r.start}" data-vid="${esc(r.vid)}" style="cursor:pointer">
      <div class="h">${esc(r.title)} <span class="badge">${fmt(r.start)}–${fmt(r.end)}</span></div>
      <div class="t">${r.asr ? '🗣 ' + esc(r.asr) + '<br>' : ''}🎞 ${esc(r.caption)}</div></div>`).join('');
    if (out.references.length) seek(out.references[0].vid, out.references[0].start);
    const vids = (out.videos || []).map(v => `${esc(v.title)} (${v.score.toFixed(2)})`).join('、');
    return md(out.answer) + `<span class="meta">獨立問題：${esc(out.standalone)}｜CLIP 查詢：${esc(out.visual_query || '')}｜影片排名：${vids}</span>` + meta(out);
  }
});

// ------------------------------------------------------------------ GRAPH
let NET = null, GDATA = null;
async function loadGraph() {
  if (GDATA || !INFO.graph) return;
  GDATA = await fetch('/api/graph/data').then(r => r.json());
  const deg = {}; GDATA.edges.forEach(e => { deg[e.a] = (deg[e.a] || 0) + 1; deg[e.b] = (deg[e.b] || 0) + 1; });
  const keep = new Set(GDATA.nodes.map(n => n.key).sort((a, b) => (deg[b] || 0) - (deg[a] || 0)).slice(0, 120));
  const nodes = new vis.DataSet(GDATA.nodes.filter(n => keep.has(n.key)).map(n => ({ id: n.key, label: n.name, title: `${n.name}（${n.type}）\n${n.description}`, group: n.community, value: deg[n.key] || 1 })));
  const edges = new vis.DataSet(GDATA.edges.filter(e => keep.has(e.a) && keep.has(e.b)).map(e => ({ from: e.a, to: e.b, value: e.weight, title: e.label })));
  NET = new vis.Network($('#g-net'), { nodes, edges }, { nodes: { shape: 'dot', scaling: { min: 6, max: 28 }, font: { size: 12 } }, edges: { color: { opacity: 0.35 }, smooth: false }, physics: { stabilization: { iterations: 150 } } });
}
chat({
  form: $('#g-form'), input: $('#g-input'), msgs: $('#g-msgs'), clear: $('#g-clear'),
  send: (history, text) => post('/api/graph/chat', { history, text, mode: $('#g-mode').value }),
  render: out => {
    const i = out.info || {};
    $('#g-trace').classList.remove('muted');
    $('#g-trace').innerHTML = `<div>模式：<b>${esc(out.mode)}</b></div>` + (out.mode === 'local'
      ? `<div>種子實體：${(i.seeds || []).map(s => `<code>${esc(s)}</code>`).join(' ')}</div><div class="muted">關係 ${i.relations} 條 · 原文段落 ${(i.units || []).join(', ')} · 社群 ${(i.communities || []).join(', ')}</div>`
      : `<div class="muted">map ${i.map_calls} 次呼叫 → ${i.map_points} 個重點，取前 ${i.used_points} 個 · 社群 ${(i.communities || []).join(', ')}</div>`)
      + `<details><summary>完整 context</summary><pre style="white-space:pre-wrap;font-size:12px">${esc(out.context)}</pre></details>`;
    if (NET && out.mode === 'local' && GDATA) {
      const names = new Set(i.entities || []);
      const ids = GDATA.nodes.filter(n => names.has(n.name)).map(n => n.key);
      try { NET.selectNodes(ids.filter(id => NET.body.data.nodes.get(id))); NET.fit({ nodes: NET.getSelectedNodes(), animation: true }); } catch (e) {}
    }
    return md(out.answer) + meta(out);
  }
});

// ------------------------------------------------------------------ init
function applyBest() {
  const b = INFO.rag_best || { size: 256, overlap: 64, top_k: 5, mode: 'hybrid', pipeline: 'P8_rewrite_rerank_grounded' };
  $('#r-size').value = b.size; $('#r-topk').value = b.top_k; $('#r-mode').value = b.mode;
  const frac = b.overlap / b.size; $('#r-overlap').value = ['0', '0.125', '0.25', '0.5'].reduce((a, c) => Math.abs(c - frac) < Math.abs(a - frac) ? c : a);
  if (b.pipeline) $('#r-pipe').value = b.pipeline;
}
$('#r-best').onclick = applyBest;
fetch('/api/info').then(r => r.json()).then(info => {
  INFO = info;
  $('#r-pipe').innerHTML = info.pipelines.map(p => `<option>${p}</option>`).join('');
  applyBest();
  const q = info.qa_stats;
  $('#status').textContent = `LLM：${info.model}${info.gemini ? '' : '（未設定）'}` + (q ? ` · 維基 ${q.articles} 篇 · QA ${q.kb_qa} 筆` : '') + ` · 影片 ${info.videos.length} 支` + (info.graph ? ` · 圖譜 ${info.graph.entities} 實體` : '');
  $('#v-corpus').textContent = info.videos.map(v => `${v.title}（${v.kind === 'talking' ? '有說話' : '無說話'}，${Math.round(v.duration)} 秒）`).join('、') || '尚未建立影片索引';
  if (info.graph) $('#g-stats').textContent = `${info.graph.entities} 實體 · ${info.graph.relations} 關係 · ${info.graph.communities} 社群`;
});
