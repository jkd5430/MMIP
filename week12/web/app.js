const $ = (s) => document.querySelector(s);
let history = [];
let INFO = null;

document.querySelectorAll('.tab').forEach((b) => b.onclick = () => {
  document.querySelectorAll('.tab, .panel').forEach((x) => x.classList.remove('active'));
  b.classList.add('active');
  $('#' + b.dataset.tab).classList.add('active');
});

function esc(s) { return String(s ?? '').replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c])); }

function mediaHtml(files) {
  return (files || []).map((f) => /\.(jpg|jpeg|png)$/i.test(f)
    ? `<a href="/files/${f}" target="_blank"><img src="/files/${f}?t=${Date.now()}" alt="${esc(f)}"></a>`
    : /\.wav$/i.test(f) ? `<audio controls src="/files/${f}"></audio>` : '').join('');
}

function traceHtml(tr) {
  if (tr.semantic_cache_hit) {
    const h = tr.semantic_cache_hit;
    return `<details class="trace" open><summary>語意快取命中（相似度 ${h.similarity}）</summary><div class="step">對應到先前的問題：${esc(h.matched_question)}</div></details>`;
  }
  const steps = (tr.steps || []).map((s) => {
    const cat = s.category || 'Answer';
    let body = '';
    if (s.plan) body += `<b>Plan:</b>\n${esc(s.plan)}\n`;
    if (s.thought) body += `<b>Thought:</b> ${esc(s.thought)}\n`;
    if (s.decision) body += `<b>Decision:</b> ${esc(s.decision)}\n`;
    if (s.action) body += `<b>Action:</b> ${esc(s.action)}\n<b>Action Input:</b> ${esc(JSON.stringify(s.action_input))}\n`;
    if (s.observation) body += `<span class="obs">Observation${s.tool_cached ? '（快取）' : ''}: ${esc(s.observation.slice(0, 700))}</span>`;
    if (!s.action && !s.observation) body += '<b>Final Answer</b>';
    return `<div class="step ${cat}"><span class="badge ${cat}">${cat}</span>第 ${s.i} 步 ${s.llm_cached ? '（LLM 快取）' : ''}\n${body}</div>`;
  }).join('');
  return `<details class="trace"><summary>ReAct 過程：${tr.n_steps} 步、工具 ${(tr.tools_used || []).join(' → ') || '無'}</summary>${steps}</details>`;
}

function addUser(text, note) {
  const d = document.createElement('div');
  d.className = 'msg user';
  d.innerHTML = esc(text) + (note ? `<div class="meta">${esc(note)}</div>` : '');
  $('#log').appendChild(d);
}

function addAgent(res) {
  const tr = res.trace || {};
  const d = document.createElement('div');
  d.className = 'msg';
  const meta = `${tr.model || ''} · ${(tr.wall_s || 0).toFixed(1)} 秒 · LLM ${tr.llm_calls || 0} 次（快取 ${tr.llm_cached || 0}）· 工具快取 ${tr.tool_cached || 0}`;
  d.innerHTML = esc(tr.final || res.error || '(沒有回答)') + `<div class="media">${mediaHtml(tr.files)}</div>`
    + (res.tts ? `<audio controls autoplay src="/files/${res.tts.audio}"></audio>` : '')
    + `<div class="meta">${esc(meta)}</div>` + traceHtml(tr);
  $('#log').appendChild(d);
  d.scrollIntoView({ behavior: 'smooth', block: 'end' });
}

function settings() {
  return { mode: $('#mode').value, style: $('#style').value, cache: $('#cache').checked, tts: $('#tts').checked, history };
}

async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  return r.json();
}

function busy(on, msg) {
  $('#send').disabled = on;
  $('#text').disabled = on;
  $('#status').textContent = on ? msg : '';
}

async function ask(text) {
  addUser(text);
  busy(true, 'Agent 思考中…（本機 8B 模型，複雜任務可能要 1–2 分鐘）');
  try {
    const res = await post('/api/chat', { ...settings(), text });
    addAgent(res);
    if (res.trace?.final) history.push({ role: 'user', content: text }, { role: 'assistant', content: res.trace.final });
  } catch (e) { addAgent({ error: String(e) }); }
  busy(false);
}

$('#form').onsubmit = (e) => {
  e.preventDefault();
  const t = $('#text').value.trim();
  if (!t) return;
  $('#text').value = '';
  ask(t);
};
$('#clear').onclick = () => { history = []; $('#log').innerHTML = ''; };

// ---------------------------------------------------------------- voice: click to record, click again to send
let rec = null, chunks = [];
$('#mic').onclick = async () => {
  if (rec && rec.state === 'recording') { rec.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    rec = new MediaRecorder(stream);
    chunks = [];
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      $('#mic').classList.remove('rec');
      const blob = new Blob(chunks, { type: rec.mimeType });
      const b64 = await new Promise((ok) => { const r = new FileReader(); r.onload = () => ok(r.result.split(',')[1]); r.readAsDataURL(blob); });
      busy(true, '語音辨識＋Agent 處理中…');
      try {
        const res = await post('/api/voice', { ...settings(), tts: true, audio_b64: b64, ext: rec.mimeType.includes('ogg') ? 'ogg' : 'webm' });
        addUser(res.stt?.text || '(沒有辨識到語音)', res.stt ? `語音輸入 ${res.stt.duration_s} 秒 · Whisper ${res.stt.asr_seconds} 秒` : '');
        addAgent(res);
        if (res.trace?.final) history.push({ role: 'user', content: res.stt.text }, { role: 'assistant', content: res.trace.final });
      } catch (e) { addAgent({ error: String(e) }); }
      busy(false);
    };
    rec.start();
    $('#mic').classList.add('rec');
    $('#status').textContent = '錄音中…再按一次麥克風送出';
  } catch (e) { $('#status').textContent = '無法使用麥克風：' + e; }
};

// ---------------------------------------------------------------- tool console
const EXAMPLES = {
  get_current_time: { location: '東京' }, get_weather: { city: '台北' }, search_wikipedia: { query: '東京晴空塔' },
  calculator: { expression: '(19.0 - 9.6) * 1.8' }, convert_currency: { amount: 30000, from_currency: 'TWD', to_currency: 'JPY' },
  detect_features: { image_path: 'data/stitch/boat/boat1.jpg' },
  match_images: { image_a: 'data/stitch/boat/boat1.jpg', image_b: 'data/stitch/boat/boat2.jpg' },
  stitch_images: { image_paths: ['data/stitch/boat/boat1.jpg', 'data/stitch/boat/boat2.jpg', 'data/stitch/boat/boat3.jpg'], output_name: 'console_panorama' },
  fetch_image: { query: 'Taipei 101', source: 'wikimedia', count: 1 },
  text_to_speech: { text: '你好，我是 AI Agent。' }, speech_to_text: { audio_path: 'results/outputs/audio/demo_tts.wav' },
  load_skill: { name: 'panorama-stitching' }, read_skill_file: { skill: 'photo-enhancement', file: 'references/parameters.md' },
  run_skill_script: { skill: 'photo-enhancement', script: 'quality_report.py', args: 'data/stitch/boat/boat1.jpg' },
  write_and_run_code: { purpose: '印出影像尺寸', code: "from code.common import imread\nimg = imread('data/stitch/boat/boat1.jpg')\nprint(img.shape)" },
};

function collectFiles(o, out = []) {
  if (Array.isArray(o)) o.forEach((x) => collectFiles(x, out));
  else if (o && typeof o === 'object') for (const [k, v] of Object.entries(o)) {
    if (typeof v === 'string' && ['output', 'visualization', 'path', 'audio'].includes(k)) out.push(v);
    else if (k === 'new_files' && Array.isArray(v)) out.push(...v);
    else collectFiles(v, out);
  }
  return out;
}

async function initTools() {
  INFO = await (await fetch('/api/info')).json();
  const sel = $('#toolname');
  INFO.tools.forEach((t) => {
    const o = document.createElement('option');
    o.value = t.name;
    o.textContent = (t.number ? `[${t.number}] ` : `[${t.category}] `) + t.name;
    sel.appendChild(o);
  });
  sel.onchange = () => {
    const t = INFO.tools.find((x) => x.name === sel.value);
    $('#tooldesc').textContent = t.description;
    $('#toolargs').value = JSON.stringify(EXAMPLES[t.name] || {}, null, 1);
  };
  sel.onchange();
}

$('#toolrun').onclick = async () => {
  let args;
  try { args = JSON.parse($('#toolargs').value || '{}'); } catch (e) { $('#toolout').textContent = 'JSON 格式錯誤：' + e; return; }
  $('#toolrun').disabled = true;
  $('#toolout').textContent = '呼叫中…';
  const res = await post('/api/tool', { name: $('#toolname').value, args });
  $('#toolout').textContent = `${$('#toolname').value}(${JSON.stringify(args)})\n\n` + JSON.stringify(res, null, 2);
  $('#toolmedia').innerHTML = `<div class="media">${mediaHtml(collectFiles(res.result))}</div>`;
  $('#toolrun').disabled = false;
};

initTools();
