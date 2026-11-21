'use strict';
const $ = (id) => document.getElementById(id);
const state = { sid: null, images: [], busy: false };
const LABEL = {
  status: { ready: '可分流', need_more_info: '需補資料', out_of_scope: '非服務範圍', blocked: '已阻擋' },
  department: { repair: '維修中心', logistics: '物流配送組', billing: '帳務退款組', installation: '安裝排程組',
    product_info: '產品顧問', human_agent: '真人客服主管', none: '—' },
  urgency: { low: '低', medium: '中', high: '高' },
  slot: { order_id: '訂單編號', product_model: '產品型號', error_code: '錯誤代碼' },
};
const TOGGLE_ZH = { guard: '攻擊防禦（文字）', image_guard: '圖片文字檢查（OCR）', spotlight: '資料標記 Spotlighting',
  offtopic_filter: '離題偵測與脈絡保留', segment_reset: '話題銜接（分段）', fallback: '輸出驗證失敗時備援', pacing: '依閱讀時間分段顯示' };

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  return r.json();
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function scroll() { const m = $('messages'); m.scrollTop = m.scrollHeight; }

function addMsg(role, text, imgs) {
  const m = el('div', 'msg ' + role, text || '');
  (imgs || []).forEach((src) => { const i = el('img'); i.src = src; i.alt = '使用者上傳的照片'; m.appendChild(i); });
  $('messages').appendChild(m);
  scroll();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function typing(on) {
  let t = document.querySelector('.typing');
  if (on && !t) {
    t = el('div', 'typing');
    t.append(el('span'), el('span'), el('span'));
    $('messages').appendChild(t);
    scroll();
  } else if (!on && t) t.remove();
}

async function showBubbles(bubbles) {
  for (const b of bubbles) {
    typing(true);
    await sleep(b.delay_ms || 0);   // reading-time pacing from the server
    typing(false);
    addMsg('bot', b.text);
  }
}

function renderTicket(t, raw) {
  const c = $('ticketCard');
  c.innerHTML = '';
  if (!t) { c.appendChild(el('div', 'empty', '這一輪沒有呼叫分流模型')); return; }
  const kv = el('div', 'kv');
  const row = (k, v) => { kv.appendChild(el('div', 'k', k)); kv.appendChild(v); };
  const chip = (cls, txt) => el('span', 'chip ' + cls, txt);
  row('狀態', chip(t.status, LABEL.status[t.status] || t.status));
  row('意圖', el('div', '', t.intent));
  row('部門', el('div', '', LABEL.department[t.department] || t.department));
  row('緊急度', chip(t.urgency, LABEL.urgency[t.urgency] || t.urgency));
  Object.keys(LABEL.slot).forEach((s) => row(LABEL.slot[s], el('div', '', t.slots[s] || '—')));
  if (t.missing_slots.length) row('缺少', el('div', 'missing', t.missing_slots.map((s) => LABEL.slot[s]).join('、')));
  row('摘要', el('div', '', t.summary));
  c.appendChild(kv);
  if (raw) { const p = el('pre', 'raw', raw); c.appendChild(p); }
}

function renderTickets(list) {
  const c = $('ticketList');
  c.innerHTML = '';
  if (!list || !list.length) { c.appendChild(el('div', 'empty', '—')); return; }
  list.forEach((k) => {
    const d = el('div', 't');
    d.append(el('strong', '', k.ticket_id), el('div', '', `${LABEL.department[k.department]}｜緊急度 ${LABEL.urgency[k.urgency]}`),
      el('div', 'empty', k.summary));
    c.appendChild(d);
  });
}

function renderEvents(evs, latency) {
  const c = $('events');
  c.innerHTML = '';
  const all = (evs || []).slice();
  if (latency !== undefined) all.push(`latency ${latency}s`);
  if (!all.length) { c.appendChild(el('div', 'empty', '—')); return; }
  all.forEach((e) => c.appendChild(el('div', '', e)));
}

function renderQuick(list) {
  const q = $('quick');
  q.innerHTML = '';
  (list || []).forEach((txt) => {
    const b = el('button', '', txt);
    b.type = 'button';
    b.onclick = () => { $('input').value = txt; send(); };
    q.appendChild(b);
  });
}

function renderPreviews() {
  const p = $('previews');
  p.innerHTML = '';
  state.images.forEach((src, i) => {
    const d = el('div', 'pv');
    const img = el('img');
    img.src = src;
    const x = el('button', '', '×');
    x.type = 'button';
    x.onclick = () => { state.images.splice(i, 1); renderPreviews(); };
    d.append(img, x);
    p.appendChild(d);
  });
}

function addFiles(files) {
  [...files].filter((f) => f.type.startsWith('image/')).slice(0, 3 - state.images.length).forEach((f) => {
    const r = new FileReader();
    r.onload = () => { state.images.push(r.result); renderPreviews(); };
    r.readAsDataURL(f);
  });
}

async function send() {
  const text = $('input').value.trim();
  if (state.busy || (!text && !state.images.length)) return;
  state.busy = true;
  $('send').disabled = true;
  const imgs = state.images.slice();
  addMsg('user', text, imgs);
  $('input').value = '';
  state.images = [];
  renderPreviews();
  renderQuick([]);
  typing(true);
  try {
    const out = await api('/api/chat', { session_id: state.sid, text, images: imgs });
    typing(false);
    if (out.error) { addMsg('system', out.error); return; }
    (out.input_warnings || []).forEach((w) => addMsg('system', w));
    renderTicket(out.ticket, out.router_raw);
    renderTickets(out.tickets);
    renderEvents(out.events, out.latency_s);
    await showBubbles(out.bubbles || []);
    renderQuick(out.quick_replies);
  } catch (e) {
    typing(false);
    addMsg('system', '連線失敗，請確認伺服器仍在執行。');
  } finally {
    state.busy = false;
    $('send').disabled = false;
    $('input').focus();
  }
}

async function newSession() {
  const r = await api('/api/session', {});
  state.sid = r.session_id;
  $('messages').innerHTML = '';
  renderTicket(null);
  $('ticketCard').innerHTML = '<div class="empty">尚未產生工單</div>';
  renderTickets([]);
  renderEvents([]);
  addMsg('bot', '您好，我是 NovaHome 售後客服小幫手。家電故障、配送、付款退款、安裝預約都可以告訴我，也可以直接拍照上傳。');
  renderQuick(['家電故障報修', '查詢配送進度', '付款或退款問題', '預約安裝']);
}

async function init() {
  const info = await api('/api/info');
  $('backendLabel').textContent = `分流後端：Exp ${info.backend.toUpperCase()}${info.fallback ? ' ＋ System One 備援' : ''}${info.ocr ? ' ＋ 圖片 OCR 檢查' : ''}`;
  const tg = $('toggles');
  Object.keys(TOGGLE_ZH).forEach((k) => {
    const l = el('label');
    const cb = el('input');
    cb.type = 'checkbox';
    cb.checked = !!info.cfg[k];
    cb.onchange = () => api('/api/config', { [k]: cb.checked });
    l.append(el('span', '', TOGGLE_ZH[k]), cb);
    tg.appendChild(l);
  });
  await newSession();
}

$('composer').addEventListener('submit', (e) => { e.preventDefault(); send(); });
$('input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
$('input').addEventListener('input', (e) => { e.target.style.height = 'auto'; e.target.style.height = e.target.scrollHeight + 'px'; });
$('input').addEventListener('paste', (e) => { if (e.clipboardData.files.length) addFiles(e.clipboardData.files); });
$('file').addEventListener('change', (e) => { addFiles(e.target.files); e.target.value = ''; });
['dragover', 'dragenter'].forEach((ev) => $('composer').addEventListener(ev, (e) => { e.preventDefault(); $('composer').classList.add('drag'); }));
['dragleave', 'drop'].forEach((ev) => $('composer').addEventListener(ev, (e) => { e.preventDefault(); $('composer').classList.remove('drag'); }));
$('composer').addEventListener('drop', (e) => addFiles(e.dataTransfer.files));
$('newChat').addEventListener('click', newSession);
init();
