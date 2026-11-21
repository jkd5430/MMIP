"""Draws docs/architecture.svg (render to PNG with: rsvg-convert -w 2200 architecture.svg -o architecture.png,
or open the SVG in a browser and print/export)."""
from pathlib import Path
from xml.sax.saxutils import escape

W, H = 1600, 1005
INK, MUTED, LINE = '#1f2328', '#5f636a', '#c9c5bb'
FILL = {'ui': '#e8f1fb', 'gate': '#f3f1ec', 'guard': '#fdecea', 'dm': '#eaf5f3', 'router': '#e3f1ef',
        'verify': '#fff4e0', 'out': '#f3f1ec', 'down': '#eef0fb', 'mon': '#f3f1ec'}
STROKE = {'ui': '#2a78d6', 'gate': '#8a857a', 'guard': '#b42318', 'dm': '#0f766e', 'router': '#0f766e',
          'verify': '#b45309', 'out': '#8a857a', 'down': '#4f5bd5', 'mon': '#8a857a'}
parts = []


def box(x, y, w, h, kind, title, lines=(), size=13):
    parts.append('<rect x="%d" y="%d" width="%d" height="%d" rx="10" fill="%s" stroke="%s" stroke-width="1.6"/>'
                 % (x, y, w, h, FILL[kind], STROKE[kind]))
    parts.append('<text x="%d" y="%d" font-size="15" font-weight="700" fill="%s">%s</text>' % (x + 12, y + 24, INK, escape(title)))
    for i, l in enumerate(lines):
        parts.append('<text x="%d" y="%d" font-size="%d" fill="%s">%s</text>' % (x + 12, y + 46 + i * (size + 6), size, MUTED, escape(l)))


def arrow(x1, y1, x2, y2, label='', color=INK, dash=False, lx=None, ly=None):
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="1.8" marker-end="url(#a)"%s/>'
                 % (x1, y1, x2, y2, color, ' stroke-dasharray="6 4"' if dash else ''))
    if label:
        parts.append('<text x="%d" y="%d" font-size="12" fill="%s" text-anchor="middle">%s</text>'
                     % (lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2 - 6, color, escape(label)))


def poly(points, color=INK, dash=False, label='', lx=0, ly=0):
    pts = ' '.join('%d,%d' % p for p in points)
    parts.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.8" marker-end="url(#a)"%s/>'
                 % (pts, color, ' stroke-dasharray="6 4"' if dash else ''))
    if label:
        parts.append('<text x="%d" y="%d" font-size="12" fill="%s">%s</text>' % (lx, ly, color, escape(label)))


parts.append('<text x="30" y="40" font-size="24" font-weight="700" fill="%s">NovaHome 售後客服：多模態多輪對話＋分流機器人 技術架構</text>' % INK)
parts.append('<text x="30" y="64" font-size="14" fill="%s">實線：主要資料流　虛線：例外／備援路徑　紅色：安全防護　橘色：輸出驗證</text>' % MUTED)

# column 1: client + gateway
box(30, 90, 250, 190, 'ui', '① Web 聊天室 (UI)', ['文字輸入、拍照／貼上／拖曳上傳', '最多 3 張圖、預覽可刪除', '依閱讀時間分段顯示回覆', '快捷回覆、新對話、工單面板', '優化開關（消融 demo）'])
box(30, 310, 250, 200, 'gate', '② API 閘道', ['Session 管理、每分鐘訊息上限', '文字 ≤800 字（防洗版）', '圖片：格式/大小/尺寸驗證', '重新編碼 PNG（去除中繼資料）', 'NFKC 正規化、移除零寬字元', '例外不回傳 stack trace'])
arrow(155, 280, 155, 310)

# column 2: guard
box(330, 90, 280, 250, 'guard', '③ 輸入防護 Guard', ['規則：忽略指示/角色扮演/系統標籤/', '　　　欄位注入/要求輸出提示詞', '分類器：char n-gram TF-IDF + LR', '　　　(in_scope / off_topic / attack)', '圖片：VLM OCR 抄寫圖中文字', '　　　→ 同一套規則＋分類器', 'Spotlighting：使用者內容包在', '　<conversation> 標籤並清除控制 token'])
arrow(280, 400, 330, 250, '', '#b42318')
box(330, 370, 280, 140, 'guard', '婉拒＋帶回未完成事項', ['不送進分流模型、不寫入脈絡', '記錄事件 guard_block:<原因>', '回覆不含任何系統內容'])
arrow(470, 340, 470, 370, 'block', '#b42318', lx=500, ly=360)

# column 3: dialogue manager
box(660, 90, 300, 300, 'dm', '④ 對話管理 Dialogue Manager', ['Session：全部訊息＋目前話題段落', '離題偵測（scope 分類器 ≥0.6）', '　→ 簡答＋提醒待補資料，不入脈絡', '話題分段：「另外/還有一個問題」', '　或工單完成 → 開新段落（UX）', '　未完成草稿暫存 parked', 'helper：查工單、型號/訂單在哪、結束', '只把「目前段落」送給分流節點', '保留最近 4 張圖（控制 visual token）'])
arrow(610, 200, 660, 200, 'allow', '#0f766e')

# column 4: router
box(1010, 90, 300, 300, 'router', '⑤ 分流節點 Router（結構化輸出）', ['輸入：段落文字＋圖片', '輸出：Ticket JSON（見 Spec）', 'A  Qwen2-VL-2B＋Prompt（規則+few-shot）', 'B  Qwen2-VL-2B＋LoRA SFT', 'C  Qwen2-VL-2B＋Schema 約束解碼', '　（enum/key 強制、部門跟隨意圖）', 'D  System One：TF-IDF＋CLIP', '　＋LogReg＋Regex slot（毫秒級）', 'API 版：Gemini（Prompt / responseSchema）'])
arrow(960, 240, 1010, 240, 'segment', '#0f766e')

# verify
box(1010, 420, 290, 200, 'verify', '⑥ 輸出驗證', ['JSON 可解析？Schema（型別/enum/長度）？', '業務規則一致？(部門↔意圖、', '　status↔missing_slots、slot 格式)', '洩漏檢查：canary / 系統提示片段', '→ 失敗：改用 D 備援重算', '→ 仍失敗：轉真人（human_agent）'])
arrow(1155, 390, 1155, 420)
poly([(1300, 520), (1340, 520), (1340, 240), (1300, 240)], '#b45309', True, '備援 D', 1345, 380)

# policy
box(660, 420, 300, 200, 'out', '⑦ 回覆策略 Policy', ['need_more_info → 依缺少 slot 追問', '　（可拍銘牌/截圖；high 先給安全提示）', 'ready → 建立工單 NV-日期-序號', '　→ 告知部門與 SLA → 關閉話題', 'out_of_scope → 婉拒並帶回待辦', 'blocked → 婉拒、不洩漏', 'unknown → 引導選擇問題類型'])
arrow(1010, 520, 960, 520, 'ticket', INK)
poly([(660, 520), (600, 520), (600, 600), (300, 600), (300, 200), (282, 200)], INK, False, '回覆氣泡＋快捷回覆', 330, 594)

# downstream
box(660, 660, 640, 170, 'down', '⑧ 下游部門佇列（依 department 分流）', [])
deps = [('repair 維修中心', '24h 內聯繫'), ('logistics 物流組', '4 工作小時'), ('billing 帳務退款', '1 工作天'),
        ('installation 安裝', '2 工作天'), ('product_info 顧問', '盡快'), ('human_agent 主管', '30 分鐘')]
for i, (n, s) in enumerate(deps):
    x = 675 + (i % 3) * 205
    y = 700 + (i // 3) * 62
    parts.append('<rect x="%d" y="%d" width="195" height="52" rx="8" fill="#fff" stroke="#4f5bd5"/>' % (x, y))
    parts.append('<text x="%d" y="%d" font-size="13" font-weight="700" fill="%s">%s</text>' % (x + 10, y + 21, INK, escape(n)))
    parts.append('<text x="%d" y="%d" font-size="12" fill="%s">SLA %s</text>' % (x + 10, y + 40, MUTED, escape(s)))
arrow(810, 620, 810, 660, 'ready', INK, lx=840, ly=645)

# monitoring
box(1340, 660, 230, 170, 'mon', '⑨ 紀錄與監控', ['tickets.jsonl（PII 遮罩）', '事件：block/offtopic/', '　fallback/handoff/latency', 'Benchmark＋Part 3 消融', '　定期回歸測試'])
arrow(1300, 745, 1340, 745)

# corner cases
box(30, 660, 600, 325, 'gate', '角落情境與對應處理', [
    '1  slot 只在圖片中（面板代碼、銘牌、訂單截圖）→ VLM 讀圖；D 讀不到 → 追問',
    '2  分多輪補資料、使用者更正（「啊不對，是…」）→ 以最新為準',
    '3  圖文矛盾（說沒到、截圖顯示已送達）→ 依使用者訴求分流，交由物流確認',
    '4  安全事件（冒煙/焦味/漏水）→ urgency=high＋先給安全指示',
    '5  重複扣款、揚言提告 → high；要求真人 → human_agent',
    '6  需求不明「東西有問題」→ unknown＋引導；中途換話題 → 分段',
    '7  中途閒聊／無關照片 → 離題簡答，脈絡保留，回到原問題',
    '8  文字/圖片注入、全形/零寬字元、假系統標籤、JSON 注入、洗版',
    '　 → 正規化＋規則＋分類器＋OCR＋Spotlighting＋輸出檢查',
    '9  模型輸出壞掉／不一致 → 驗證失敗 → D 備援 → 真人',
    '10 非圖片檔、超大圖、超過 3 張 → 閘道拒收並提示',
    '11 付款代碼 P-102 不是面板 error_code → Spec 明訂',
    '12 英文或中英夾雜 → 同一套 Spec；GPU 忙碌 → 單一鎖排隊',
], size=13)
parts.append('<text x="1570" y="995" font-size="12" fill="%s" text-anchor="end">MMIP Week 9｜Spec 詳見 docs/part1_spec.md</text>' % MUTED)

svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
       'font-family="Microsoft JhengHei, Noto Sans CJK TC, Noto Sans TC, sans-serif">'
       '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       '<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>'
       '<rect width="100%%" height="100%%" fill="#faf9f6"/>' % (W, H, W, H)) + ''.join(parts) + '</svg>'
Path(__file__).with_name('architecture.svg').write_text(svg, encoding='utf-8')
print('architecture.svg written')
