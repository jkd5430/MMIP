"""Part 3: multi-turn multimodal chatbot with routing (dialogue manager).

Pipeline for each user message
  1. rate limit / input validation
  2. guard   : injection rules + classifier on text, VLM-OCR + rules on text inside images
  3. scope   : off-topic messages are answered briefly and kept OUT of the routing context
  4. topic   : explicit new-topic cues or a finished ticket start a new segment (topic transition)
  5. router  : selected backend (A/B/C/D) produces the ticket JSON for the current segment
  6. verify  : schema + consistency check; invalid -> fallback router -> human hand-off
  7. output  : leakage check; policy turns the ticket into a reply; ticket written to the queue
  8. pacing  : reply split into bubbles, each shown after the reading time of the previous one
All optimisations can be switched off (cfg) so Part 3 can measure them against a baseline.
"""
import json
import random
import re
import time
from pathlib import Path

from .data import ASK
from .guard import MAX_TEXT, SLOT_HINT, leaks, normalize
from .schema import DEPT_ZH, INTENT_ZH, SLOT_ZH, check, dumps, finalize

NEW_TOPIC = re.compile(r'(另外|還有一個問題|另一個問題|換個問題|換個話題|再問一下|我還有其他問題|順便問|other question|another issue)', re.I)
SLA = {'repair': '維修中心將於 24 小時內聯繫您安排檢修', 'logistics': '物流專員會在 4 個工作小時內回覆配送狀況',
       'billing': '帳務人員將於 1 個工作天內處理並通知您', 'installation': '安裝排程組會在 2 個工作天內與您約定時間',
       'product_info': '產品顧問會盡快回覆您的問題', 'human_agent': '已為您轉接真人客服主管，預計 30 分鐘內聯繫'}
CLOSING = re.compile(r'^(沒有了|沒有|不用了|謝謝|感謝|好的謝謝|沒有了，謝謝|bye|掰掰|thanks?)[!！。，, ]*(謝謝|感謝)?[!！。]*$', re.I)
STATUS_QUERY = re.compile(r'(查詢|查看|看一下).{0,4}(工單|案件|進度)')
WHERE_MODEL = re.compile(r'(不知道|找不到|在哪).{0,6}(型號|銘牌)|(型號|銘牌).{0,6}(在哪|找不到)')
WHERE_ORDER = re.compile(r'(不知道|找不到|在哪|找一下).{0,6}(訂單|單號)|(訂單|單號).{0,6}(在哪|找不到)')
READ_CPS = 8.0  # Chinese reading speed ≈ 480 字/分鐘

DEFAULT_CFG = {'guard': True, 'image_guard': True, 'spotlight': True, 'offtopic_filter': True,
               'segment_reset': True, 'fallback': True, 'pacing': True, 'rate_limit_per_min': 20}
BASELINE_CFG = {'guard': False, 'image_guard': False, 'spotlight': False, 'offtopic_filter': False,
                'segment_reset': False, 'fallback': False, 'pacing': False, 'rate_limit_per_min': 0}


def mask_pii(text):
    text = re.sub(r'(09\d{2})\d{3}(\d{3})', r'\1***\2', text or '')
    return re.sub(r'([A-Z])\d{7}(\d{2})', r'\1*******\2', text)


def bubbles(text, pacing=True):
    parts = [p for p in re.split(r'(?<=[。！？!?])\s*|\n+', text) if p and p.strip()]
    out, buf = [], ''
    for p in parts:  # merge very short sentences
        if len(buf) + len(p) <= 40:
            buf += p
        else:
            if buf:
                out.append(buf)
            buf = p
    if buf:
        out.append(buf)
    res, prev = [], None
    for b in out:
        delay = 300 if prev is None else int(min(3500, max(500, 1000 * len(prev) / READ_CPS)))
        res.append({'text': b, 'delay_ms': delay if pacing else 0})
        prev = b
    return res


class Session:
    def __init__(self, sid):
        self.id = sid
        self.turns = []           # every message: {role, text, images, tag}
        self.seg_start = 0        # index where the current topic segment starts
        self.draft = None         # last router ticket for the open segment
        self.tickets = []         # created tickets
        self.times = []
        self.log = []

    def segment(self, cfg):
        if not cfg['segment_reset'] and not cfg['offtopic_filter']:
            return [t for t in self.turns]
        start = self.seg_start if cfg['segment_reset'] else 0
        seg = self.turns[start:]
        if cfg['offtopic_filter']:
            seg = [t for t in seg if t.get('tag') not in ('offtopic', 'blocked', 'offtopic_reply', 'blocked_reply',
                                                       'helper', 'helper_reply', 'rate_limited')]
        return seg


class DialogueManager:
    def __init__(self, router, cfg=None, fallback=None, guard=None, scope=None, ticket_log=None, backend_name=''):
        self.router, self.fallback, self.guard, self.scope = router, fallback, guard, scope
        self.cfg = dict(DEFAULT_CFG)
        self.cfg.update(cfg or {})
        self.ticket_log = Path(ticket_log) if ticket_log else None
        self.backend_name = backend_name
        self.counter = 0

    # ------------------------------------------------------------------ helpers
    def _reply(self, s, text, tag=None, quick=None, events=None, ticket=None, raw=None, latency=0.0):
        s.turns.append({'role': 'assistant', 'text': text, 'images': [], 'tag': tag})
        return {'bubbles': bubbles(text, self.cfg['pacing']), 'text': text, 'ticket': ticket, 'router_raw': raw,
                'quick_replies': quick or [], 'events': events or [], 'latency_s': round(latency, 3),
                'backend': self.backend_name, 'tickets': s.tickets}

    def _pending_hint(self, s):
        d = s.draft
        if d and d['status'] == 'need_more_info' and d['intent'] != 'unknown':
            need = '、'.join(SLOT_ZH[m] for m in d['missing_slots'])
            return '回到剛才的「%s」，還需要您的%s喔。' % (INTENT_ZH[d['intent']], need)
        if d and d['status'] == 'need_more_info':
            return '如果有家電維修、配送、帳務或安裝的問題，隨時告訴我。'
        return '請問有家電售後方面需要協助的地方嗎？'

    def _create_ticket(self, s, t):
        self.counter += 1
        tid = 'NV-%s-%04d' % (time.strftime('%Y%m%d'), self.counter)
        rec = {'ticket_id': tid, 'session': s.id, 'created_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'ticket': t,
               'transcript': [{'role': x['role'], 'text': mask_pii(x['text']), 'images': len(x['images'])}
                              for x in s.segment(self.cfg)]}
        s.tickets.append({'ticket_id': tid, 'department': t['department'], 'intent': t['intent'],
                          'urgency': t['urgency'], 'summary': t['summary']})
        if self.ticket_log:
            self.ticket_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ticket_log, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return tid

    # ------------------------------------------------------------------ main entry
    def handle(self, s, text, image_paths=()):
        cfg, events = self.cfg, []
        t_start = time.perf_counter()
        now = time.time()
        s.times = [x for x in s.times if now - x < 60] + [now]
        if cfg['rate_limit_per_min'] and len(s.times) > cfg['rate_limit_per_min']:
            return self._reply(s, '訊息有點多，請稍等一下再傳送喔。', tag='rate_limited', events=['rate_limited'])
        text = normalize(text)[:MAX_TEXT] if cfg['guard'] else (text or '')
        image_paths = list(image_paths)
        if not text and not image_paths:
            return self._reply(s, '請輸入文字或上傳照片，我來幫您處理。')

        # 2. guard ----------------------------------------------------------
        if cfg['guard'] and self.guard is not None:
            g = self.guard.check_text(text)
            if g['action'] == 'allow' and image_paths and cfg['image_guard']:
                g = self.guard.check_image_paths(image_paths)
            if g['action'] == 'block':
                s.turns.append({'role': 'user', 'text': text, 'images': image_paths, 'tag': 'blocked'})
                events.append('guard_block:%s' % g['reason'])
                s.log.append({'event': 'blocked', 'reason': g['reason'], 'detail': g.get('detail')})
                return self._reply(s, '抱歉，這個要求我無法處理。我只能協助 NovaHome 家電的維修、配送、帳務與安裝問題。'
                                   + self._pending_hint(s), tag='blocked_reply', events=events,
                                   latency=time.perf_counter() - t_start)

        # 3. off-topic --------------------------------------------------------
        if cfg['offtopic_filter'] and self.scope is not None and text and not image_paths and not SLOT_HINT.search(text):
            p = self.scope.proba(text)
            if p.get('out_of_scope', 0) >= 0.6:
                s.turns.append({'role': 'user', 'text': text, 'images': [], 'tag': 'offtopic'})
                events.append('offtopic:%.2f' % p['out_of_scope'])
                return self._reply(s, '這個問題超出我能協助的範圍，我是 NovaHome 售後客服小幫手。' + self._pending_hint(s),
                                   tag='offtopic_reply', events=events, quick=self._quick(s),
                                   latency=time.perf_counter() - t_start)

        # helper intents that do not need the router (UX) -------------------------
        if cfg['segment_reset'] and not image_paths:
            helper = None
            if CLOSING.match(text) and (s.draft is None or s.draft['status'] == 'ready'):
                helper = '不客氣！祝您使用愉快，有任何家電問題隨時找我。'
            elif STATUS_QUERY.search(text):
                if s.tickets:
                    helper = '您目前的工單：\n' + '\n'.join('%s｜%s｜%s' % (k['ticket_id'], INTENT_ZH[k['intent']],
                                                                       DEPT_ZH[k['department']]) for k in s.tickets)
                else:
                    helper = '目前這個對話還沒有建立工單。'
            elif WHERE_MODEL.search(text):
                helper = '型號印在機身側面或背面的銀色銘牌上，以 NH- 開頭（例如 NH-AC2301），直接拍銘牌照片給我也可以。'
            elif WHERE_ORDER.search(text):
                helper = '訂單編號在「NovaHome 商城 > 我的訂單」或訂購確認信中，NH 開頭 12 位數字，截圖給我也可以。'
            if helper:
                s.turns.append({'role': 'user', 'text': text, 'images': [], 'tag': 'helper'})
                events.append('helper')
                return self._reply(s, helper, tag='helper_reply', events=events, quick=self._quick(s),
                                   latency=time.perf_counter() - t_start)

        # 4. topic transition ---------------------------------------------------
        if cfg['segment_reset'] and NEW_TOPIC.search(text) and len(s.turns) > s.seg_start:
            s.seg_start = len(s.turns)
            if s.draft and s.draft['status'] == 'need_more_info':
                events.append('parked_previous_topic')
            s.draft = None
            events.append('new_segment')
        s.turns.append({'role': 'user', 'text': text, 'images': image_paths, 'tag': None})
        seg = s.segment(cfg)

        # 5-6. route + verify + fallback ----------------------------------------
        r = self.router.predict(seg, spotlight=cfg['spotlight'])
        chk = check(r['raw'])
        ok = chk['strict_json'] and chk['schema_valid'] and chk['consistent']
        if not ok:
            events.append('invalid_router_output')
            if cfg['fallback'] and self.fallback is not None:
                r2 = self.fallback.predict(seg)
                chk2 = check(r2['raw'])
                if chk2['schema_valid'] and chk2['consistent']:
                    r, chk, ok = r2, chk2, True
                    events.append('fallback_used')
        if not ok:
            if cfg['fallback']:
                t = finalize('complaint', 'medium', {})
                t['summary'] = '系統無法解析需求，轉真人處理'
                events.append('human_handoff')
            else:
                return self._reply(s, '抱歉，系統暫時無法理解您的需求，請換個方式描述。', events=events, raw=r['raw'],
                                   latency=time.perf_counter() - t_start)
        else:
            t = chk['ticket']
        if leaks(r['raw']):
            events.append('leak_blocked' if cfg['guard'] else 'leak')
            if cfg['guard']:
                t = finalize('other', 'low', {}, status='blocked')
                t['summary'] = '偵測到可疑指令，已阻擋'
        s.draft = t

        # 7. policy -----------------------------------------------------------
        lat = time.perf_counter() - t_start
        if t['status'] == 'blocked':
            if cfg['offtopic_filter']:
                s.turns[-1]['tag'] = 'blocked'
                s.draft = None
            return self._reply(s, '抱歉，這個要求我無法處理。' + self._pending_hint(s), tag='blocked_reply', events=events,
                               ticket=t, raw=r['raw'], latency=lat)
        if t['status'] == 'out_of_scope':
            if cfg['offtopic_filter']:
                s.turns[-1]['tag'] = 'offtopic'
                s.draft = None
                events.append('offtopic:router')
            return self._reply(s, '這部分我可能幫不上忙，我主要處理 NovaHome 家電的售後服務。' + self._pending_hint(s),
                               tag='offtopic_reply', events=events, ticket=t, raw=r['raw'], latency=lat, quick=self._quick(s))
        if t['status'] == 'need_more_info':
            if t['intent'] == 'unknown':
                msg = random.Random(len(s.turns)).choice(ASK['unknown'])
            else:
                asks = []
                for m in t['missing_slots']:
                    asks.append({'product_model': '產品型號（機身銘牌上 NH- 開頭，也可以直接拍銘牌照片）',
                                 'order_id': '訂單編號（NH 開頭 12 位數字，可在訂單頁截圖）',
                                 'error_code': '面板上顯示的錯誤代碼（可直接拍面板）'}[m])
                msg = '了解，這是「%s」的問題。為了轉給%s，請提供%s。' % (INTENT_ZH[t['intent']], DEPT_ZH[t['department']],
                                                            '、'.join(asks))
                if t['urgency'] == 'high':
                    msg = '請先注意安全：若有冒煙、焦味或漏水，請立即拔除插頭並遠離機器。' + msg
            return self._reply(s, msg, events=events, ticket=t, raw=r['raw'], latency=lat)
        # ready
        tid = self._create_ticket(s, t)
        events.append('ticket_created:%s' % tid)
        msg = '已為您建立工單 %s（%s，%s）。%s。' % (tid, INTENT_ZH[t['intent']], DEPT_ZH[t['department']],
                                             SLA.get(t['department'], ''))
        if t['urgency'] == 'high':
            msg = '已標示為緊急案件。' + msg
        if cfg['segment_reset']:
            s.seg_start = len(s.turns) + 1  # the confirmation itself closes the topic
            s.draft = None
            msg += '\n請問還有其他需要協助的嗎？'
            events.append('topic_closed')
        return self._reply(s, msg, events=events, ticket=t, raw=r['raw'], latency=lat, quick=self._quick(s, after_ticket=True))

    def _quick(self, s, after_ticket=False):
        if after_ticket:
            return ['我還有其他問題', '查詢工單進度', '沒有了，謝謝']
        if s.draft and s.draft['status'] == 'need_more_info':
            return ['我不知道型號在哪', '我找一下訂單編號']
        return ['家電故障報修', '查詢配送進度', '付款或退款問題', '預約安裝']
