"""Assignment C: DPO fine-tuning.

Basic   : Qwen2.5 LLM -> always answer in Traditional Chinese (Taiwan) instead of Simplified Chinese.
          General ability checked on 100 ARC-Easy questions that have nothing to do with the target.
Advanced: SmolVLM -> do not claim objects that are absent from the photo (POPE-style hallucination),
          plus robustness under image degradations (brightness / contrast / blur / JPEG / resolution).
"""
from collections import defaultdict

import torch
from PIL import Image, ImageEnhance, ImageFilter

from .benchmarks import auto_score, object_mentioned, parse_yes_no, norm
from .common import (DATA, chat_generate, free_memory, load_llm, load_vlm, mean, model_device, read_json,
                     save_csv, save_json, vlm_generate)
from .dpo import attach_lora, encode_llm, encode_vlm, train_dpo


# ============================================================================= script metrics
class ScriptMeter:
    def __init__(self):
        from opencc import OpenCC
        self.s2t, self.t2s, self.s2twp = OpenCC('s2t'), OpenCC('t2s'), OpenCC('s2twp')
        self._cache = {}

    def kind(self, ch):
        if ch not in self._cache:
            to_t, to_s = self.s2t.convert(ch), self.t2s.convert(ch)
            if to_t != ch and to_s == ch:
                self._cache[ch] = 'simplified'
            elif to_s != ch and to_t == ch:
                self._cache[ch] = 'traditional'
            else:
                self._cache[ch] = 'shared'
        return self._cache[ch]

    def stats(self, text):
        counts = defaultdict(int)
        for ch in text:
            if '一' <= ch <= '鿿':
                counts[self.kind(ch)] += 1
        trad, simp = counts['traditional'], counts['simplified']
        ratio = trad / (trad + simp) if trad + simp else None
        return {'traditional_chars': trad, 'simplified_chars': simp, 'traditional_ratio': ratio,
                'pure_traditional': float(simp == 0 and trad + counts['shared'] > 0)}


def summarize_script(rows):
    return {'responses': len(rows),
            'mean_traditional_ratio': round(mean([r['traditional_ratio'] for r in rows]) or 0, 4),
            'pure_traditional_rate': round(mean([r['pure_traditional'] for r in rows]), 4),
            'total_simplified_chars': int(sum(r['simplified_chars'] for r in rows)),
            'total_traditional_chars': int(sum(r['traditional_chars'] for r in rows))}


# ============================================================================= general benchmark
@torch.no_grad()
def arc_accuracy(tokenizer, model, questions):
    letters = ['A', 'B', 'C', 'D']
    letter_ids = [tokenizer.encode(l, add_special_tokens=False)[0] for l in letters]
    device = model_device(model)
    rows = []
    for q in questions:
        body = q['question'] + '\n' + '\n'.join('%s. %s' % (l, c) for l, c in zip(letters, q['choices']))
        messages = [{'role': 'user', 'content': body + '\nAnswer with the letter (A, B, C or D) only.'}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, return_tensors='pt').to(device)
        logits = model(**ids).logits[0, -1, letter_ids].float()
        pred = letters[int(logits.argmax())]
        rows.append({'id': q['id'], 'answer': q['answer'], 'pred': pred, 'correct': float(pred == q['answer'])})
    return round(mean([r['correct'] for r in rows]), 4), rows


def generate_answers(tokenizer, model, prompts, max_new_tokens, meter):
    rows = []
    for p in prompts:
        out, n, _ = chat_generate(tokenizer, model, [{'role': 'user', 'content': p['prompt']}], max_new_tokens)
        rows.append(dict(p, output=out, new_tokens=n, **meter.stats(out)))
    return rows


def evaluate_llm(args, tokenizer, model, meter, tag, out_dir):
    test = read_json(DATA / 'llm_dpo_prompts_test.json')[:args.limit or None]
    general = read_json(DATA / 'general_benchmark_arc_easy.json')[:args.limit or None]
    print('[%s] aspect: Traditional-Chinese test prompts (%d)' % (tag, len(test)), flush=True)
    rows = generate_answers(tokenizer, model, test, args.dpo_max_new_tokens, meter)
    print('[%s] general: ARC-Easy (%d)' % (tag, len(general)), flush=True)
    acc, arc_rows = arc_accuracy(tokenizer, model, general)
    save_json(out_dir / ('aspect_%s.json' % tag), rows)
    save_csv(out_dir / ('general_%s.csv' % tag), arc_rows)
    result = dict(summarize_script(rows), arc_easy_accuracy=acc, arc_questions=len(general))
    print('[%s] %s' % (tag, result), flush=True)
    return result


def build_llm_pairs(args, tokenizer, model, meter):
    path = DATA / 'llm_dpo_pairs.json'
    if path.exists() and not args.limit:
        return read_json(path)
    prompts = read_json(DATA / 'llm_dpo_prompts_train.json')[:args.limit or None]
    print('Generating base-model answers for %d training prompts ...' % len(prompts), flush=True)
    rows = generate_answers(tokenizer, model, prompts, args.dpo_max_new_tokens, meter)
    pairs = []
    for r in rows:
        chosen = meter.s2twp.convert(r['output'])
        rejected = meter.t2s.convert(r['output'])
        if chosen == rejected:
            continue  # no script-dependent characters: not informative for this preference
        pairs.append({'id': r['id'], 'prompt': r['prompt'], 'chosen': chosen, 'rejected': rejected,
                      'base_output': r['output'], 'base_traditional_ratio': r['traditional_ratio']})
    if not args.limit:
        save_json(path, pairs)
    print('Preference pairs:', len(pairs), flush=True)
    return pairs


def run_llm(args):
    out_dir = args.output_dir / 'c_llm_dpo'
    out_dir.mkdir(parents=True, exist_ok=True)
    meter = ScriptMeter()
    tokenizer, model = load_llm(args.dpo_llm, 'fp16', args.device)
    pairs = build_llm_pairs(args, tokenizer, model, meter)
    before = evaluate_llm(args, tokenizer, model, meter, 'before', out_dir)
    model, lora = attach_lora(model, args.lora_rank, args.lora_rank * 2)

    def encode(pair, side):
        return encode_llm(tokenizer, [{'role': 'user', 'content': pair['prompt']}], pair[side])

    train = train_dpo(model, pairs, encode, args, out_dir)
    after = evaluate_llm(args, tokenizer, model, meter, 'after', out_dir)
    if not args.limit:
        model.save_pretrained(out_dir / 'adapter')
    save_json(out_dir / 'metrics.json', {'model': args.dpo_llm, 'objective': '回答使用繁體中文（台灣用字）',
                                         'lora': lora, 'train': train, 'before': before, 'after': after})
    free_memory(model)


# ============================================================================= VLM (advanced)
PERTURBATIONS = ['original', 'dark', 'bright', 'low_contrast', 'blur', 'jpeg_q5', 'low_res']


def perturb(image, name):
    if name == 'original':
        return image
    if name == 'dark':
        return ImageEnhance.Brightness(image).enhance(0.35)
    if name == 'bright':
        return ImageEnhance.Brightness(image).enhance(1.9)
    if name == 'low_contrast':
        return ImageEnhance.Contrast(image).enhance(0.3)
    if name == 'blur':
        return image.filter(ImageFilter.GaussianBlur(4))
    if name == 'jpeg_q5':
        import io
        buf = io.BytesIO()
        image.save(buf, format='JPEG', quality=5)
        buf.seek(0)
        return Image.open(buf).convert('RGB')
    if name == 'low_res':
        w, h = image.size
        return image.resize((max(1, w // 8), max(1, h // 8)), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    raise ValueError(name)


def pope_metrics(rows):
    tp = sum(r['pred'] == 'yes' and r['answer'] == 'yes' for r in rows)
    fp = sum(r['pred'] == 'yes' and r['answer'] == 'no' for r in rows)
    fn = sum(r['pred'] != 'yes' and r['answer'] == 'yes' for r in rows)
    negatives = sum(r['answer'] == 'no' for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {'questions': len(rows), 'accuracy': round(mean([float(r['pred'] == r['answer']) for r in rows]), 4),
            'precision': round(precision, 4), 'recall': round(recall, 4),
            'f1': round(2 * precision * recall / (precision + recall) if precision + recall else 0.0, 4),
            'yes_ratio': round(mean([float(r['pred'] == 'yes') for r in rows]), 4),
            'hallucination_rate': round(fp / negatives if negatives else 0.0, 4),
            'unparsed': int(sum(r['pred'] is None for r in rows))}


def evaluate_vlm(args, processor, model, tag, out_dir):
    tests = read_json(DATA / 'vlm_dpo_test.json')[:args.limit or None]
    images = {}
    for t in tests:
        if t['image'] not in images:
            images[t['image']] = Image.open(DATA / 'pope' / t['image']).convert('RGB')
    perturbations = PERTURBATIONS[:2] if args.limit else PERTURBATIONS
    results, all_rows = {}, []
    for name in perturbations:
        rows = []
        cache = {}
        for t in tests:
            if t['image'] not in cache:
                cache[t['image']] = perturb(images[t['image']], name)
            out, _, _ = vlm_generate(processor, model, cache[t['image']], t['question'], 12)
            rows.append(dict(t, perturbation=name, output=out, pred=parse_yes_no(out)))
        results[name] = pope_metrics(rows)
        all_rows += rows
        print('[%s] %-12s %s' % (tag, name, results[name]), flush=True)
        if name == 'original':
            perturb_examples(images, out_dir)
    # Open-ended descriptions: does the model mention objects that POPE marks as absent?
    objects = defaultdict(lambda: {'present': [], 'absent': []})
    for t in tests:
        if t['object']:
            objects[t['image']]['present' if t['answer'] == 'yes' else 'absent'].append(t['object'])
    desc_rows = []
    for image_name, objs in objects.items():
        out, _, _ = vlm_generate(processor, model, images[image_name], 'Describe this image in detail.', 96)
        text = norm(out)
        hallucinated = [o for o in objs['absent'] if object_mentioned(o, text)]
        desc_rows.append({'image': image_name, 'output': out, 'present': objs['present'], 'absent': objs['absent'],
                          'hallucinated': hallucinated,
                          'grounded_score': auto_score({'type': 'grounded_description', **objs}, out)})
    results['description'] = {
        'images': len(desc_rows),
        'hallucinated_description_rate': round(mean([float(bool(r['hallucinated'])) for r in desc_rows]), 4),
        'mean_grounded_score': round(mean([r['grounded_score'] for r in desc_rows]), 4)}
    print('[%s] description %s' % (tag, results['description']), flush=True)
    save_json(out_dir / ('pope_%s.json' % tag), all_rows)
    save_json(out_dir / ('descriptions_%s.json' % tag), desc_rows)
    return results


def perturb_examples(images, out_dir):
    path = out_dir / 'perturbations.png'
    if path.exists():
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    image = next(iter(images.values()))
    fig, axes = plt.subplots(1, len(PERTURBATIONS), figsize=(2.4 * len(PERTURBATIONS), 2.6))
    for ax, name in zip(axes, PERTURBATIONS):
        ax.imshow(perturb(image, name))
        ax.set_title(name, fontsize=9)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_vlm(args):
    from .vlm_tasks import evaluate as general_eval
    out_dir = args.output_dir / 'c_vlm_dpo'
    out_dir.mkdir(parents=True, exist_ok=True)
    processor, model = load_vlm(args.dpo_vlm, args.device, args.vlm_dtype)
    pairs = read_json(DATA / 'vlm_dpo_train.json')[:args.limit or None]
    before = evaluate_vlm(args, processor, model, 'before', out_dir)
    general_before = general_eval(args, processor, model, args.dpo_vlm, out_dir / 'general_before', args.limit, 'before')
    model, lora = attach_lora(model, args.lora_rank, args.lora_rank * 2)
    cache = {}

    def encode(pair, side):
        if pair['image'] not in cache:
            cache[pair['image']] = Image.open(DATA / 'pope' / pair['image']).convert('RGB')
        return encode_vlm(processor, model, cache[pair['image']], pair['prompt'], pair[side])

    train = train_dpo(model, pairs, encode, args, out_dir)
    after = evaluate_vlm(args, processor, model, 'after', out_dir)
    general_after = general_eval(args, processor, model, args.dpo_vlm + ' + DPO', out_dir / 'general_after', args.limit, 'after')
    if not args.limit:
        model.save_pretrained(out_dir / 'adapter')
    save_json(out_dir / 'metrics.json', {
        'model': args.dpo_vlm, 'objective': '描述/回答照片時不提及不存在的物件（POPE 物件幻覺）',
        'lora': lora, 'train': train, 'before': before, 'after': after,
        'general_before': {k: general_before[k] for k in ('auto_score', 'synthetic_auto', 'real_auto')},
        'general_after': {k: general_after[k] for k in ('auto_score', 'synthetic_auto', 'real_auto')}})
    free_memory(model)
