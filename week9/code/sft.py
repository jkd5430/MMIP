"""Exp B: LoRA supervised fine-tuning of Qwen2-VL-2B to emit the ticket JSON directly.

Only the language-model attention/MLP projections get LoRA adapters; the vision tower is frozen.
Loss is computed on the assistant answer tokens only (prompt tokens are masked with -100).
"""
import json
import math
import random
import time

from . import data
from .common import save_json, energy_cost_twd
from .prompts import SYSTEM_PROMPT_SFT


def _resolve(root, sample):
    turns = []
    for t in sample['turns']:
        turns.append({'role': t['role'], 'text': t['text'],
                      'images': [str(data.image_path(root, sample, n)) for n in t['images']]})
    return turns


def _features(vlm, root, sample):
    turns = _resolve(root, sample)
    full = vlm.encode(SYSTEM_PROMPT_SFT, turns, answer=sample['target'])
    prompt = vlm.encode(SYSTEM_PROMPT_SFT, turns)
    ids = full['input_ids'][0]
    plen = prompt['input_ids'].shape[1]
    # the chat template appends "\n" after <|im_end|>; keep <|im_end|> as the last supervised token
    labels = ids.clone()
    labels[:plen] = -100
    if vlm.processor.tokenizer.decode(ids[-1:]).strip() == '':
        labels[-1] = -100
    full['labels'] = labels.unsqueeze(0)
    return full


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from .vlm import pick_device

    root = args.root
    out_dir = args.output_dir / 'exp_b_sft'
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = pick_device(torch, args.device)
    dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}[args.train_dtype]

    from .vlm import Encoder
    vlm = Encoder(AutoProcessor.from_pretrained(args.vlm, min_pixels=args.min_pixels, max_pixels=args.max_pixels),
                  args.max_images)

    model = Qwen2VLForConditionalGeneration.from_pretrained(args.vlm, torch_dtype=dtype,
                                                            attn_implementation='sdpa').to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias='none',
                     target_modules=r'.*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))',
                     task_type='CAUSAL_LM')
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # LoRA weights in fp32 even when the frozen base is fp16
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print('trainable params %d / %d (%.3f%%)' % (trainable, total, 100.0 * trainable / total), flush=True)

    train_rows = data.load_split(root, 'train')
    val_rows = data.load_split(root, 'val')
    if args.limit:
        train_rows, val_rows = train_rows[:args.limit], val_rows[:max(4, args.limit // 4)]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.sft_lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_rows) / args.grad_accum)
    total_steps = steps_per_epoch * args.sft_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * total_steps))) *
        max(0.0, (total_steps - s) / max(1, total_steps)))
    use_amp = dtype == torch.float16 and device.startswith('cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    def loss_of(sample):
        feats = _features(vlm, root, sample).to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            out = model(**feats)
        return out.loss

    history, best, t0 = [], float('inf'), time.time()
    step = 0
    for epoch in range(1, args.sft_epochs + 1):
        model.train()
        random.shuffle(train_rows)
        run_loss, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, s in enumerate(train_rows):
            loss = loss_of(s)
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite loss; rerun with --train-dtype float32 or smaller --max-pixels')
            scaler.scale(loss / args.grad_accum).backward()
            run_loss += loss.item()
            n += 1
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(train_rows):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 10 == 0:
                    print('epoch %d step %d/%d loss %.4f' % (epoch, step, total_steps, run_loss / n), flush=True)
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for s in val_rows:
                vl += loss_of(s).item()
                vn += 1
        rec = {'epoch': epoch, 'train_loss': run_loss / max(1, n), 'val_loss': vl / max(1, vn),
               'elapsed_s': time.time() - t0}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if rec['val_loss'] < best:
            best = rec['val_loss']
            model.save_pretrained(str(out_dir / 'adapter'))
    train_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.startswith('cuda') else None
    meta = {'base_model': args.vlm, 'train_samples': len(train_rows), 'val_samples': len(val_rows),
            'epochs': args.sft_epochs, 'grad_accum': args.grad_accum, 'lr': args.sft_lr, 'lora_r': args.lora_r,
            'train_dtype': args.train_dtype, 'max_pixels': args.max_pixels, 'trainable_params': trainable,
            'total_params': total, 'train_seconds': train_s, 'peak_gpu_mem_gb': peak, 'best_val_loss': best,
            'train_energy_cost_twd': energy_cost_twd(args, train_s), 'history': history, 'limit': args.limit}
    save_json(out_dir / 'train_meta.json', meta)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot([h['epoch'] for h in history], [h['train_loss'] for h in history], marker='o', label='train')
        ax.plot([h['epoch'] for h in history], [h['val_loss'] for h in history], marker='o', label='val')
        ax.set_xlabel('epoch')
        ax.set_ylabel('loss')
        ax.legend(frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / 'learning_curve.png', dpi=150)
    except Exception as e:  # plotting must never break training
        print('plot skipped:', e)
    return meta
