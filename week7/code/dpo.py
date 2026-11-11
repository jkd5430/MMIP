"""Minimal Direct Preference Optimization (Rafailov et al., 2023) with LoRA, for both LLMs and VLMs.

loss = -log sigmoid( beta * [ (log pi(y_w|x) - log ref(y_w|x)) - (log pi(y_l|x) - log ref(y_l|x)) ] )
The reference model is the same network with the LoRA adapter disabled, so only one copy sits in GPU memory.
"""
import math
import random
import time

import torch
import torch.nn.functional as F

from .common import model_device, save_csv, save_json, to_device, vlm_inputs

LORA_SUFFIXES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# ----------------------------------------------------------------------------- encoding
def encode_llm(tokenizer, messages, answer):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': answer}], tokenize=False)
    full = full.rstrip('\n')
    if not full.startswith(prompt):
        full = prompt + answer + (tokenizer.eos_token or '')
    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    full_ids = tokenizer(full, add_special_tokens=False)['input_ids']
    start = common_prefix(prompt_ids, full_ids)
    ids = torch.tensor([full_ids])
    return {'inputs': {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}, 'start': start}


def encode_vlm(processor, model, image, question, answer):
    prompt, _, inputs = vlm_inputs(processor, model, image, question, answer)
    _, _, prompt_inputs = vlm_inputs(processor, model, image, question)
    start = common_prefix(prompt_inputs['input_ids'][0].tolist(), inputs['input_ids'][0].tolist())
    return {'inputs': dict(inputs), 'start': start}


# ----------------------------------------------------------------------------- log-probs
def sequence_logprob(model, encoded):
    device = model_device(model)
    # Base weights are fp16 on GPU (LoRA weights fp32): cast pixel values to the base dtype.
    base_dtype = model.get_input_embeddings().weight.dtype
    inputs = to_device(encoded['inputs'], device, base_dtype)
    logits = model(**inputs).logits
    start = encoded['start']
    ids = inputs['input_ids']
    answer_logits = logits[:, start - 1:-1].float()
    targets = ids[:, start:]
    logp = torch.gather(F.log_softmax(answer_logits, dim=-1), 2, targets.unsqueeze(-1)).squeeze(-1)
    return logp.sum()


def lora_targets(model):
    names = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(s in name.lower() for s in ('vision', 'visual', 'connector', 'merger', 'lm_head')):
            continue
        if name.endswith(LORA_SUFFIXES):
            names.append(name)
    return names


def attach_lora(model, rank=16, alpha=32, dropout=0.05):
    from peft import LoraConfig, get_peft_model
    for p in model.parameters():
        p.requires_grad_(False)
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=lora_targets(model),
                        bias='none')
    model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print('LoRA trainable params: %d / %d (%.3f%%)' % (trainable, total, 100 * trainable / total), flush=True)
    return model, {'lora_rank': rank, 'lora_alpha': alpha, 'lora_dropout': dropout,
                   'trainable_params': trainable, 'total_params': total}


# ----------------------------------------------------------------------------- training
def train_dpo(model, pairs, encode, args, out_dir):
    """pairs: list of examples; encode(example, 'chosen'|'rejected') -> encoded dict."""
    device = model_device(model)
    print('Encoding %d preference pairs ...' % len(pairs), flush=True)
    data = [(encode(p, 'chosen'), encode(p, 'rejected')) for p in pairs]

    print('Computing reference log-probs (adapter disabled) ...', flush=True)
    model.eval()
    refs = []
    with torch.no_grad(), model.disable_adapter():
        for chosen, rejected in data:
            refs.append((sequence_logprob(model, chosen).item(), sequence_logprob(model, rejected).item()))

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.dpo_lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / args.grad_accum)
    total_steps = steps_per_epoch * args.dpo_epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * total_steps))) *
        max(0.0, (total_steps - s) / total_steps))
    use_scaler = device.type == 'cuda' and model.get_input_embeddings().weight.dtype == torch.float16
    scaler = torch.amp.GradScaler('cuda') if use_scaler else None
    rng = random.Random(args.seed)
    history = []
    step = 0
    start_time = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.dpo_epochs + 1):
        model.train()
        order = list(range(len(data)))
        rng.shuffle(order)
        stats = []
        for k, idx in enumerate(order):
            chosen, rejected = data[idx]
            ref_c, ref_r = refs[idx]
            pi_c = sequence_logprob(model, chosen)
            pi_r = sequence_logprob(model, rejected)
            margin = args.dpo_beta * ((pi_c - ref_c) - (pi_r - ref_r))
            loss = -F.logsigmoid(margin) / args.grad_accum
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            stats.append((loss.item() * args.grad_accum, float(margin.item() > 0), margin.item(),
                          (pi_c.item() - ref_c), (pi_r.item() - ref_r)))
            if (k + 1) % args.grad_accum == 0 or k + 1 == len(order):
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                recent = stats[-args.grad_accum:]
                history.append({'epoch': epoch, 'step': step,
                                'loss': round(sum(s[0] for s in recent) / len(recent), 5),
                                'reward_accuracy': round(sum(s[1] for s in recent) / len(recent), 4),
                                'reward_margin': round(sum(s[2] for s in recent) / len(recent), 5),
                                'chosen_logratio': round(sum(s[3] for s in recent) / len(recent), 4),
                                'rejected_logratio': round(sum(s[4] for s in recent) / len(recent), 4),
                                'lr': scheduler.get_last_lr()[0]})
        epoch_loss = sum(s[0] for s in stats) / len(stats)
        epoch_acc = sum(s[1] for s in stats) / len(stats)
        print('epoch %d: loss=%.4f reward_acc=%.3f' % (epoch, epoch_loss, epoch_acc), flush=True)
    model.eval()
    info = {'pairs': len(data), 'epochs': args.dpo_epochs, 'beta': args.dpo_beta, 'lr': args.dpo_lr,
            'grad_accum': args.grad_accum, 'optimizer_steps': step,
            'train_seconds': round(time.perf_counter() - start_time, 1)}
    if device.type == 'cuda':
        info['peak_train_allocated_mib'] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
    save_csv(out_dir / 'dpo_history.csv', history)
    plot_history(history, out_dir / 'dpo_curves.png')
    return info


def plot_history(history, path):
    if not history:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps = [h['step'] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(steps, [h['loss'] for h in history], color='#3367d6')
    axes[0].set_title('DPO loss')
    axes[1].plot(steps, [h['reward_accuracy'] for h in history], color='#0b8043')
    axes[1].set_title('reward accuracy')
    axes[1].set_ylim(-0.05, 1.05)
    axes[2].plot(steps, [h['chosen_logratio'] for h in history], label='chosen', color='#0b8043')
    axes[2].plot(steps, [h['rejected_logratio'] for h in history], label='rejected', color='#c53929')
    axes[2].set_title('log pi/ref')
    axes[2].legend()
    for ax in axes:
        ax.set_xlabel('optimizer step')
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
