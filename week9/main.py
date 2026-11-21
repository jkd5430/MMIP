"""MMIP Week 9: multimodal multi-turn customer-service chatbot with structured-output routing."""
import argparse
import os
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description='MMIP Week 9 – NovaHome routing chatbot')
    p.add_argument('task', nargs='?', default='help', choices=[
        'help', 'environment', 'prepare', 'smoke', 'train_b', 'train_d', 'bench', 'part3', 'serve', 'report', 'all'])
    p.add_argument('--device', default='auto', help='auto, cpu, cuda:0')
    p.add_argument('--dtype', default='auto', choices=['auto', 'float32', 'float16', 'bfloat16'],
                   help='inference dtype; auto = bf16 on Ampere+, fp32 on RTX 20xx')
    p.add_argument('--train-dtype', default='float16', choices=['float16', 'float32', 'bfloat16'],
                   help='frozen base weights during LoRA training (LoRA weights are always fp32)')
    p.add_argument('--vlm', default='Qwen/Qwen2-VL-2B-Instruct')
    p.add_argument('--min-pixels', type=int, default=64 * 28 * 28)
    p.add_argument('--max-pixels', type=int, default=256 * 28 * 28, help='<=256 visual tokens per image')
    p.add_argument('--max-images', type=int, default=4)
    p.add_argument('--max-new-tokens', type=int, default=320)
    p.add_argument('--train-size', type=int, default=800)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--sft-epochs', type=int, default=2)
    p.add_argument('--sft-lr', type=float, default=2e-4)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--lora-r', type=int, default=16)
    p.add_argument('--image-encoder', default='clip', choices=['clip', 'simple'])
    p.add_argument('--backends', default='d,a,c,b,a_api,c_api', help='for bench, comma separated')
    p.add_argument('--backend', default='c', choices=['a', 'b', 'c', 'd', 'a_api', 'c_api'], help='for part3/serve')
    p.add_argument('--no-ocr', action='store_true', help='do not OCR uploaded images in the guard')
    p.add_argument('--gpu-watts', type=float, default=250.0, help='RTX 2080 Ti board power (cost assumption)')
    p.add_argument('--twd-per-kwh', type=float, default=4.0, help='electricity price assumption')
    p.add_argument('--limit', type=int, help='debug only: fewer samples / benchmark cases')
    p.add_argument('--output-dir', type=Path, default=root / 'results')
    p.add_argument('--hf-home', type=Path, default=root / 'data' / 'huggingface')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    args = p.parse_args()
    args.root = root
    os.environ.setdefault('HF_HOME', str(args.hf_home))
    os.environ.setdefault('USE_TF', '0')
    os.environ.setdefault('USE_FLAX', '0')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from code.common import environment, load_env, save_json
    load_env(root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.task == 'help':
        p.print_help()
        print('\n典型流程: environment -> prepare -> smoke -> train_d -> train_b -> bench -> part3 -> report -> serve')
        return
    if args.task == 'environment':
        save_json(args.output_dir / 'environment.json', environment(args))
        return
    tasks = ['prepare', 'train_d', 'train_b', 'bench', 'part3', 'report'] if args.task == 'all' else [args.task]
    for task in tasks:
        print('\n===== %s =====' % task, flush=True)
        if task == 'prepare':
            from code.data import prepare
            prepare(args)
        elif task == 'smoke':
            from code.smoke import run
            run(args)
        elif task == 'train_d':
            from code.system_one import train
            train(args)
        elif task == 'train_b':
            from code.sft import train
            train(args)
        elif task == 'bench':
            from code.evaluate import run
            run(args, [b.strip() for b in args.backends.split(',') if b.strip()])
        elif task == 'part3':
            from code.part3 import run
            run(args)
        elif task == 'report':
            from code.report import run
            run(args)
        elif task == 'serve':
            from code.server import serve
            serve(args)


if __name__ == '__main__':
    main()
