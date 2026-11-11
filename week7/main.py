"""MMIP Week 7: LLM / VLM / DPO homework. Run with the mmip_w7 conda env (see README / requirements.txt)."""
import argparse
import os
from pathlib import Path

TASKS = ['all', 'prepare', 'a', 'a1', 'a2', 'a3', 'a4', 'a6', 'b', 'c', 'c_llm', 'c_vlm',
         'judge', 'report', 'smoke', 'environment']


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be >= 1')
    return value


def load_local_environment(root):
    """Reads week7/.env (GEMINI_API_KEY / GEMINI_MODEL); real environment variables win."""
    path = Path(root) / '.env'
    if not path.exists():
        return
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        name, value = line.split('=', 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def main():
    root = Path(__file__).resolve().parent
    load_local_environment(root)
    os.environ.setdefault('HF_HOME', str(root / 'data' / 'huggingface'))
    os.environ.setdefault('USE_TF', '0')
    os.environ.setdefault('USE_FLAX', '0')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from code.common import LLM_DEFAULT, VLM_DEFAULTS

    parser = argparse.ArgumentParser(description='MMIP Week 7')
    parser.add_argument('task', nargs='?', default='all', choices=TASKS)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=Path, default=root / 'results')
    parser.add_argument('--limit', type=positive, help='items per benchmark; debug only')
    parser.add_argument('--llm', default=LLM_DEFAULT)
    parser.add_argument('--max-new-tokens', type=positive, default=256)
    parser.add_argument('--vlms', nargs='+', default=VLM_DEFAULTS)
    parser.add_argument('--vlm-max-new-tokens', type=positive, default=96)
    parser.add_argument('--vlm-dtype', choices=['fp16', 'fp32'], default='fp16',
                        help='use fp32 if a VLM outputs empty/garbled text in fp16 on Turing GPUs')
    parser.add_argument('--gemini-model', default=os.getenv('GEMINI_MODEL'))
    parser.add_argument('--dpo-llm', default=LLM_DEFAULT)
    parser.add_argument('--dpo-vlm', default=VLM_DEFAULTS[1])
    parser.add_argument('--dpo-epochs', type=positive, default=3)
    parser.add_argument('--dpo-lr', type=float, default=5e-5)
    parser.add_argument('--dpo-beta', type=float, default=0.1)
    parser.add_argument('--grad-accum', type=positive, default=4)
    parser.add_argument('--lora-rank', type=positive, default=16)
    parser.add_argument('--dpo-max-new-tokens', type=positive, default=160)
    args = parser.parse_args()

    from code.common import save_json, environment, setup
    setup(args)
    if args.task == 'environment':
        save_json(args.output_dir / 'environment.json', environment(args))
        return
    if args.task == 'smoke':
        from code.smoke import run
        run(args)
        return
    groups = {
        'all': ['prepare', 'a1', 'a2', 'a3', 'a4', 'a6', 'b', 'c_llm', 'c_vlm', 'judge', 'report'],
        'a': ['a1', 'a2', 'a3', 'a4', 'a6'],
        'c': ['c_llm', 'c_vlm'],
    }
    for task in groups.get(args.task, [args.task]):
        print('\n===== %s =====' % task, flush=True)
        if task == 'prepare':
            from code.prepare import run
            run(args)
        elif task.startswith('a'):
            from code.llm_tasks import run
            run(args, task)
        elif task == 'b':
            from code.vlm_tasks import run
            run(args)
        elif task == 'c_llm':
            from code.dpo_tasks import run_llm
            run_llm(args)
        elif task == 'c_vlm':
            from code.dpo_tasks import run_vlm
            run_vlm(args)
        elif task == 'judge':
            if not os.getenv('GEMINI_API_KEY'):
                print('GEMINI_API_KEY 未設定：略過商用 LLM 評估（作業 A/B 的 Gemini 欄位會是空的）。', flush=True)
                continue
            from code.judge import judge_runs
            judge_runs(args)
        elif task == 'report':
            from code.report import run
            run(args)


if __name__ == '__main__':
    main()
