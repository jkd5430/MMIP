"""MMIP Week 12 — Function Calling / ReAct AI Agent / Agent Skills / dynamic code generation.

python main.py environment
python main.py functions            # call all 11 functions once, save their returns (HW1-1, HW2-1 evidence)
python main.py hw1                  # HW1 basic: 3 tasks x 3 phrasings, ReAct with 5 functions (local LLM)
python main.py hw1_prompting        # HW1 adv.: 2 LLMs x 3 prompting styles on the same 9 questions
python main.py hw2                  # HW2 basic: stitching with 8 functions; fetch + process with 9 functions
python main.py hw2_cache            # HW2 adv.: with / without the 3 cache layers (speed, quality)
python main.py hw2_voice            # HW2 adv.: spoken conversation (TTS -> STT -> agent -> TTS), 3 turns
python main.py hw2_mic [file.m4a]   # HW2 adv.: same, from a real microphone recording split at pauses
python main.py hw3_claude           # HW3: test the 2 Agent Skills with Claude Code (headless)
python main.py hw3                  # HW3: image task with skills + self-written code; decision trace
python main.py shots                # render function returns / traces to PNG "screenshots" (Edge headless)
python main.py report               # results/report.md
python main.py serve                # web UI at http://127.0.0.1:8012 (chat, voice, tool console)
python main.py ask "問題" --set hw1 --style zeroshot --model local
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from code.common import RESULTS, environment, load_env, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task')
    ap.add_argument('question', nargs='?', default='')
    ap.add_argument('--set', default='hw1', help='hw1 / hw2 / hw2f / all / hw3')
    ap.add_argument('--style', default='zeroshot', help='zeroshot / fewshot / plan')
    ap.add_argument('--model', default='local', help='local / gemini')
    ap.add_argument('--models', default='local,gemini')
    ap.add_argument('--styles', default='zeroshot,fewshot,plan')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--no-llm-cache', action='store_true')
    ap.add_argument('--port', type=int, default=8012)
    args = ap.parse_args()
    load_env(ROOT)
    t = args.task
    if t == 'environment':
        info = environment()
        save_json(RESULTS / 'environment.json', info)
        print(json.dumps(info, ensure_ascii=False, indent=1))
    elif t == 'ask':
        from code import toolsets
        from code.agent import Agent
        from code import skills as sk
        reg = toolsets.get(args.set)
        extra = sk.CODE_GUIDE if args.set == 'hw3' else ''
        ag = Agent(reg, model=args.model, style=args.style, skills=sk.list_skills() if args.set == 'hw3' else None,
                   decision=args.set == 'hw3', extra=extra, use_llm_cache=not args.no_llm_cache,
                   on_step=lambda s: print('--- step %d ---\n%s\nObservation: %s\n' % (
                       s['i'], s['raw'], (s.get('observation') or '')[:400]), flush=True))
        tr = ag.run(args.question)
        print('=== FINAL ===\n' + str(tr['final']))
        print({k: tr[k] for k in ('n_steps', 'llm_live_s', 'tool_s', 'in_tokens', 'out_tokens', 'tools_used')})
    elif t == 'functions':
        from code import experiments
        experiments.functions_demo(args)
    elif t == 'hw1':
        from code import experiments
        experiments.hw1(args)
    elif t == 'hw1_prompting':
        from code import experiments
        experiments.hw1_prompting(args)
    elif t == 'hw2':
        from code import experiments
        experiments.hw2(args)
    elif t == 'hw2_cache':
        from code import experiments
        experiments.hw2_cache(args)
    elif t == 'hw2_voice':
        from code import experiments
        experiments.hw2_voice(args)
    elif t == 'hw2_mic':
        from code import experiments
        experiments.hw2_mic(args)
    elif t == 'hw3_claude':
        from code import hw3
        hw3.claude_code_test(args)
    elif t == 'hw3':
        from code import hw3
        hw3.run(args)
    elif t == 'shots':
        from code import shots
        shots.render_all(args)
    elif t == 'report':
        from code import report
        report.build(args)
    elif t == 'serve':
        from code import server
        server.serve(args.port)
    else:
        ap.error('unknown task %s' % t)


if __name__ == '__main__':
    main()
