"""End-to-end check with tiny models and 3 items per benchmark. Results go to results/smoke (not homework results)."""
import copy

from .common import SMOKE_LLM, SMOKE_VLM


def run(args):
    from . import dpo_tasks, llm_tasks, prepare, report, vlm_tasks
    prepare.run(args)  # real datasets (cached after the first run)
    s = copy.copy(args)
    s.output_dir = args.output_dir / 'smoke'
    s.output_dir.mkdir(parents=True, exist_ok=True)
    s.limit = 3
    s.llm = s.dpo_llm = SMOKE_LLM
    s.vlms = [SMOKE_VLM]
    s.dpo_vlm = SMOKE_VLM
    s.dpo_epochs = 1
    s.max_new_tokens = 64
    s.dpo_max_new_tokens = 48
    steps = [('A deploy', lambda: llm_tasks.run(s, 'a1')),
             ('A benchmark fp16', lambda: llm_tasks.benchmark(s, ['baseline', 'cot'], 'fp16'))]
    if s.device.type == 'cuda':
        steps.append(('A nf4/int8', lambda: [llm_tasks.benchmark(s, ['baseline'], p) for p in ('nf4', 'int8')]))
    steps += [('B VLM', lambda: vlm_tasks.run(s)),
              ('C LLM DPO', lambda: dpo_tasks.run_llm(s)),
              ('C VLM DPO', lambda: dpo_tasks.run_vlm(s)),
              ('report', lambda: report.run(s))]
    failed = []
    for name, step in steps:
        print('\n##### smoke: %s #####' % name, flush=True)
        try:
            step()
        except Exception as error:
            import traceback
            traceback.print_exc()
            failed.append('%s: %r' % (name, error))
    print('\nSMOKE RESULT:', 'ALL OK' if not failed else 'FAILED -> ' + ' | '.join(failed), flush=True)
