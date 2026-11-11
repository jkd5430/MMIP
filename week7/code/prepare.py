"""Builds every dataset used this week into week7/data (small enough to commit)."""
from .benchmarks import download_arc, download_pope, preference_prompts, real_items, synthetic_items
from .common import DATA, read_json, save_json

N_BENCH_REAL, N_DPO_TRAIN, N_DPO_TEST = 8, 25, 25


def run(args):
    bench_dir = DATA / 'vlm_benchmark'
    pope_dir = DATA / 'pope'
    # A: LLM benchmark lives in code (benchmarks.LLM_BENCHMARK); export a copy for readers.
    from .benchmarks import LLM_BENCHMARK
    save_json(DATA / 'llm_benchmark.json', LLM_BENCHMARK)

    # B + C(advanced): POPE (COCO val2014 images, yes/no object questions).
    manifest = DATA / 'pope_manifest.json'
    if manifest.exists():
        images = read_json(manifest)
    else:
        print('Downloading POPE (streaming) ...', flush=True)
        images = download_pope(pope_dir, N_BENCH_REAL + N_DPO_TRAIN + N_DPO_TEST)
        save_json(manifest, images)
    bench_imgs = images[:N_BENCH_REAL]
    dpo_train = images[N_BENCH_REAL:N_BENCH_REAL + N_DPO_TRAIN]
    dpo_test = images[N_BENCH_REAL + N_DPO_TRAIN:]

    items = synthetic_items(bench_dir)
    real = real_items(bench_imgs)
    import shutil
    for item in real:
        shutil.copy(pope_dir / item['image'], bench_dir / item['image'])
    save_json(DATA / 'vlm_benchmark.json', items + real)

    # C(advanced) VLM preference pairs: avoid hallucinated objects.
    pairs = []
    for img in dpo_train:
        for q in img['questions']:
            obj = q['object'] or 'object'
            yes = 'Yes, there is a %s in the image.' % obj
            no = 'No, there is no %s in the image.' % obj
            pairs.append({'image': img['image'], 'prompt': q['question'] + ' Answer yes or no.',
                          'chosen': yes if q['answer'] == 'yes' else no,
                          'rejected': no if q['answer'] == 'yes' else yes, 'answer': q['answer']})
    tests = [{'image': img['image'], 'question': q['question'] + ' Answer yes or no.', 'answer': q['answer'],
              'object': q['object']} for img in dpo_test for q in img['questions']]
    save_json(DATA / 'vlm_dpo_train.json', pairs)
    save_json(DATA / 'vlm_dpo_test.json', tests)

    # C(basic) prompts for the Traditional-Chinese preference data + general benchmark.
    train, test = preference_prompts()
    save_json(DATA / 'llm_dpo_prompts_train.json', train)
    save_json(DATA / 'llm_dpo_prompts_test.json', test)
    general = DATA / 'general_benchmark_arc_easy.json'
    if not general.exists():
        print('Downloading ARC-Easy ...', flush=True)
        save_json(general, download_arc(100, args.seed))
    summary = {'llm_benchmark': len(LLM_BENCHMARK), 'vlm_benchmark': len(items) + len(real),
               'vlm_dpo_pairs': len(pairs), 'vlm_dpo_test_questions': len(tests),
               'llm_dpo_train_prompts': len(train), 'llm_dpo_test_prompts': len(test),
               'general_benchmark': len(read_json(general))}
    save_json(args.output_dir / 'dataset_summary.json', summary)
    print(summary, flush=True)
