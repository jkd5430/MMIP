"""MMIP Week 10 — RAG / VideoRAG / RAG evaluation / GraphRAG.

python main.py environment
python main.py download                 # BGE-M3, BGE reranker, CLIP, Whisper -> data/models
python main.py corpus                   # Part 1: fetch zh-tw Wikipedia articles (AI / CV / medical imaging)
python main.py qa                       # Part 1: self-made QA knowledge base + evaluation set
python main.py tune                     # Part 1 adv.: chunk / overlap / top-k grid + retrieval modes + e2e check
python main.py prompting                # Part 1 adv.: compare 8 prompting pipelines
python main.py part3                    # Part 3: RAGAS evaluation of the Part 1 system
python main.py video_ingest             # Part 2: index data/videos (ASR, frames, CLIP, K-means, captions)
python main.py video_qa_draft           # Part 2/3: draft video QA benchmark for you to check
python main.py video_eval               # Part 3 adv.: evaluate VideoRAG
python main.py graph_build              # Part 4: paper -> knowledge graph (+ communities)
python main.py graph_eval               # Part 4: benchmark No-RAG / naive RAG / GraphRAG local / global / hybrid
python main.py rag_demo / video_demo    # scripted multi-turn demos (evidence for the basic items)
python main.py report                   # results/report.md + figures
python main.py serve                    # web UI at http://127.0.0.1:8010
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from code.common import RESULTS, environment, load_env, save_json, setup_hf  # noqa: E402

MODELS = [('BAAI/bge-m3', ['*.json', '*.bin', '*.model', '*.txt']),
          ('BAAI/bge-reranker-v2-m3', ['*.json', '*.safetensors', '*.model', '*.txt']),
          ('openai/clip-vit-base-patch32', ['*.json', '*.bin', '*.txt']),
          ('openai/whisper-medium', ['*.json', '*.safetensors', '*.txt'])]


def download(args):
    from huggingface_hub import snapshot_download
    for repo, pat in MODELS:
        p = snapshot_download(repo, local_dir=str(ROOT / 'data' / 'models' / repo.split('/')[1]), allow_patterns=pat,
                              ignore_patterns=['onnx/*', 'colbert*', 'sparse*', 'imgs/*', '1_Pooling/*'])
        print(repo, '->', p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task')
    ap.add_argument('--workers', type=int, default=4, help='parallel LLM calls (LM Studio serves 2 at a time)')
    ap.add_argument('--n-eval', type=int, default=60)
    ap.add_argument('--n-dialog', type=int, default=20)
    ap.add_argument('--kb-passages', type=int, default=260)
    ap.add_argument('--n-single', type=int, default=None, help='subset size for prompting / e2e (default: all)')
    ap.add_argument('--ctx-budget', type=int, default=2600, help='max retrieved characters per turn when tuning')
    ap.add_argument('--pipelines', default='P1_raw_basic,P3_rewrite_grounded,P4_multiquery_grounded,'
                                           'P5_stepback_grounded,P7_rewrite_cot,P8_rewrite_rerank_grounded',
                    help='all 8: add P2_concat_basic,P6_hyde_grounded')
    ap.add_argument('--e2e', action='store_true', help='tune: also confirm the top settings end-to-end with the LLM')
    ap.add_argument('--videos', default=str(ROOT / 'data' / 'videos'))
    ap.add_argument('--caption-backend', default='gemini', choices=['gemini', 'none'])
    ap.add_argument('--paper', default=str(ROOT / 'data' / 'paper' / 'videorag_2501.05874.pdf'))
    ap.add_argument('--video-demo', default=None, help='JSON list of conversations for video_demo')
    ap.add_argument('--port', type=int, default=8010)
    ap.add_argument('--host', default='127.0.0.1')
    args = ap.parse_args()
    load_env(ROOT)
    setup_hf()
    t = args.task
    if t == 'environment':
        info = environment()
        save_json(RESULTS / 'environment.json', info)
        print(info)
    elif t == 'download':
        download(args)
    elif t == 'corpus':
        from code import wiki
        wiki.build_corpus(args)
    elif t == 'qa':
        from code import qa_gen
        qa_gen.build(args)
    elif t == 'tune':
        from code import experiments
        experiments.tune_retrieval(args)
        if args.e2e:
            args.n_single = args.n_single or 20
            args.n_dialog = min(args.n_dialog, 4)
            experiments.confirm_e2e(args)
    elif t == 'prompting':
        from code import experiments
        args.n_single = args.n_single or 20
        args.n_dialog = min(args.n_dialog, 4)
        experiments.prompting(args)
    elif t == 'part3':
        from code import experiments
        args.n_single = args.n_single or 30
        args.n_dialog = min(args.n_dialog, 10)
        experiments.part3(args)
    elif t == 'video_ingest':
        from code import video_ingest
        video_ingest.ingest_all(args)
    elif t == 'video_qa_draft':
        from code import video_eval
        video_eval.draft_benchmark(args)
    elif t == 'video_eval':
        from code import video_eval
        video_eval.evaluate(args)
    elif t == 'graph_build':
        from code import graph_rag
        graph_rag.build(args)
    elif t == 'graph_eval':
        from code import graph_rag
        graph_rag.evaluate(args)
    elif t == 'rag_demo':
        from code import report
        report.rag_demo(args)
    elif t == 'video_demo':
        from code import report
        report.video_demo(args)
    elif t == 'demo_videos':
        from code import demo_videos
        demo_videos.build()
    elif t == 'report':
        from code import report
        report.build(args)
    elif t == 'serve':
        from code import server
        server.serve(args)
    else:
        ap.error('unknown task %s' % t)


if __name__ == '__main__':
    main()
