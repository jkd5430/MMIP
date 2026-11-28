#!/usr/bin/env bash
# Runs every experiment after `python main.py qa` has produced data/qa/dataset_stats.json.
# LM Studio must be installed; the model is unloaded during the retrieval grid so BGE-M3 gets the GPU.
cd "$(dirname "$0")/.."
PY="$USERPROFILE/anaconda3/envs/mmip_week9/python.exe"
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
LOG=results/logs
mkdir -p $LOG
step() { echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG/pipeline.log; }
load_llm() { lms load qwen/qwen3-vl-8b --gpu max -c 8192 --parallel 2 --identifier qwen/qwen3-vl-8b -y > /dev/null 2>&1; }

while [ ! -f data/qa/dataset_stats.json ] || [ "$(wc -l < data/qa/eval_single.jsonl 2>/dev/null || echo 0)" -lt 10 ]; do sleep 30; done
step "qa done"
"$PY" main.py environment > $LOG/environment.log 2>&1

step "tune (LLM unloaded, embeddings on GPU)"
lms unload --all > /dev/null 2>&1
"$PY" main.py tune > $LOG/tune.log 2>&1
load_llm

step "prompting"
"$PY" main.py prompting > $LOG/prompting.log 2>&1
step "rag_demo"
"$PY" main.py rag_demo > $LOG/rag_demo.log 2>&1
step "part3"
"$PY" main.py part3 > $LOG/part3.log 2>&1
step "graph_build"
"$PY" main.py graph_build > $LOG/graph_build.log 2>&1
step "graph_eval"
"$PY" main.py graph_eval > $LOG/graph_eval.log 2>&1
step "video (demo corpus)"
"$PY" main.py video_qa_draft > $LOG/video_qa.log 2>&1
"$PY" main.py video_demo > $LOG/video_demo.log 2>&1
"$PY" main.py video_eval > $LOG/video_eval.log 2>&1
step "report"
"$PY" main.py report > $LOG/report.log 2>&1
step "all done"
