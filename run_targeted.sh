#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
root=$PWD
export HF_HOME="$root/.cache/huggingface" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
base="$root/runs/targeted"
mkdir -p "$base/done"

case ${1:-start} in
  status)
    if flock -n "$base/.lock" true; then echo "Targeted worker inactive"; else echo "Targeted worker active"; fi
    if [[ -f "$base/deadline" ]]; then
      remaining=$(( $(cat "$base/deadline") - $(date +%s) ))
      if (( remaining > 0 )); then
        echo "Planning target: $((remaining/3600)) h left; no automatic stop"
      else
        echo "Planning target exceeded by $(((-remaining)/3600)) h; job continues"
      fi
    fi
    echo "Last result: $(cat "$base/result" 2>/dev/null || echo pending)"
    completed=$(find "$base/done" -type f | wc -l)
    echo "Completed stages: $completed/8 — $(find "$base/done" -type f -printf '%f ' 2>/dev/null)"
    for file in "$base"/*.log; do
      [[ -f "$file" ]] || continue
      echo "--- $(basename "$file") ---"
      tr '\r' '\n' <"$file" | tail -n 3
    done
    exit 0 ;;
  logs) exec tail -n 35 -F "$base/worker.log" ;;
  start)
    if [[ -z ${VIRTUAL_ENV:-} || ! -x "$VIRTUAL_ENV/bin/python" ]]; then
      echo "Activate the existing your existing virtual environment first" >&2
      exit 1
    fi
    if [[ -f runs/.lock ]] && ! flock -n runs/.lock true; then
      echo "The old run_all.sh worker is still active; stop it before this targeted run" >&2
      exit 1
    fi
    exec 9>"$base/.lock"
    flock -n 9 || { echo "Targeted worker already running"; exit 0; }
    if [[ ! -f "$base/deadline" ]]; then
      echo "$(( $(date +%s) + ${TARGET_HOURS:-96} * 3600 ))" >"$base/deadline"
    fi
    echo pending >"$base/result"
    nohup bash "$root/run_targeted.sh" worker </dev/null >>"$base/worker.log" 2>&1 &
    echo "Targeted worker PID $!. Check: bash run_targeted.sh status"
    exit 0 ;;
  worker) ;;
  *) echo "Usage: bash run_targeted.sh [start|status|logs]" >&2; exit 2 ;;
esac

finish() {
  rc=$?
  echo "exit $rc at $(date -Is)" >"$base/result"
  cat "$base/result"
}
trap finish EXIT
echo "[$(date -Is)] Targeted worker $$, advisory target $(date -d @$(cat "$base/deadline") -Is); no automatic stop"
[[ -d data/docvqa && -d data/visual7w ]] || {
  echo "Existing data/docvqa and data/visual7w are required. No downloads run here." >&2
  exit 1
}
python -c 'import torch, datasets, transformers; assert torch.cuda.device_count() >= 2; print("GPU check:", [torch.cuda.get_device_name(i) for i in range(2)])'

stage() {
  name=$1; shift
  if [[ -f "$base/done/$name" ]]; then
    echo "[$(date -Is)] SKIP $name (completed)"
    return 0
  fi
  echo "[$(date -Is)] START $name; log $base/$name.log"
  if "$@" >"$base/$name.log" 2>&1; then
    touch "$base/done/$name"
    echo "[$(date -Is)] DONE $name"
  else
    rc=$?
    echo "[$(date -Is)] FAILED $name (exit $rc); see $base/$name.log" >&2
    return "$rc"
  fi
}

stage dataset_report python scripts/report_datasets.py

# GPU 0: full DocVQA training/validation, then a matched Visual7W subset comparison.
(
  stage docvqa_diffusion env CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_diffusion.py docvqa \
    --run-tag reviewer_focused --seeds 13 29 47 --epochs 12 \
    --sampling-steps 250 --sweep-limit 128
  stage visual7w_diffusion env CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_diffusion.py visual7w \
    --run-tag reviewer_focused --seeds 13 --epochs 12 \
    --sampling-steps 2000 --eval-limit 1024 --sweep-limit 128
) &
gpu0=$!

# GPU 1: the matched Visual7W classifier and autoregressive baselines, followed by a document baseline.
(
  stage visual7w_classifier env CUDA_VISIBLE_DEVICES=1 python scripts/train_visual7w_baselines.py \
    --dataset-dir data/visual7w --baseline classifier \
    --output-dir runs/targeted/visual7w_classifier_seed13 --seed 13 --epochs 6 --batch-size 96
  stage visual7w_autoregressive env CUDA_VISIBLE_DEVICES=1 python scripts/train_visual7w_baselines.py \
    --dataset-dir data/visual7w --baseline autoregressive \
    --output-dir runs/targeted/visual7w_autoregressive_seed13 --seed 13 --epochs 6 --batch-size 16
  stage docvqa_layoutlmv3 env CUDA_VISIBLE_DEVICES=1 python scripts/train_layoutlmv3_docvqa.py \
    --dataset-dir data/docvqa --output-dir runs/targeted/docvqa_layoutlmv3_seed13 \
    --seed 13 --epochs 3 --train-batch-size 4 --eval-batch-size 8 \
    --gradient-accumulation 4 --max-length 512
) &
gpu1=$!

rc=0
wait "$gpu0" || rc=1
wait "$gpu1" || rc=1
if (( rc )); then
  echo "A stage failed. Check status and the individual stage logs." >&2
  exit 1
fi
stage visual7w_matching env CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_visual7w_subset.py
stage metrics bash scripts/evaluate_targeted.sh
echo "[$(date -Is)] Targeted experiments complete. Qwen is run separately on GPU 1."
