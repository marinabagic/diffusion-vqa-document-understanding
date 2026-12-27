#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"

run_dir=runs/qwen_direct
pidfile="$run_dir/worker.pid"
logfile="$run_dir/worker.log"
resultfile="$run_dir/result.txt"
predictions="$run_dir/validation_predictions.jsonl"
mkdir -p "$run_dir"

require_env() {
  if [[ -z ${VIRTUAL_ENV:-} || ! -x "$VIRTUAL_ENV/bin/python" ]]; then
    echo "Activate your existing virtual environment first" >&2
    exit 1
  fi
  if [[ ! -d data/docvqa ]]; then
    echo "Missing data/docvqa. Run this from the extracted revision_experiments folder." >&2
    exit 1
  fi
}

active() {
  [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null
}

case ${1:-start} in
  start)
    require_env
    if active; then
      echo "Qwen direct worker already active, PID $(cat "$pidfile")"
      exit 0
    fi
    echo pending >"$resultfile"
    nohup bash "$PWD/run_qwen_direct.sh" worker >"$logfile" 2>&1 </dev/null &
    echo $! >"$pidfile"
    echo "Started PID $(cat "$pidfile") on physical GPU 1. Check: bash run_qwen_direct.sh status"
    ;;
  worker)
    require_env
    trap 'code=$?; echo "exit $code at $(date --iso-8601=seconds)" >"$resultfile"; exit "$code"' EXIT
    export CUDA_VISIBLE_DEVICES=1
    export HF_HOME="$PWD/.cache/huggingface"
    export TOKENIZERS_PARALLELISM=false
    echo "[$(date --iso-8601=seconds)] Starting direct Qwen2.5-VL on physical GPU 1"
    echo "Using Python: $VIRTUAL_ENV/bin/python"
    echo "Smoke test: two DocVQA validation examples"
    "$VIRTUAL_ENV/bin/python" -u scripts/run_qwen_direct_docvqa.py \
      --dataset-dir data/docvqa --split validation --limit 2 \
      --output "$run_dir/smoke_predictions.jsonl"
    echo "[$(date --iso-8601=seconds)] Smoke test passed; starting full validation"
    "$VIRTUAL_ENV/bin/python" -u scripts/run_qwen_direct_docvqa.py \
      --dataset-dir data/docvqa --split validation --output "$predictions"
    echo "[$(date --iso-8601=seconds)] Full validation complete; scoring"
    export CUDA_VISIBLE_DEVICES=0
    "$VIRTUAL_ENV/bin/python" -u scripts/evaluate_predictions.py \
      --predictions "$predictions" --output "$run_dir/validation_metrics.json" \
      --rescale-with-baseline
    echo "[$(date --iso-8601=seconds)] Qwen direct baseline complete"
    ;;
  status)
    if active; then
      echo "Qwen direct worker active, PID $(cat "$pidfile")"
    else
      echo "Qwen direct worker inactive"
    fi
    [[ ! -f "$resultfile" ]] || { printf 'Result: '; cat "$resultfile"; }
    [[ ! -f "$run_dir/smoke_predictions.jsonl" ]] || echo "Smoke examples: $(wc -l <"$run_dir/smoke_predictions.jsonl") / 2"
    [[ ! -f "$predictions" ]] || echo "Validation predictions: $(wc -l <"$predictions") / 5349"
    [[ ! -f "$logfile" ]] || { echo 'Recent log:'; tr '\r' '\n' <"$logfile" | tail -n 12; }
    ;;
  logs)
    touch "$logfile"
    exec tail -n 40 -F "$logfile"
    ;;
  *)
    echo "Usage: bash run_qwen_direct.sh [start|status|logs]" >&2
    exit 2
    ;;
esac
