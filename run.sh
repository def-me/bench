#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUN_FINETUNE=false
FORCE=false
for arg in "$@"; do
    case "$arg" in
        --finetune) RUN_FINETUNE=true ;;
        --force)    FORCE=true ;;
    esac
done

read -r MANIFEST_PATH OUT_DIR < <(python -c '
import yaml
from pathlib import Path
w = Path(yaml.safe_load(open("config.yaml"))["work_dir"])
print(w / "manifest.csv", w / "results")
')

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
    mapfile -t GPUS < <(
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | sort -t',' -k2 -n \
        | awk -F',' '{gsub(/ /,"",$1); print $1}'
    )
fi

TOTAL_STEPS=3
if $RUN_FINETUNE; then
    TOTAL_STEPS=5
fi
STEP=0
pids=()

run_step() {
    local label="$1"
    shift
    STEP=$((STEP + 1))
    local start_ts=$SECONDS
    echo ""
    echo "------------------------------------------------------------"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${STEP}/${TOTAL_STEPS}] ${label}"
    echo "------------------------------------------------------------"
    "$@"
    local elapsed=$((SECONDS - start_ts))
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${STEP}/${TOTAL_STEPS}] Done (${elapsed}s)"
}

run_parallel() {
    local mode="$1"
    local suffix="features.npz"
    [[ "$mode" == "finetune" ]] && suffix="finetune_preds.npz"

    STEP=$((STEP + 1))
    local start_ts=$SECONDS
    mkdir -p logs
    echo ""
    echo "------------------------------------------------------------"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${STEP}/${TOTAL_STEPS}] Parallel ${mode} (GPUs: ${GPUS[*]})"
    echo "------------------------------------------------------------"

    local scripts=(src/run_brainiac.py src/run_brainsegfounder.py src/run_anatcl.py)
    local names=(brainiac brainsegfounder anatcl)
    local tags=(brainiac brainsegfounder anatcl_local_f0)
    pids=()

    for i in "${!scripts[@]}"; do
        local target="${OUT_DIR}/${tags[$i]}_${suffix}"
        if ! $FORCE && [[ -f "$target" ]]; then
            echo "  -> ${names[$i]} (${mode}) already exists (${target}), skipping."
            continue
        fi
        local gpu="${GPUS[$((i % ${#GPUS[@]}))]}"
        local log="logs/${names[$i]}_${mode}.log"
        echo "  -> ${names[$i]} (${mode}) on GPU ${gpu} | log: ${log}"
        CUDA_VISIBLE_DEVICES="$gpu" python -u "${scripts[$i]}" --mode "$mode" >"$log" 2>&1 &
        pids+=($!)
    done

    if [[ ${#pids[@]} -gt 0 ]]; then
        for pid in "${pids[@]}"; do
            wait "$pid"
        done
    fi
    pids=()

    local elapsed=$((SECONDS - start_ts))
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${STEP}/${TOTAL_STEPS}] Done (${elapsed}s)"
}

trap '[[ ${#pids[@]} -gt 0 ]] && kill "${pids[@]}" 2>/dev/null || true; echo ""; echo "[ERROR] Pipeline failed at step ${STEP}/${TOTAL_STEPS}. Check logs/." >&2' ERR

echo "Starting ABIDE II benchmark | GPUs (freest first): ${GPUS[*]} (finetune=${RUN_FINETUNE}, force=${FORCE})"

if $FORCE || [[ ! -f "$MANIFEST_PATH" ]]; then
    PREPARE_ARGS=()
    $FORCE && PREPARE_ARGS+=(--force)
    run_step "Prepare manifest & preprocess scans" python -u src/prepare_data.py "${PREPARE_ARGS[@]+"${PREPARE_ARGS[@]}"}"
else
    STEP=$((STEP + 1))
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${STEP}/${TOTAL_STEPS}] Found ${MANIFEST_PATH}, skipping preprocessing."
fi

run_parallel "extract"
run_step "Evaluate extracted features" python -u src/evaluate.py --only features

if $RUN_FINETUNE; then
    run_parallel "finetune"
    run_step "Evaluate fine-tuned models" python -u src/evaluate.py --only finetune
fi

echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All ${TOTAL_STEPS} steps finished."
