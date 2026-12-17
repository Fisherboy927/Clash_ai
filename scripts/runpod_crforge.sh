#!/usr/bin/env bash
# One-shot RunPod job: imitation training of the crforge policy on the private crforge-labelled
# dataset, then test metrics, ONNX export, and upload of the weights to a PRIVATE Hugging Face repo.
#
#   export HF_TOKEN=hf_...      # read on the dataset, write on your own repos
#   curl -fsSL https://raw.githubusercontent.com/fisherboy927/clash_ai/main/scripts/runpod_crforge.sh | bash
#
# Everything lives on the persistent volume under $WORK (default /workspace, 40 GB or more):
#   $WORK/clash_ai          repo clone (data/ and runs/ are symlinks to the two dirs below)
#   $WORK/clash_data        crforge_il/: the dataset (~16.3 GB)
#   $WORK/clash_runs        crforge_il/: checkpoints, logs, metrics, model.onnx
# Rerunning resumes: the download skips finished files, training continues from the last finished
# epoch (last.pt), finished steps are skipped.
#
# Env overrides: WORK, REPO_URL, BRANCH, CONFIG, DEVICE, LOADER_WORKERS, HF_DATASET,
# HF_MODEL_REPO (where weights go, always private), UPLOAD=0 (keep weights on the volume only),
# FORCE_TRAIN=1.
# The rows come from scraped replays: never push data/ or runs/ anywhere public.
set -euo pipefail

WORK="${WORK:-/workspace}"
REPO_URL="${REPO_URL:-https://github.com/fisherboy927/clash_ai.git}"
BRANCH="${BRANCH:-main}"
CONFIG="${CONFIG:-configs/crforge_gpu.json}"
DEVICE="${DEVICE:-cuda}"
HF_DATASET="${HF_DATASET:-Fisherboy927/clash-crforge-il}"
HF_MODEL_REPO="${HF_MODEL_REPO:-Fisherboy927/clash-crforge-policy}"
UPLOAD="${UPLOAD:-1}"
REPO="$WORK/clash_ai"
DATA="$WORK/clash_data"
RUNS="$WORK/clash_runs"
export HF_HOME="$WORK/hf_cache"
mkdir -p "$DATA" "$RUNS" "$HF_HOME"
if [ -z "${HF_TOKEN:-}" ] && [ -n "${Hf_token:-}" ]; then export HF_TOKEN="$Hf_token"; fi
if [ -z "${HF_TOKEN:-}" ]; then echo "set HF_TOKEN (read access to $HF_DATASET)"; exit 1; fi

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

# 1. Clone or update the repo.
if [ -d "$REPO/.git" ]; then
  log "updating repo ($BRANCH)"
  git -C "$REPO" fetch origin "$BRANCH"
  git -C "$REPO" checkout "$BRANCH"
  git -C "$REPO" reset --hard "origin/$BRANCH"
else
  log "cloning $REPO_URL ($BRANCH)"
  git clone --branch "$BRANCH" "$REPO_URL" "$REPO"
fi
cd "$REPO"
for pair in "data:$DATA" "runs:$RUNS"; do
  name="${pair%%:*}"; target="${pair#*:}"
  if [ ! -L "$name" ]; then rm -rf "$name"; ln -s "$target" "$name"; fi
done

# 2. Python deps into the template's Python (keeps the image's CUDA torch if it is new enough and
# runs on this GPU).
PY="${PYTHON:-python3}"
export PIP_BREAK_SYSTEM_PACKAGES=1
"$PY" -m pip install -q -r requirements.txt
if [ "$DEVICE" = "cuda" ] && ! "$PY" - <<'EOF'
import sys, torch
major, minor = (int(x) for x in torch.__version__.split(".")[:2])
if not torch.cuda.is_available() or (major, minor) < (2, 6):
    sys.exit(1)
x = torch.ones(64, 64, device="cuda", dtype=torch.bfloat16)
print("gpu check", float((x @ x).float().mean()))
EOF
then
  log "installing pinned torch (template torch missing, too old, or without CUDA)"
  "$PY" -m pip install -q -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cu128
fi
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "cpus $(nproc), memory $(free -g | awk '/Mem:/ {print $2}') GB, disk free $(df -h "$WORK" | awk 'NR==2 {print $4}')"
"$PY" -m pytest -q tests || log "some tests failed (see above); continuing"

# 3. Download the dataset (resumable).
log "downloading $HF_DATASET"
"$PY" -m clashai.crforge_data --repo "$HF_DATASET" --out data/crforge_il --workers 16
du -sh data/crforge_il/ || true

# 4. Train (resumes after the last finished epoch).
RUN_DIR="$("$PY" -c "import json; print(json.load(open('$CONFIG'))['run_dir'])")"
mkdir -p "$RUN_DIR"
if [ ! -f "$RUN_DIR/TRAINING_DONE" ] || [ "${FORCE_TRAIN:-0}" = "1" ]; then
  WORKERS="${LOADER_WORKERS:-$(( $(nproc) > 14 ? 12 : $(nproc) - 2 ))}"
  log "training ($CONFIG, $WORKERS loader workers)"
  "$PY" -m clashai.crforge_train --config "$CONFIG" --device "$DEVICE" --loader-workers "$WORKERS" --resume \
    2>&1 | tee -a "$RUN_DIR/train.log"
  touch "$RUN_DIR/TRAINING_DONE"
fi

# 5. Test metrics (held-out IL_Replay shards 49-51).
log "evaluating on the test split"
"$PY" -m clashai.crforge_train --config "$CONFIG" --device "$DEVICE" --eval-only --split test \
  --out "$RUN_DIR/metrics_test.json" 2>&1 | tee "$RUN_DIR/eval.log" || log "test evaluation failed (see eval.log)"

# 6. ONNX export for crforge's desktop app, checked against torch on test rows.
CHECK_CHUNK="$(ls data/crforge_il/part-000049-s0/chunk-*.npz | head -1)"
"$PY" -m clashai.crforge_export --checkpoint "$RUN_DIR/best.pt" --out "$RUN_DIR/model.onnx" \
  --name "$(basename "$RUN_DIR")" --check-chunk "$CHECK_CHUNK" 2>&1 | tee "$RUN_DIR/export.log" \
  || log "ONNX export failed (see export.log); the checkpoint is still uploaded"

# 7. Weights to a PRIVATE Hugging Face model repo.
if [ "$UPLOAD" = "1" ]; then
  log "uploading to $HF_MODEL_REPO (private)"
  RUN_DIR="$RUN_DIR" HF_MODEL_REPO="$HF_MODEL_REPO" "$PY" - <<'EOF'
import os
from huggingface_hub import HfApi
api = HfApi()
repo = os.environ["HF_MODEL_REPO"]
run = os.environ["RUN_DIR"]
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
if not api.model_info(repo).private:
    raise SystemExit(f"{repo} is not private: not uploading")
files = ["best.pt", "model.onnx", "train_log.json", "metrics_test.json", "train.log", "eval.log", "export.log"]
name = os.path.basename(os.path.normpath(run))
for f in files:
    path = os.path.join(run, f)
    if os.path.exists(path):
        api.upload_file(path_or_fileobj=path, path_in_repo=f"{name}/{f}", repo_id=repo, repo_type="model")
        print("uploaded", f)
EOF
fi
log "done: $REPO/$RUN_DIR (metrics_test.json, model.onnx, best.pt)"
