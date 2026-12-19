#!/usr/bin/env bash
# One-shot RunPod job: PPO fine-tuning of the 8-epoch imitation policy by self-play in crforge,
# then ONNX export and upload of the weights to a PRIVATE Hugging Face repo.
#
#   export HF_TOKEN=hf_...      # read on the dataset and the model repo, write on your own repos
#   curl -fsSL https://raw.githubusercontent.com/fisherboy927/clash_ai/main/scripts/runpod_ppo.sh | bash
#
# Pod: any CUDA GPU (the model is 5.4M parameters) and many vCPUs (16+): crforge steps the
# battles on JVM threads (config `threads`, `eval_threads`). Volume: 20 GB at /workspace.
# Everything lives under $WORK:
#   $WORK/clash_ai     repo clone (data/ and runs/ are symlinks to the two dirs below)
#   $WORK/crforge      crforge at $CRFORGE_COMMIT, built (env + game tables)
#   $WORK/clash_data   crforge_decks.json: the deck pool, from a few dataset chunks
#   $WORK/clash_runs   crforge_il_8ep/best.pt (the start), crforge_ppo/ (checkpoints, logs, ONNX)
# Rerunning resumes from crforge_ppo/last.pt.
#
# Env overrides: WORK, REPO_URL, BRANCH, CONFIG, DEVICE, HF_DATASET, HF_MODEL_REPO, INIT (path in
# the model repo of the imitation checkpoint), CRFORGE_COMMIT, DATA_VERSION, UPLOAD=0.
# The run is uploaded at exit even when training stops with an error.
# The decks and weights come from scraped replays: never push data/ or runs/ anywhere public.
set -euo pipefail

WORK="${WORK:-/workspace}"
REPO_URL="${REPO_URL:-https://github.com/fisherboy927/clash_ai.git}"
BRANCH="${BRANCH:-main}"
CONFIG="${CONFIG:-configs/crforge_ppo.json}"
DEVICE="${DEVICE:-cuda}"
HF_DATASET="${HF_DATASET:-Fisherboy927/clash-crforge-il}"
HF_MODEL_REPO="${HF_MODEL_REPO:-Fisherboy927/clash-crforge-policy}"
INIT="${INIT:-crforge_il_8ep/best.pt}"
CRFORGE_COMMIT="${CRFORGE_COMMIT:-983fe222}"
DATA_VERSION="${DATA_VERSION:-17.456.261210}"
UPLOAD="${UPLOAD:-1}"
REPO="$WORK/clash_ai"
CRFORGE="$WORK/crforge"
DATA="$WORK/clash_data"
RUNS="$WORK/clash_runs"
export HF_HOME="$WORK/hf_cache"
export HF_HUB_DISABLE_XET=1
mkdir -p "$DATA" "$RUNS" "$HF_HOME"
if [ -z "${HF_TOKEN:-}" ] && [ -n "${Hf_token:-}" ]; then export HF_TOKEN="$Hf_token"; fi
if [ -z "${HF_TOKEN:-}" ]; then echo "set HF_TOKEN (read access to $HF_DATASET and $HF_MODEL_REPO)"; exit 1; fi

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

# 2. JDK 21 and crforge (the env module and the game tables of the data version, from the CDN).
if ! java -version 2>&1 | grep -q 'version "21'; then
  log "installing JDK 21"
  export DEBIAN_FRONTEND=noninteractive  # no prompt; </dev/null keeps apt off the piped script
  apt-get update -qq </dev/null && apt-get install -y -qq openjdk-21-jdk-headless </dev/null
fi
if [ ! -d "$CRFORGE/.git" ]; then
  git clone https://github.com/voonhous/crforge "$CRFORGE"
fi
git -C "$CRFORGE" fetch -q origin
git -C "$CRFORGE" checkout -q "$CRFORGE_COMMIT"
if [ ! -d "$CRFORGE/env/build/install/env" ] || [ ! -d "$HOME/.crforge/tables/$DATA_VERSION" ]; then
  log "building crforge $CRFORGE_COMMIT (data version $DATA_VERSION)"
  (cd "$CRFORGE" && ./gradlew -q :env:installDist :tables:dataVersionTables \
    -Pcrforge.assetSource=cdn -Pcrforge.dataVersion="$DATA_VERSION")
fi

# 3. Python deps: the repo's, crforge's python package, and CUDA torch if the template lacks it.
PY="${PYTHON:-python3}"
export PIP_BREAK_SYSTEM_PACKAGES=1
"$PY" -m pip install -q -r requirements.txt
"$PY" -m pip install -q -e "$CRFORGE/python"
if [ "$DEVICE" = "cuda" ] && ! "$PY" - <<'PYEOF'
import sys
import numpy
import torch
major, minor = (int(x) for x in torch.__version__.split(".")[:2])
if not torch.cuda.is_available() or (major, minor) < (2, 6):
    sys.exit(1)
x = torch.ones(64, 64, device="cuda")
print("gpu check", float((x @ x).mean()), "numpy check", float(torch.from_numpy(numpy.ones(2)).sum()))
PYEOF
then
  log "installing pinned torch (template torch missing, too old, or without CUDA)"
  "$PY" -m pip install -q -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cu128
fi
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "cpus $(nproc), memory $(free -g | awk '/Mem:/ {print $2}') GB"
CRFORGE_INSTALL="$CRFORGE/env/build/install/env" "$PY" -m pytest -q tests || log "some tests failed (see above); continuing"

# 4. The imitation checkpoint to start from, and the deck pool.
INIT_PATH="runs/$INIT"
if [ ! -f "$INIT_PATH" ]; then
  log "downloading $HF_MODEL_REPO/$INIT"
  "$PY" -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('$HF_MODEL_REPO', '$INIT', local_dir='runs'))"
fi
DECKS="$("$PY" -c "import json; print(json.load(open('$CONFIG')).get('decks_file', 'data/crforge_decks.json'))")"
if [ ! -f "$DECKS" ]; then
  log "building the deck pool from $HF_DATASET"
  "$PY" -m clashai.crforge_decks --repo "$HF_DATASET" --out "$DECKS" --units 48
fi

# 5. Train (resumes from last.pt). Whatever happens from here, the run is uploaded at exit.
RUN_DIR="$("$PY" -c "import json; print(json.load(open('$CONFIG'))['run_dir'])")"
mkdir -p "$RUN_DIR"
upload() {
  if [ "$UPLOAD" != "1" ]; then return; fi
  log "uploading $RUN_DIR to $HF_MODEL_REPO (private)"
  RUN_DIR="$RUN_DIR" HF_MODEL_REPO="$HF_MODEL_REPO" "$PY" - <<'PYEOF' || log "upload failed"
import glob
import os
from huggingface_hub import HfApi
api = HfApi()
repo = os.environ["HF_MODEL_REPO"]
run = os.environ["RUN_DIR"]
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
if not api.model_info(repo).private:
    raise SystemExit(f"{repo} is not private: not uploading")
name = os.path.basename(os.path.normpath(run))
files = ["best.pt", "last.pt", "model.onnx", "train_log.jsonl", "eval_log.jsonl", "train.log", "export.log",
         "metadata.json"]
for path in sorted(glob.glob(os.path.join(run, "update_*.pt"))):
    files.append(os.path.basename(path))
for f in files:
    path = os.path.join(run, f)
    if os.path.exists(path):
        api.upload_file(path_or_fileobj=path, path_in_repo=f"{name}/{f}", repo_id=repo, repo_type="model")
        print("uploaded", f)
PYEOF
}
trap upload EXIT
log "training ($CONFIG)"
"$PY" -m clashai.crforge_ppo --config "$CONFIG" --install "$CRFORGE/env/build/install/env" \
  --tables "$HOME/.crforge/tables/$DATA_VERSION" --device "$DEVICE" --resume 2>&1 | tee -a "$RUN_DIR/train.log" \
  || log "training stopped with an error (see train.log); exporting and uploading what there is"

# 6. ONNX export of the best checkpoint (last.pt if no evaluation decided a game) for crforge's
# desktop app: one that names the pool's most seen deck (the desktop asks for a deck otherwise).
CHECKPOINT="$RUN_DIR/best.pt"
if [ ! -f "$CHECKPOINT" ]; then CHECKPOINT="$RUN_DIR/last.pt"; fi
read -r DECK SLOTS < <("$PY" -c "
import json
d = json.load(open('$DECKS'))['decks'][0]
print(','.join(d['cards']), ','.join(str(x) for x in d['slots']))")
"$PY" -m clashai.crforge_export --checkpoint "$CHECKPOINT" --out "$RUN_DIR/model.onnx" \
  --name "$(basename "$RUN_DIR")" --deck "$DECK" --deck-slots "$SLOTS" 2>&1 | tee "$RUN_DIR/export.log" \
  || log "ONNX export failed (see export.log); the checkpoints are still uploaded"
log "done: $REPO/$RUN_DIR (best.pt, model.onnx, eval_log.jsonl); uploading"
