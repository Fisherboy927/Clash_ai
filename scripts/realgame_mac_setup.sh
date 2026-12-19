#!/usr/bin/env bash
# Sets up real-game testing on a Mac (Apple Silicon): ClashRoyaleBuildABot from source with this repo's
# ClashAI policy, macOS ADB and a crforge model from the private Hugging Face repo.
# See docs/real_game.md. Run from anywhere:  bash scripts/realgame_mac_setup.sh
#
# Settings (environment variables):
#   BAB_DIR        where BuildABot goes            (default ~/ClashRoyaleBuildABot)
#   MODEL_FILE     file in the HF model repo       (default crforge_il_8ep/model.onnx)
#   DEVICE_SERIAL  ADB serial of the emulator      (default emulator-5554)
#   HF_TOKEN       Hugging Face read token (or run `hf auth login` first)
set -euo pipefail

CLASH_AI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BAB_DIR="${BAB_DIR:-$HOME/ClashRoyaleBuildABot}"
BAB_REPO="https://github.com/Pbatch/ClashRoyaleBuildABot.git"
BAB_COMMIT="e608fa5a4940b5d3096992fe44057e69584dc858"  # v2.0.0, the version the adapter was written against
ADB_VERSION="37.0.3"  # BuildABot's pinned version: with it in place, BuildABot skips its own (Linux-only) download
ADB_ZIP="platform-tools_r${ADB_VERSION}-darwin.zip"
HF_REPO="Fisherboy927/clash-crforge-policy"
MODEL_FILE="${MODEL_FILE:-crforge_il_8ep/model.onnx}"
DEVICE_SERIAL="${DEVICE_SERIAL:-emulator-5554}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "warning: this script is for macOS; continuing anyway" >&2
fi
for tool in git curl unzip; do
  command -v "$tool" >/dev/null || { echo "missing $tool" >&2; exit 1; }
done
if ! command -v uv >/dev/null; then
  echo "== installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "== BuildABot ($BAB_COMMIT) in $BAB_DIR"
if [[ ! -d "$BAB_DIR/.git" ]]; then
  git clone "$BAB_REPO" "$BAB_DIR"
fi
git -C "$BAB_DIR" fetch --quiet origin
git -C "$BAB_DIR" checkout --quiet "$BAB_COMMIT"

echo "== Python 3.12 environment"
cd "$BAB_DIR"
# BuildABot's uv.lock only covers Linux and Windows, so install from pyproject.toml instead of `uv sync`.
if [[ ! -x .venv/bin/python ]]; then
  uv venv --quiet -p 3.12 .venv
fi
uv pip install --quiet --python .venv/bin/python -e . onnxruntime huggingface_hub
# Make this repo's clashai package importable in that environment.
SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$CLASH_AI" > "$SITE/clashai_repo.pth"
.venv/bin/python -c "import clashai.realgame.buildabot_policy, clashroyalebuildabot, onnxruntime"

echo "== ADB $ADB_VERSION for macOS"
if grep -qs "Pkg.Revision=$ADB_VERSION" platform-tools/source.properties; then
  echo "already installed"
else
  TMP="$(mktemp -d)"
  curl -fL --progress-bar -o "$TMP/$ADB_ZIP" "https://dl.google.com/android/repository/$ADB_ZIP"
  # Check the zip against the SHA-1 Google lists for it.
  curl -fsSL -o "$TMP/repository.xml" "https://dl.google.com/android/repository/repository2-3.xml"
  .venv/bin/python - "$TMP/repository.xml" "$TMP/$ADB_ZIP" <<'PY'
import hashlib
import sys
import xml.etree.ElementTree as ET

listing, zip_path = sys.argv[1], sys.argv[2]
name = zip_path.rsplit("/", 1)[-1]
expected = None
for element in ET.parse(listing).iter():
    if not element.tag.endswith("complete"):
        continue
    url = None
    checksum = None
    for child in element:
        if child.tag.endswith("url"):
            url = (child.text or "").strip()
        elif child.tag.endswith("checksum"):
            checksum = (child.text or "").strip()
    if url == name:
        expected = checksum
if expected is None:
    sys.exit(f"{name} is not in Google's repository listing")
digest = hashlib.sha1()
with open(zip_path, "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
        digest.update(block)
if digest.hexdigest() != expected:
    sys.exit(f"{name}: SHA-1 {digest.hexdigest()}, expected {expected}")
print(f"{name}: SHA-1 ok")
PY
  unzip -q "$TMP/$ADB_ZIP" -d "$TMP"
  rm -rf platform-tools
  mv "$TMP/platform-tools" platform-tools
  rm -rf "$TMP"
fi
platform-tools/adb version | head -1

echo "== model $HF_REPO/$MODEL_FILE"
.venv/bin/python - "$HF_REPO" "$MODEL_FILE" <<'PY'
import sys

from huggingface_hub import hf_hub_download

path = hf_hub_download(sys.argv[1], sys.argv[2], local_dir="models")
print(path)
PY

echo "== config and launcher"
if [[ ! -f config.yaml ]]; then
  cat > config.yaml <<YAML
# Set bot.deck to the 8 cards of the deck you play with in the game (BuildABot names, e.g. baby_dragon).
bot:
  auto_start_game: False  # never start ladder battles; start Training Camp battles by hand
  load_deck: False
adb:
  device_serial: $DEVICE_SERIAL
YAML
  echo "wrote config.yaml"
else
  echo "config.yaml exists, left as it is (keep bot.auto_start_game False)"
fi
cat > run_clashai.py <<PY
"""Starts BuildABot with the ClashAI policy (written by Clash_ai/scripts/realgame_mac_setup.sh).

CLASHAI_MODEL: the ONNX model (default models/${MODEL_FILE}).
Each battle's observations and choices are saved in debug/clashai/.
"""

import os

from clashai.realgame.buildabot_policy import ClashAIPolicy
from clashroyalebuildabot.cli import main

if __name__ == "__main__":
    model = os.environ.get("CLASHAI_MODEL", "models/${MODEL_FILE}")
    main(policy=ClashAIPolicy(model))
PY

echo
echo "Done. Next: start the emulator, set bot.deck in $BAB_DIR/config.yaml, then:"
echo "  cd $BAB_DIR && platform-tools/adb devices && .venv/bin/python run_clashai.py"
