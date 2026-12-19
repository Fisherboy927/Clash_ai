# Real-game testing on a Mac

A crforge-trained ONNX model plays Clash Royale on an Android emulator. ClashRoyaleBuildABot
(MIT, pinned to v2.0.0) reads the screen over ADB and taps the plays; `clashai/realgame` turns
what it reads into crforge's v4 observation and runs the model every 250 ms.

Rules: Training Camp only, on a throwaway Google account and Supercell ID. Using a bot breaks
Supercell's terms of service, so the account can be banned.

## 1. Emulator

Android Studio, Device Manager, new phone device:

- System image: an **arm64** image with **Google Play** (e.g. API 34).
- Advanced settings: resolution 720x1280, 4 CPU cores, 4 GB RAM.

Start it, install Clash Royale from the Play Store, sign in with the throwaway accounts.

MuMu Player Pro should also work (not tried): its Tools menu, "Open ADB", shows the port; use
`DEVICE_SERIAL=127.0.0.1:<port>` below.

## 2. Setup

Needs a Hugging Face read token for the private model repo.

```bash
git clone https://github.com/Fisherboy927/Clash_ai.git
cd Clash_ai
HF_TOKEN=<token> bash scripts/realgame_mac_setup.sh
```

It puts BuildABot in `~/ClashRoyaleBuildABot` with Python 3.12, macOS ADB (BuildABot's own
installer only fetches the Linux one), the model in `models/`, a `config.yaml` and
`run_clashai.py`. Options: `MODEL_FILE` (file in the HF repo, default
`crforge_il_8ep/model.onnx`), `BAB_DIR`, `DEVICE_SERIAL` (default `emulator-5554`).

## 3. Deck

Set `bot.deck` in `~/ClashRoyaleBuildABot/config.yaml` to the 8 cards of your in-game deck
(BuildABot names, e.g. `baby_dragon`). The model reads the deck from there each battle.

## 4. Play

```bash
cd ~/ClashRoyaleBuildABot
platform-tools/adb devices        # the emulator must be listed
.venv/bin/python run_clashai.py   # opens the bot's page at http://127.0.0.1:8000
```

Start a Training Camp battle in the game by hand. Keep `bot.auto_start_game` False, or the bot
starts ladder battles. `CLASHAI_MODEL=<path>` runs another model.

Each battle is saved to `debug/clashai/*.npz`: observations, masks, the model's wait/slot
probabilities and the plays.

## What the screen can't show

Unit hit points and levels, projectiles and spells, exact positions, attack timers and buffs.
The adapter fills these in (full health, level 16, tile centres, moves from tracking units
across frames). To measure the effect offline on dataset rows:

```bash
python -m clashai.realgame.fidelity --model model.onnx --chunk <dataset chunk .npz> \
    --game-data ~/ClashRoyaleBuildABot/clashroyalebuildabot/data/game_data.json --rows 4000
```
