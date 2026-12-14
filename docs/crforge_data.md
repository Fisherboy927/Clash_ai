# crforge-labelled IL_Replay rows

Board-state + action rows for imitation learning, made by replaying IL_Replay battles in
[crforge](https://github.com/voonhous/crforge) (Apache-2.0) and labelling them with its
`ReplayLabeller`. Rows are in crforge's environment schema, so a model trained on them plays
crforge's `LadderEnv` directly (then RL self-play there).

**Data rule:** the rows come from scraped replays. They live only in `data/` (gitignored) and in a
**private** Hugging Face dataset. Never commit or publish them.

## How a battle is rebuilt (`clashai/crforge_convert.py`)

IL_Replay lacks the seed, account ids, data version and packed card items, so each battle is an
approximate reconstruction:

- Only Path of Legends and Ladder battles (about 90% of a shard); battles with the Mirror or Spirit
  Empress are dropped.
- Read on the tables of 17.456.261210 (crforge's examples). Other balance patches drift.
- Point: RoyaleAPI raw units, length mirrored: `(x, 31999 - y)`. Tick: `replay_tick_20hz` as
  the given tick (offsets -20..+10 tested; 0 fits elixir best).
- Deal: each side's account low word is searched until its opening deal fits its play order.
- Items: built as crforge's client builds them (checked exactly against `real_ladder`).
- Abilities: the champion's object id is found by stepping the battle to each ability tick.

Shard 0 (2026-12-14): 4,392 battles kept of 5,000 (490 not Ladder/PoL, 115 Mirror/Spirit
Empress), 336k commands: 85.7% labelled, 13.7% fall after the simulated battle ended (it drifted
to another finish), 4.1% labelled but closed in the mask, 81% of abilities found their unit.
About 28% of plays are flagged `point_unmatched` (labelled with the tile holding the point).
984k rows kept, 344 MB.

## Layout

Per unit `part-XXXXXX-sK/` (shard XXXXXX of IL_Replay, slice K of its 5000 replays):

- `chunk-NNNN.npz`: `observations` int32 [rows, 7024], `masks` uint8 [rows, 2307], `actions`,
  `ticks`, `seats`, `flags` (crforge's flag bits), `battle` (line in `battles.jsonl`)
- `battles.jsonl`: per battle: IL_Replay tag, result (for the team), `team_side`, crforge counts
- `metadata.json`: crforge's schema export (field names, action space), `summary.json`

Decisions every 5 ticks, two rows each (seat 0, seat 1). Every row labelled with a command is
kept, plus every 10th wait row (weight wait rows x10 when training).

## Make it

```bash
git clone https://github.com/voonhous/crforge ../crforge && cd ../crforge && git checkout 983fe222
./gradlew :env:installDist :tables:dataVersionTables -Pcrforge.assetSource=cdn \
  -Pcrforge.dataVersion=17.456.261210          # JDK 21; needs game-assets.clashroyaleapp.com
cd python && uv sync --extra dev && uv pip install pyarrow huggingface_hub && cd ../../Clash_ai
HF_HUB_DISABLE_XET=1 PYTHONPATH=. ../crforge/python/.venv/bin/python -m clashai.crforge_dataset \
  --install ../crforge/env/build/install/env --tables ~/.crforge/tables/17.456.261210 \
  --work data/crforge/v1 --shards 0-50 --slices 4 --workers 3 --repo <hf-user>/clash-crforge-il
```

Needs `HF_TOKEN` (write) and the hosts huggingface.co and us.aws.cdn.hf.co. About 0.35 s per battle
per core and ~2 GB RAM per worker; a shard is about 340 MB and 1M rows (51 shards: ~17 GB).
