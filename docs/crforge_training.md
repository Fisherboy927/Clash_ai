# Imitation training on the crforge rows

Trains `clashai/crforge_policy.py` on the private dataset of [crforge_data.md](crforge_data.md)
(`Fisherboy927/clash-crforge-il`). The model reads one seat's crforge v4 observation and mask, the
same inputs crforge's `LadderEnv` gives a policy, so it can be played in crforge's desktop app
(ONNX export) and fine-tuned there with RL.

**Data rule:** rows, checkpoints and ONNX files stay in `data/`, `runs/` (gitignored) and private
Hugging Face repos. Never commit or publish them.

## Model

- Header: elixir, time, towers, crowns, the hand (card, cost, form), next card and queue, deck and
  enemy cards seen, champion ability slots, own pending plays, the last 8 enemy plays.
- Board: the first 64 entity rows through a 2-layer transformer, mean + max pooled.
- Heads: one masked categorical over all actions, built like crforge's `examples/ppo.py`
  (wait, slot logit + tile logit given the slot's card, abilities), plus a win head.
- About 5.4M parameters (`configs/crforge_gpu.json`).

Fine-tuning with RL (PPO) in crforge starts from this model; the setup it needs is in
[crforge_rl.md](crforge_rl.md).

## Loss and splits

- `act`: wait or play, with wait rows weighted by `wait_keep_every` (10) since the labeller kept
  only every 10th wait row. `choice`: which action, given a play. `win`: who wins (decided battles).
- Dropped rows: label closed in the mask, inexpressible labels, rows where only the wait is open.
- Splits by IL_Replay shard: validation 48, test 49-51, train 0-47.

## Run on RunPod

1. GPU: one RTX 4090 (or any 24 GB Ampere+). Pick a pod with **16+ vCPUs**: the loader decompresses
   the chunks on the CPU and is likely the bottleneck.
2. Template: RunPod PyTorch (Python 3.12, CUDA 12.x). Volume: **40 GB** at `/workspace`.
3. Set `HF_TOKEN` (read on the dataset, write on your own repos) in the pod's environment, best as
   a RunPod secret (`hf_token`) and the pod variable `HF_TOKEN={{ RUNPOD_SECRET_hf_token }}`. Then
   in the web terminal, inside `tmux`:
   ```bash
   curl -fsSL https://raw.githubusercontent.com/fisherboy927/clash_ai/main/scripts/runpod_crforge.sh | bash
   ```
4. Outputs in `/workspace/clash_runs/crforge_il/`: `train.log`, `train_log.json`,
   `metrics_test.json`, `best.pt`, `model.onnx`; the same files are uploaded to the private model
   repo `Fisherboy927/clash-crforge-policy` (`UPLOAD=0` to skip).

`best.pt` is the epoch with the lowest validation policy loss (act + choice); the win loss is left
out because the win head overfits. Rerunning the script resumes after the last finished epoch; an
epoch cut short by `max_hours` runs again from its start. For the 8-epoch run, set
`CONFIG=configs/crforge_gpu_8ep.json`; it writes to `crforge_il_8ep/`, next to the first run.

## Run locally

```bash
python -m clashai.crforge_data --out data/crforge_smoke --shards 0,48,49 --max-chunks 1   # HF_TOKEN
python -m clashai.crforge_train --config configs/crforge_smoke_cpu.json                   # 40 steps
python -m clashai.crforge_train --config configs/crforge_smoke_cpu.json --eval-only --split test
python -m clashai.crforge_export --checkpoint runs/crforge_smoke/best.pt --out runs/crforge_smoke/model.onnx \
  --check-chunk data/crforge_smoke/part-000049-s0/chunk-0000.npz
```

## Play it in crforge

On crforge 983fe222 with the tables of 17.456.261210:

```bash
./gradlew :desktop:run -Pcrforge.dataVersion=17.456.261210 \
  --args="--model /path/to/model.onnx --model-deck Knight,Archer,Musketeer,Giant,MiniPekka,Fireball,Arrows,Zap --model-sample"
./gradlew :desktop:test --tests 'org.crforge.desktop.model.ModelOpponentTest' \
  -Pcrforge.dataVersion=17.456.261210 -Pcrforge.modelFile=/path/to/model.onnx   # headless battle
```

The model was trained on many decks; `--model-deck` picks the one it plays (or export with
`--deck`). `--model-sample` draws from its probabilities; the most likely choice is nearly always
the wait.
