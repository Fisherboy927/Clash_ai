# Warm-up model: status (2026-11-16)

**No model results yet.** The training run is prepared for RunPod; nothing has been trained beyond a pipeline check.

## Data (VanguardX101/IL_Replay)
- Kept 249,505 of 252,238 battles (98.9%) and 16.96M card plays, plus 0.85M ability activations.
- Dropped 2,280 with fewer than 12 plays, 389 where one side had fewer than 5, 41 with no actions, and 23 with a suspect board orientation.
- 83% of battles are Ranked; the rest are other 1v1 modes.
- Splits are by battle, because the dataset has no dates or player IDs:
  - train: 224k battles, 32.5M tokens
  - test_shard (last 3 shards): 10.7k battles
  - test_random: 9.5k battles
  - val: 4.9k battles
- The "team" side wins 63%. Training uses both players' perspectives, so the win labels are balanced overall.

## Model and run
- ~15.4M-parameter play-history transformer. It predicts wait/play, card, tile, time until the next play, and win probability; board inputs are masked.
- Run on RunPod: one RTX 4090, PyTorch template, 20 GB `/workspace` volume (about 3 GB used). One command: see the README in [PR #1](https://github.com/Fisherboy927/Clash_ai/pull/1).
- Expected on a 4090: about 10 min download and preprocessing, 30–50 min training (15 epochs), 5 min evaluation. This is an estimate from FLOPs, not a measurement. An L4 should take about twice as long; training stops at 2 h.

## Pipeline check (smoke only, not results)
- The full RunPod script ran end to end on the CPU VM: fresh download with checksums verified, preprocessing, 3 training steps, evaluation, and results files written.
- The 3-step metrics are meaningless and were not kept.
- Baseline numbers from that check, on held-out battles:
  - random legal card: about 24% top-1
  - most frequent legal card given the opponent's last card: about 31%
  - most frequent tile for the card and opponent's lane: about 23% within one tile
  - timing baseline: 2.9 s mean error
  - logistic win model: AUC 0.53

## Limits to expect
- No board state, so win probability from play history alone will be weak.
- No time split or player split is possible on this dataset.
