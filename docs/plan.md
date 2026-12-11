# Clash AI: build plan (updated 2026-11-16)

Repo copy. Decision A is settled: IL_Replay, play-history only, no video. The GPU run has not happened. Decision B (private-server engine) is still open. Current state is in [CLAUDE.md](../CLAUDE.md).

Related: [project context](./project-context.md) · [research](./clash-royale-ai-research.md) · [FirstLight CR](./firstlight-cr.md)

## Status
- The first training run on Cochon123 is **stopped** until decision A below is made.

## Open decisions for Yizhou
- **A. Warm-up dataset**
  - [Cochon123](https://huggingface.co/datasets/Cochon123/clash-royale-replays): about 15k raw / 1,592 clean battles. Play events only.
  - [IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay): 252k replays, 17.8M actions. Same RoyaleAPI schema, plus card levels and tower HP. Already parsed by FirstLight.
  - Both are scraped from RoyaleAPI, so either is private use only.
  - Recommendation: IL_Replay (16× the raw Cochon123 files, ~158× the clean subset).
- **B. Use FirstLight's private-server engine (Null's Royale)?**
  - Yes:
    - Full board state for every replay (by re-running it in the engine).
    - An accurate simulator for RL; this is the setup behind FirstLight's Hall of Fame result.
  - No:
    - Train on play history only.
    - RL in a third-party simulator, which is less accurate.
  - Risk: it runs Supercell's code without permission. That's more legal exposure than the scraped data. Not legal advice.

## 0. Ground rules
- One deck first: Hog 2.6, the same deck as FirstLight's specialist.
- Live tests only in Training Camp, on a throwaway account.
- Never publish scraped data, or models trained on it. For anything public, retrain on video only.
- In parallel: write to Supercell asking for research access to replay data.

## 1. Data format
- Reuse FirstLight's V4 observation/action format and the `royaleapi_replay.py` parser ([architecture](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/architecture.md)).
- Action: wait/play, card, tile, tick. 20 ticks/s; 20-tick deploy delay.
- Observation: play history plus maskable board inputs (units, HP, projectiles).
- Done: the chosen dataset parses cleanly.

## 2. Warm-up model (decision A)
- **Without the engine:** a transformer over play history; board inputs masked.
- **With the engine:** re-run each replay to get full board state, as FirstLight does.
- Outputs: wait/play, card, tile, timing, plus a win-probability head.
- Done: beats simple baselines on held-out replays.

## 3. Perception (live play)
- YOLO detector (KataCR, Roboflow, our own labels) plus tracker.
- Readers for hand, elixir, timer and tower HP.
- Must fill the same observation format as training.
- Done: ≥0.9 mAP50; ≤100 ms per frame.

## 4. Control
- scrcpy capture; ADB/minitouch taps; screen calibration.
- Done: ≥95% of cards land on the intended tile; full loop ≤300 ms.

## 5. Video labeller
- Record our own games with taps logged.
- Model outputs card, tile and tick for both players.
- Done: ≥90% card accuracy, tile within one, timing within ±0.5 s.

## 6. Video collection
- Top-player footage: YouTube, Twitch, CRL, manually recorded in-game replays.
- Target 10k games, then 100k. Weight recent seasons more heavily.

## 7. Main training
- Continue from the warm-up model; shift the mix towards video.
- Weight examples by labeller confidence.
- Done: beats the warm-up model on a fixed held-out test set.

## 8. Live testing
- Training Camp matches with full logging.
- Done: >50% wins against the Training Camp bot.

## 9. RL / self-play (decision B)
- PPO self-play with opponent pools, starting from the imitation model ([FirstLight recipe](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/training_history.md)).
- Engine:
  - FirstLight's engine if B = yes.
  - Otherwise [RoyaleGym](https://github.com/RoyaleGym/RoyaleGym) or the [itzik123 engine](https://github.com/itzik123/ClashRoyaleAi).
- Evaluation rules:
  - Track opponent activity.
  - Watch replays.
  - Don't trust win rate alone; FirstLight's 80% against a passive opponent was misleading.
- Accept a model only if it wins paired A/B tests against the current one.

## Reusable from FirstLight (Apache-2.0 code)
- Replay parser and observation/action format.
- [Policy service](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/policy_service.md) and evaluator.
- IL and General checkpoints as baseline opponents (trained on scraped data, so private use only).

## Main risks
- Scraped data.
- Private-server engine.
- Noisy video labels.
- Balance patches.
- Supercell's terms: bans and legal exposure.

## Next
- Get decisions A and B, restart the warm-up run, and start steps 3–4 in parallel.
