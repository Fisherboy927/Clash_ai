# RL fine-tuning (PPO self-play in crforge)

`clashai/crforge_ppo.py` fine-tunes the imitation policy ([crforge_training.md](crforge_training.md))
by playing crforge's Ladder battles. The loop follows crforge's `python/examples/ppo.py`; the model
and loss pieces are in `clashai/crforge_rl.py`.

**Data rule:** the deck pool, checkpoints and ONNX files come from scraped replays. They stay in
`data/`, `runs/` (gitignored) and private Hugging Face repos. Never commit or publish them.

## What it does

- **Start:** the 8-epoch imitation checkpoint (`crforge_il_8ep/best.pt` in the private model repo),
  rebuilt with dropout 0, plus a fresh value head. A frozen copy is the reference for the KL penalty.
- **Battles:** `envs_self` battles where the learner plays both seats, `envs_reference` against the
  frozen imitation policy, `envs_snapshot` against a past copy of the learner. Every `snapshot_every`
  updates the learner joins the snapshot pool (the imitation policy always stays in it).
- **Decks:** each side draws a real deck (cards and evolution/hero slots) from `data/crforge_decks.json`,
  made by `clashai/crforge_decks.py` from the dataset. Cards and towers at level 16 (almost every row
  of the dataset). All battles restart with new decks every `redeal_every` updates.
- **Reward:** +1 win, -1 loss, 0 draw, plus `shaping` x the change of the tower balance. Episodes cut
  short (fault or `max_ticks`) and episodes still running at a rollout's end bootstrap from the value.
- **Update:** GAE, then clipped PPO with a KL penalty to the imitation policy and no entropy bonus.
  The first `value_warmup_updates` updates train only the value head. Epochs stop early once the
  policy moves more than `target_kl` from the rollout policy. Policy and value gradients are
  clipped apart.
- **Evaluation:** every `eval_every` updates (not during the warm-up), `eval_envs` (256) battles
  against the imitation policy on fixed seeds and decks, each matchup played from both sides.
  Score = (wins + draws/2) / decided battles; the imitation policy scores about 0.5 against itself.
  `best.pt` is the best score, and `update_NNNNN.pt` is kept every `keep_every` updates in case
  the best pick was luck (256 games: about +-0.03).

| Fix from the design review | Where |
|---|---|
| Fresh value head on the detached trunk (the win head overfits) | `RLPolicy`, `value_width`, `value_detach_trunk` |
| Dropout 0, so rollout and update log-probs agree | `load_imitation`, `set_dropout` |
| Value warm-up with the policy frozen; value head lr `value_lr` | `value_warmup_updates`, `set_policy_trainable` |
| Entropy bonus 0 (0.01 over 2307 actions makes the agent spam cards) | `entropy_coef` |
| Decaying KL penalty to the frozen imitation policy | `kl_coef_start/end`, `kl_decay_updates`, `ppo_loss` |

Settings are in `configs/crforge_ppo.json`. They are untuned first guesses.

## Run it

On RunPod (any CUDA GPU, **16+ vCPUs**: crforge steps the battles on CPU threads; 20 GB volume;
`HF_TOKEN` set as for imitation training):

```bash
curl -fsSL https://raw.githubusercontent.com/fisherboy927/clash_ai/main/scripts/runpod_ppo.sh | bash
```

It builds crforge (JDK 21, game tables from the CDN), downloads the imitation checkpoint, builds the
deck pool, trains (resuming from `last.pt`), exports `model.onnx` and uploads the run to
`crforge_ppo/` in the private model repo, also when training stops with an error. Set `threads`
and `eval_threads` to about the pod's vCPUs. Before this is merged, add `BRANCH=<branch>` and use
that branch in the URL. `max_hours` counts per run: a resumed run gets its own budget.

Locally (crforge built as in [crforge_data.md](crforge_data.md), its `python/` package installed):

```bash
python -m clashai.crforge_decks --repo Fisherboy927/clash-crforge-il --out data/crforge_decks.json
python -m clashai.crforge_ppo --config configs/crforge_ppo_smoke_cpu.json \
  --install ../crforge/env/build/install/env --tables ~/.crforge/tables/17.456.261210 --device cpu
python -m clashai.crforge_export --checkpoint runs/crforge_ppo_smoke/best.pt --out model.onnx \
  --deck <8 cards> --deck-slots <8 flags>     # crforge's desktop needs a deck for this model
```

Tests: `CRFORGE_INSTALL=../crforge/env/build/install/env pytest tests/test_crforge_ppo.py` also runs
a tiny training on crforge's synthetic environments.

## What to watch

- `eval_log.jsonl`: `score` against the imitation policy. It should climb above 0.5.
- `train_log.jsonl`: `play_rate` (the imitation policy plays on about 3-5% of decisions; far above
  that means card spam), `kl_ref` (distance from the imitation policy), `explained_variance` (the
  value head, should rise during warm-up), `approx_kl_old` and `epochs_run` (frequent early stops
  mean the learning rate is too high), `faults` and `start_faults` (a deck the engine refuses at
  the match start; that battle gives no samples until the next redeal).

## Checked (2026-12-19, CPU, no GPU run yet)

Reviewed by a Fable 5.2 pass; its fixes are in (resume on GPU, gradient clipping, evaluation
score and size, upload on failure, kept checkpoints, more tests).


- 5 updates on real Ladder battles from the 8-epoch checkpoint: full episodes end and are counted,
  evaluation finishes, about 230 decisions/s on 2 CPU threads.
- An RL checkpoint exported to ONNX matches torch and plays a whole battle in crforge's desktop test
  (`ModelOpponentTest`: 737 decisions, 37 plays, 0 refused).
