# Clash AI

Read these before changing direction:

- [docs/project-context.md](docs/project-context.md)
- [docs/plan.md](docs/plan.md)
- [docs/clash-royale-ai-research.md](docs/clash-royale-ai-research.md)
- [docs/firstlight-cr.md](docs/firstlight-cr.md)
- [docs/warmup-model-results.md](docs/warmup-model-results.md)

## Goal

- A strong Clash Royale player.
- Human games are the core signal, in the spirit of AlphaGo's supervised start.
- Train on replay data first and evaluate before adding video or RL.

## Already decided

- Dataset is [VanguardX101/IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay). Cochon123 is dropped. The "decision A" section in the plan is stale.
- First model is play history only. Board inputs stay masked. No video yet.
- The pipeline is on main (`scripts/runpod_train.sh`). No GPU training has run. How to run it is in the README.
- Do not use FirstLight CR's private-server engine unless Yizhou explicitly says yes. That is still an open decision.

## Rules

- Never commit `data/`, `runs/`, weights, or secrets.
- Never publish scraped data, or a model trained on it.
- Live tests only in Training Camp, on a throwaway account.
- Write short and direct. Important points only, as bullet lists.
