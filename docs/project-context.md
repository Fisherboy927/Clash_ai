# Clash AI: project context

## Goal

Build a strong AI player for Clash Royale.

Possible CV showcase (Yizhou asked, 2026-11-16): if presented, frame it as AI research evaluated in Training Camp, report results from a video-only model, and never publish scraped data or models trained on it.

## Direction (from Yizhou, 2026-11-16)

- Core training signal is real human Clash Royale games, in the spirit of AlphaGo's supervised start. Don't lean on prior public bots as templates.
- Decision: first train a model on replay data alone (no video) and evaluate it before deciding next steps. Dataset switched the same day from Cochon123 to the larger IL_Replay (VanguardX101), same format; play-history-only model first.
- Later options: video labelling (VPT-style) for more data; board state via engine re-run; RL/search phase.

## Official replay data (explored 2026-11-16)

- Supercell stores each battle as a seed plus a list of every card play with its exact tick and tile. The public API doesn't expose it.
- Clean route: ask Supercell for research access. Pulling replays from the game client or its traffic breaks the Terms of Service; leave it out unless Yizhou explicitly accepts the risk.

## Replay datasets (scraped from RoyaleAPI)

- [Cochon123/clash-royale-replays](https://huggingface.co/datasets/Cochon123/clash-royale-replays): about 15k replays, 1,592 verified clean. Dropped in favour of IL_Replay.
- [VanguardX101/IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay): 252k replays, 17.8M actions; used by FirstLight CR.
- Both are legally shaky: private use only, never redistribute or publish models trained on them.
- Model design: play history plus optional (maskable) board-state inputs on a shared tile grid and timebase, so later data sources can continue on the same network.

## References

- [Build plan](./plan.md)
- [Clash Royale AI research](./clash-royale-ai-research.md)
- [FirstLight CR report](./firstlight-cr.md)
