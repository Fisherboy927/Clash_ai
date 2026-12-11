---
cursor:
  subagentId: "bc-a6122a73-18c7-5091-bfee-d0a079517533"
---

# FirstLight CR

Checked 2026-11-16. Related: [research](./clash-royale-ai-research.md) · [plan](./plan.md)

## Summary
- **The strongest open Clash Royale AI found so far.** It learns by imitating 252k human replays, then improves through PPO self-play inside the real game engine.
- **The author reports reaching Hall of Fame** with its Hog 2.6 model. A [video](https://www.youtube.com/watch?v=TpfhzVlXWqw) exists (I haven't watched it).
- **Main catch:** the engine is built from a Null's Royale client, which is a private Clash Royale server. That adds legal risk.

## Repos
- [Jaasssoooonnnnn/FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR): main project. 313★, 79 forks, Apache-2.0. Created 2026-09-06, last push 2026-10-31.
- [FirstLight-Zero](https://github.com/Jaasssoooonnnnn/FirstLight-Zero): AlphaZero-style self-play from scratch, with no human data. 26★, Apache-2.0, 2026-11-04.
- [FL-Royale](https://github.com/Jaasssoooonnnnn/FL-Royale): offline Android app for playing against the models. 18★, Apache-2.0.
- [SodiumHypo/OPFirstlight_CR](https://github.com/SodiumHypo/OPFirstlight_CR): third-party fork that adds live play on a running client. 0★, experimental.
- No other "FirstLight" repo on GitHub is Clash Royale-related.

## Who
- GitHub user Jaasssoooonnnnn ([profile](https://github.com/Jaasssoooonnnnn)). Their other repos are ML/LLM-agent research.
- Probably **Jason Zhou**, the YouTube channel behind the README's video ([video](https://www.youtube.com/watch?v=TpfhzVlXWqw)). The identity is inferred, not confirmed.

## Approach
- **Engine:** the real battle engine running offline. It's built from a user-supplied [Null's Royale](https://nulls-royale.com/) APK (15.535.13) on a rooted MuMu emulator, with a native probe for reading state and deploying cards. It supports 122 cards, headless and rendered modes, and a Python `reset`/`step` interface ([README](https://github.com/Jaasssoooonnnnn/FirstLight_CR), [getting started](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/getting_started.md)).
- **Perception:** no screen-reading computer vision; observations come straight from the engine.
- **Data:** [VanguardX101/IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay), 252,238 replays and 17.8M actions in Parquet.
  - It uses the RoyaleAPI replay schema (`royaleapi-battle-replay.v1`, [training.md](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/training.md)).
  - It is anonymized. The [manifest](https://huggingface.co/datasets/VanguardX101/IL_Replay/blob/main/manifest.json) lists removed "collector account and proxy IDs", which points to scraping. It has no license tag.
- **Imitation learning:** each replay is re-run in the engine to rebuild full observations (units, towers, elixir), then the model learns to copy the human actions.
- **RL:** PPO self-play with opponent pools, matchmaking and distributed collection. Runs used 1,528 concurrent matches and 8 GPUs ([training history](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/training_history.md)).
- **Model ("V4"):** a recurrent actor-critic using card features, entity relations, spatial features and memory. It decides every 5 ticks.
- **Everlight:** a newer, larger model on the [`yes-delay`](https://github.com/Jaasssoooonnnnn/FirstLight_CR/tree/yes-delay) branch that plays with the real 20-tick (1 s) deploy delay.

## Strength and evidence
- **Model-vs-model** ([training history](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/training_history.md), argmax decoding):
  - General beats IL 73.3% and Active IL 60.2% (382 games each, mixed decks).
  - Hog specialist 2 beats IL 89.9%, Active IL 87.0% and General 88.0% (760 games each).
  - Caveat: in these evaluations IL was given a forced first action if it hadn't played by 15 s.
- **Against humans:** the author reports reaching Hall of Fame on an account using the Hog specialist ([model guide](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/checkpoints/README.md)). Three gaps:
  - It doesn't say which server it was on (official or Null's) or how the moves were executed.
  - "Hall of Fame" is ambiguous. Supercell says reaching Ultimate Champion qualifies a player for it ([support](https://support.clashroyale.com/hc/en-us/articles/49484907381019-Ranked)); the wiki says it lists the top 1,000 ([wiki](https://clashroyale.fandom.com/wiki/Ranked)). Either way it's top-tier Ranked.
  - It is self-reported, but backed by a video. That's better evidence than any other public project has.
- **FirstLight-Zero:** a 1.17M-parameter model trained only on self-play beats a 16.8M-parameter imitation model 97.5% ([repo](https://github.com/Jaasssoooonnnnn/FirstLight-Zero)). Caveat: X-Bow mirror only, 40 games.

## Available
- **Code:** engine probe, APK build tools, environment, IL and PPO training, evaluator, console, and a [JSON-lines policy service](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/policy_service.md). Apache-2.0.
- **Checkpoints:** IL, Active IL, General, and Hog specialists 1 and 2 are in the repo; Everlight is on its branch.
- **Not included:** the game APK and its resources ([NOTICE](https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/NOTICE)). Apache-2.0 doesn't cover them.

## Lessons for us
- **Replay data is valuable when re-run in an engine.** Play history plus re-simulation gives full board state for every move.
- **RL works when the simulator is accurate and runs at scale.** Here it turned a modest imitation model into a Hall of Fame-level specialist.
- **Win rates can mislead.** An early 80.1% win rate was mostly exploiting a passive imitation opponent: 296 of 306 wins came against an opponent making three or fewer non-WAIT moves. We should track opponent activity and watch replays.
- **Specialists trade breadth for strength.** Hog specialist 2 was stronger with Hog but 6.5 points worse than General on mixed decks against IL.

## What we could reuse
- **IL_Replay** as the warm-up dataset: 16× the raw Cochon123 files, ~158× the clean subset. Same RoyaleAPI provenance.
- **`royaleapi_replay.py` parser and the V4 observation/action format.** This includes the 5-tick decision interval and 20-tick deploy delay.
- **Policy service and evaluator**, plus the IL and General checkpoints as baseline opponents.
- **OPFirstlight's live loop** (memory reader plus ADB gestures) as a reference only. Reading game memory carries higher ban risk; we'd use computer vision instead.

## Risks
- **Private-server client:** the engine runs Supercell's code through a modified private-server client. That's more legal exposure than using scraped replays, even offline.
- **Scraped data:** IL_Replay and the checkpoints trained on it come from scraped RoyaleAPI data. Private use only.
- **Version lock:** everything is tied to one engine version (15.535.13). Balance patches and new cards need maintenance.
