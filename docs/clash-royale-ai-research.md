---
cursor:
  subagentId: "bc-a6122a73-18c7-5091-bfee-d0a079517533"
---

# Clash Royale AI research

Updated 2026-11-16. Related: [FirstLight CR](./firstlight-cr.md) · [plan](./plan.md)

## Key points
- **Strongest open bot: [FirstLight CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR).**
  - Imitates 252k replays, then improves with PPO self-play in the real game engine.
  - Author reports Hall of Fame with its Hog 2.6 model, with a video. Details in the [FirstLight report](./firstlight-cr.md).
- **Replay data is very valuable when re-run in an engine.**
  - Card, tile and tick for both players, re-simulated, gives full board state for every move.
  - Play history alone is much weaker.
- **RL works with an accurate engine at scale.** FirstLight's PPO stage took a modest imitation model to Hall of Fame level.
  - RL gains were marginal in projects using inaccurate third-party simulators (e.g. ClashAI).
- **Pure self-play can beat imitation.** [FirstLight-Zero](https://github.com/Jaasssoooonnnnn/FirstLight-Zero) beats a 193k-game imitation model 97.5% (X-Bow mirror only, 40 games).
- **Every live bot breaks Supercell's terms.** The [ToS](https://supercell.com/en/terms-of-service/) ban "automation software, emulators, bots", and the penalty is a permanent ban ([Safe & Fair Play](https://supercell.com/en/safe-and-fair-play/)).

## Projects

### Strong or ladder-tested
| Project | Approach | Reported strength | Code / license |
|---|---|---|---|
| [FirstLight CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) (2026) | Real engine from a Null's Royale client; imitation on 252k replays; PPO self-play | Hall of Fame (author; [video](https://www.youtube.com/watch?v=TpfhzVlXWqw)); Hog specialist beats IL 89.9% | Yes, Apache-2.0; 313★ |
| [vegetableleaf/ClashAI](https://github.com/vegetableleaf/ClashAI) (2026) | Imitation on 14.7k pro replays re-run in the real engine; PPO in RoyaleSim; live play via memory reader | 14,060 trophies; Ranked win rate 33–48% ([RESULTS](https://github.com/vegetableleaf/ClashAI/blob/main/RESULTS.md)) | Yes, no license |
| Kavishwar agent ([LinkedIn](https://www.linkedin.com/posts/akavishwar_i-built-a-real-time-clash-royale-agent-that-activity-7376441494704123904-boYk), 2025) | Detector, tracker, HMM opponent model, bandit-tuned rule graph; under 80 ms | Ultimate Champion (claim only) | No |
| "Clasher" account (2026) | Unknown | Alleged AI at #1 ([video](https://www.youtube.com/watch?v=-xq6cVHxPqk)); #49 on 2026-11-15 ([noff.gg](https://www.noff.gg/clash-royale/leaderboards)) | No; unconfirmed |
| [itzik123/ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi) (2026) | C++ simulator, recurrent PPO, league, search | "Isn't strong yet" | Yes, MIT |

### Academic
| Paper | Approach | Result |
|---|---|---|
| [Boney et al. 2020](https://arxiv.org/abs/2012.12186) (co-author from Supercell) | Oracle tree-search planner distilled into an imitation policy | Beats bots; no code |
| [SEAT, IJCAI 2019](https://www.ijcai.org/proceedings/2019/0631.pdf) | Deep RL with a card-selection head and a placement-attention head | Beats rule-based bots only |
| [KataCR, arXiv 2025](https://arxiv.org/abs/2504.04783) | YOLOv8 + OCR + offline RL from 105 episodes | ≤10% vs built-in AI; [code](https://github.com/wty-yy/KataCR) MIT |
| [UAB thesis 2025](https://ddd.uab.cat/record/326540) | YOLO11m + DQN | DQN 60% vs in-game bots |

### LLM agents and hobby bots
- [Claude Royale](https://github.com/houseworthe/claude-royale): Claude with 3 parallel agents, about 7 s per action, about 1,000 trophies. MIT.
- clash-jev ([write-up](https://www.jevdirectory.org/resources/clash-jev)): LLM picks a card and tile about once per second; 400 trophies.
- [RoyaleOps Benchmark](https://benchmark.royaleops.com/): LLMs playing live head to head.
- Hobby perception bots: [shawnxu0407](https://github.com/shawnxu0407/Clash_Royale_agent), [EzraGil08](https://github.com/EzraGil08/ClashGPT-Autonomous-Clash-Royale-Artificial-Intelligence), [Keschler/cr-bot](https://github.com/Keschler/cr-bot), [crankBot](https://devpost.com/software/crankbot).
- Farming bot: [py-clash-bot](https://github.com/pyclashbot/py-clash-bot).
- Supercell's own bots: Training Camp and Practice Mode ([notes](https://supercell.com/en/games/clashroyale/blog/release-notes/app-store-update-october-23-2023/)).

## Building blocks

### Replay data (card, tile, tick)
- **[IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay):** 252,238 replays and 17.8M actions in Parquet.
  - Anonymized; same RoyaleAPI schema as Cochon123; scraped (the [manifest](https://huggingface.co/datasets/VanguardX101/IL_Replay/blob/main/manifest.json) mentions collector accounts and proxies). No license tag.
- **[Cochon123/clash-royale-replays](https://huggingface.co/datasets/Cochon123/clash-royale-replays):** about 15k raw RoyaleAPI pages; clean subset of 1,592 battles. Labelled MIT.
- **RoyaleAPI:** says the data is Supercell's and can't be shared even for personal ML use ([forum](https://discuss.royaleapi.com/t/question-about-using-battle-replay-data-for-a-personal-machine-learning-project/49696)). Both datasets above are private-use only.
- **Official API ([developer.clashroyale.com](https://developer.clashroyale.com/)):** decks and results, no placements.
- **[Kaggle 481M battles](https://www.kaggle.com/datasets/s1m0n38/clash-royale-games):** decks and results only.
- **Supercell's own replay records:** seed plus every card play ([Velicu](https://bogdanvelicu.xyz/blog/finding-the-deploy-function)). Only the client can fetch them, and doing so breaks the ToS.

### Engines and simulators
- **Real engine via a private-server client:** [FirstLight CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) (Null's Royale on rooted MuMu). Accurate, but adds legal risk.
- **Third-party simulators:**
  - [RoyaleSim/RoyaleGym](https://github.com/RoyaleGym/RoyaleGym): Rust, MIT.
  - [ClashRoyaleEnv](https://github.com/itzik123/ClashRoyaleAi): C++, about 20,000× real time, MIT.
  - [clash-simulator](https://github.com/samdickson22/clash-simulator): MIT.
  - [crforge](https://github.com/oghyhk/crforge): Apache-2.0.
  - All have fidelity gaps; one Python simulator drifted about 14% over a full match ([Velicu](https://bogdanvelicu.xyz/blog/finding-the-deploy-function)).

### Perception (needed for live play)
- **KataCR [detection dataset](https://github.com/wty-yy/Clash-Royale-Detection-Dataset):** 150 classes, synthetic generation, MIT.
- **Roboflow datasets:** [478 images](https://universe.roboflow.com/clash-royale-troop-detection/cr-troop-detection-y9czy), [about 3.1k images](https://universe.roboflow.com/nejc-zavodnik/clash-royale-troop-detection/dataset/10).
- **Synthetic plus real training data:** reached mAP50 0.93 ([UAB](https://ddd.uab.cat/record/326540)).

### Control
- **Emulators:** MuMu, BlueStacks, MEmu, or a phone over ADB.
- **Tap latency:** `adb input` about 50–80 ms; minitouch about 5–20 ms ([ref](https://batazor.github.io/autopilot-page/ops/devices/)).
- **Capture:** scrcpy H.264 stream for live frames.

### Learning from video
- **[VPT](https://openai.com/index/vpt/):** a labelling model trained on 2k hours of labelled video, then used to label 70k hours of unlabelled video.
- **Our use:** apply the same idea to label Clash Royale footage as card, tile and tick.

## Constraints
- **ToS:** bans automation, emulators and reverse engineering ([ToS](https://supercell.com/en/terms-of-service/)). Moderators focus on leaderboards and tournaments ([support](https://support.clashroyale.com/hc/en-us/articles/49484910587675-What-Does-Supercell-Do-to-Employ-Fair-Play)).
- **Anti-cheat:** Frida detection and an Arxan packer ([Velicu](https://bogdanvelicu.xyz/blog/reverse-engineering-clash-royale)). Memory reading is riskier than pixels.
- **[Fan Content Policy](https://supercell.com/en/fan-content-policy/):** no bots in fan content; non-commercial only.
- **Private-server clients (Null's Royale):** run Supercell's code without permission. Legal risk even when used offline.
- **Latency:** aim for a full loop of 300 ms or less, or predict unit positions forward. LLM loops (1–7 s) are too slow.
- **Not legal advice.** Live tests in Training Camp on a throwaway account only.
