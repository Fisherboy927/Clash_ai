"""PPO fine-tuning of the imitation policy by self-play in crforge's Ladder battles.

Usage (crforge built as in docs/crforge_data.md; crforge's python/ package and torch installed):
    python -m clashai.crforge_ppo --config configs/crforge_ppo.json \
        --install ../crforge/env/build/install/env --tables ~/.crforge/tables/17.456.261210 \
        [--device cuda] [--resume]

The loop follows crforge's python/examples/ppo.py (Apache-2.0); the model and the loss are
clashai/crforge_rl.py's (fresh value head, value warm-up, KL penalty to the imitation policy, no
entropy bonus).

- Battles (`envs_self` + `envs_reference` + `envs_snapshot`, stepped together on `threads` JVM
  threads): in a self battle the learner plays both seats. In the others it plays seat 0 in even
  battles and seat 1 in odd ones, against the frozen imitation policy (reference) or against a past
  copy of itself (snapshot). Every `snapshot_every` updates the learner joins the snapshot pool
  (`snapshot_pool` at most, the imitation policy always kept) and the snapshot opponent is drawn
  from it again.
- Decks: each side draws a real deck with its evolution/hero slot flags from `decks_file`
  (clashai/crforge_decks.py); every card at `card_level`, towers at `tower_level`. Every
  `redeal_every` updates all battles restart with new decks.
- Reward: the match result (+1 win, -1 loss, 0 draw) plus `shaping` times the change of the
  seat's tower balance, as in ppo.py. An episode cut short (a fault, or `max_ticks`) has no result:
  it takes no shaping on its last step and bootstraps from its value. The episodes still running at
  a rollout's end (and so at a redeal) bootstrap from the value of the next observation.
- Update: GAE, advantages normalised over the rollout, then `ppo_loss` over `minibatches` for
  `epochs`; the remaining epochs are skipped once an epoch's mean change from the rollout policy
  (`approx_kl_old`) passes `target_kl`. The policy's and the value head's gradients are clipped
  apart.
- Evaluation: every `eval_every` updates, `eval_envs` battles against the frozen imitation policy
  on fixed seeds and decks, kept apart from the training seeds. Each pair of battles is one
  matchup and seed, with the learner on either side (so on either deck). The score is
  (wins + draws / 2) / decided episodes (cut-short ones have no result); the imitation policy
  itself scores about 0.5. best.pt has the best score. None during the value warm-up.

Outputs in `run_dir` (gitignored, never committed): last.pt (for --resume), best.pt,
update_NNNNN.pt every `keep_every` updates, metadata.json (the vector's schema export),
train_log.jsonl (one line per update) and eval_log.jsonl. `max_hours` is per invocation: a
resumed run gets its own budget. Export a checkpoint for crforge's desktop app with
`python -m clashai.crforge_export --checkpoint <run_dir>/best.pt --out model.onnx`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .crforge_decks import load_pool, sample_deck
from .crforge_rl import (RLPolicy, imitation_model_config, in_value_warmup, load_imitation,
                         make_reference, ppo_loss, set_policy_trainable)

TOWERS = ["own_king", "own_left", "own_right", "enemy_king", "enemy_left", "enemy_right"]
# Training battles start at seeds from TRAIN_SEED_LOW up (the vector's autoreset range too);
# evaluation battles at seeds below it, so no training episode is an evaluation one.
TRAIN_SEED_LOW = 1 << 20
SEED_HIGH = 2 ** 31 - 1
OPPONENT_KINDS = ["reference", "snapshot"]
LOSS_PIECES = ["policy", "value", "entropy", "kl_ref", "approx_kl_old", "clip_fraction"]

DEFAULTS = {
    "init_checkpoint": "runs/crforge_il_8ep/best.pt",
    "run_dir": "runs/crforge_ppo",
    "decks_file": "data/crforge_decks.json",
    "seed": 0,
    # battles
    "envs_self": 32,
    "envs_reference": 16,
    "envs_snapshot": 16,
    "threads": 8,
    "card_level": 16,
    "tower_level": 16,
    "max_ticks": 9600,
    "redeal_every": 40,
    "synthetic_episode_steps": 64,
    # rollout and reward
    "steps": 128,
    "shaping": 0.25,
    "gamma": 0.999,
    "gae_lambda": 0.95,
    # update
    "updates": 2000,
    "max_hours": 10.0,
    "epochs": 3,
    "minibatches": 4,
    "target_kl": 0.03,
    "normalize_advantages": True,
    "lr": 3e-5,
    "value_lr": 3e-4,
    "max_grad_norm": 0.5,
    "clip": 0.2,
    "value_coef": 0.5,
    "entropy_coef": 0.0,
    "kl_coef_start": 0.1,
    "kl_coef_end": 0.01,
    "kl_decay_updates": 2000,
    "value_width": 256,
    "value_detach_trunk": True,
    "value_warmup_updates": 50,
    # opponents, evaluation, checkpoints
    "snapshot_every": 50,
    "snapshot_pool": 10,
    "eval_every": 25,
    "eval_envs": 256,
    "eval_threads": 8,
    "eval_max_steps": 2400,
    "save_every": 10,
    "keep_every": 100,
    "synthetic_fault_at": -1,
}


def load_config(path: str) -> dict:
    """The defaults above, overlaid by the config file."""
    with open(path) as f:
        given = json.load(f)
    cfg = dict(DEFAULTS)
    for key in given:
        cfg[key] = given[key]
    if cfg["envs_self"] + cfg["envs_reference"] + cfg["envs_snapshot"] < 1:
        raise ValueError("no battles: envs_self + envs_reference + envs_snapshot is 0")
    if cfg["eval_envs"] % 2 != 0:
        raise ValueError("eval_envs must be even: each matchup is played from both sides")
    return cfg


def pick_device(requested: str = "auto") -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# -- pieces of the loop, each testable alone -------------------------------------------------------


def battle_kinds(cfg: dict) -> list[str]:
    """Each battle's kind, in battle order: self, then reference, then snapshot."""
    kinds = []
    for _ in range(cfg["envs_self"]):
        kinds.append("self")
    for _ in range(cfg["envs_reference"]):
        kinds.append("reference")
    for _ in range(cfg["envs_snapshot"]):
        kinds.append("snapshot")
    return kinds


def seat_layout(kinds: list[str]) -> dict:
    """The (battle, seat) pairs each role plays: {"learner", "reference", "snapshot"} ->
    (battles, seats) int64 arrays. The learner plays both seats of a self battle and seat
    battle % 2 of the others; the opponent of that battle plays the other seat."""
    envs = {"learner": [], "reference": [], "snapshot": []}
    seats = {"learner": [], "reference": [], "snapshot": []}
    for i in range(len(kinds)):
        if kinds[i] == "self":
            for seat in (0, 1):
                envs["learner"].append(i)
                seats["learner"].append(seat)
        else:
            seat = i % 2
            envs["learner"].append(i)
            seats["learner"].append(seat)
            envs[kinds[i]].append(i)
            seats[kinds[i]].append(1 - seat)
    layout = {}
    for role in envs:
        layout[role] = (np.array(envs[role], dtype=np.int64), np.array(seats[role], dtype=np.int64))
    return layout


def tower_balance(header: dict, observations: np.ndarray) -> np.ndarray:
    """The seat's share of tower hit points left less the enemy's, between -1 and 1 (ppo.py's).
    header: schema field name -> header indices; observations: (rows, >= header_ints)."""
    total = np.zeros(len(observations), dtype=np.float64)
    for k in range(len(TOWERS)):
        hp = observations[:, header[TOWERS[k] + "_hp"][0]].astype(np.float64)
        top = np.maximum(observations[:, header[TOWERS[k] + "_max_hp"][0]], 1).astype(np.float64)
        if k < 3:
            total += hp / top
        else:
            total -= hp / top
    return total / 3.0


def compute_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, next_value: torch.Tensor,
                gamma: float, lam: float):
    """Generalised advantage estimates of a rollout. rewards, values, dones: (steps, seats);
    next_value (seats,): the value of the observation after the last step. dones[t] = 1 when step t
    ended its episode, so nothing flows back over it. Returns (advantages, returns)."""
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(steps)):
        running = 1.0 - dones[t]
        if t == steps - 1:
            following = next_value
        else:
            following = values[t + 1]
        delta = rewards[t] + gamma * following * running - values[t]
        last = delta + gamma * lam * running * last
        advantages[t] = last
    returns = advantages + values
    return advantages, returns


def sample_actions(logits: torch.Tensor, generator: torch.Generator | None = None):
    """One action per row drawn from masked logits; returns (actions, their log-probabilities)."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    actions = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(1)
    taken = logp.gather(1, actions[:, None]).squeeze(1)
    return actions, taken


def explained_variance(values: torch.Tensor, returns: torch.Tensor, valid: torch.Tensor) -> float:
    """1 - Var(returns - values) / Var(returns) over the valid samples (1 is a perfect critic)."""
    keep = valid.flatten() > 0
    v = values.flatten()[keep]
    r = returns.flatten()[keep]
    if len(r) < 2:
        return float("nan")
    spread = float(r.var())
    if spread < 1e-12:
        return float("nan")
    return 1.0 - float((r - v).var()) / spread


def deal(pool: list[dict], count: int, rng: np.random.Generator):
    """One deck per side of each battle: (cards, slots), each [side 0 lists, side 1 lists]."""
    cards = [[], []]
    slots = [[], []]
    for _ in range(count):
        for side in (0, 1):
            deck = sample_deck(pool, rng)
            cards[side].append(list(deck["cards"]))
            slots[side].append(list(deck["slots"]))
    return cards, slots


def cpu_state(module: torch.nn.Module) -> dict:
    out = {}
    state = module.state_dict()
    for name in state:
        out[name] = state[name].detach().to("cpu").clone()
    return out


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def trim_log(path: Path, update: int) -> None:
    """Keeps the rows of a jsonl log up to `update`."""
    if not path.exists():
        return
    kept = []
    for line in path.read_text().splitlines():
        if line.strip() and json.loads(line)["update"] <= update:
            kept.append(line)
    text = ""
    for line in kept:
        text += line + "\n"
    path.write_text(text)


def score_of(result: dict) -> float | None:
    """(wins + draws / 2) / decided episodes; None with no decided episode. Episodes cut short (a
    fault, the tick limit, the step limit) have no result and are left out."""
    decided = result["wins"] + result["losses"] + result["draws"]
    if decided == 0:
        return None
    return (result["wins"] + 0.5 * result["draws"]) / decided


# -- crforge's vector ------------------------------------------------------------------------------


def make_vector(count: int, threads: int, args, cfg: dict):
    from crforge_env import LadderConfig, VectorBattle

    if args.engine == "synthetic":
        return VectorBattle(count, threads, install=args.install, engine="synthetic",
                            synthetic_episode_steps=cfg["synthetic_episode_steps"],
                            synthetic_fault_at=cfg["synthetic_fault_at"])
    config = LadderConfig(level=cfg["card_level"], tower_level=cfg["tower_level"], max_ticks=cfg["max_ticks"])
    return VectorBattle(count, threads, install=args.install, tables=args.tables, config=config)


def check_compatible(vector, metadata: dict) -> None:
    """Refuses a vector whose schema or vocabulary the imitation policy would read differently."""
    saved = metadata
    if vector.engine == "synthetic":
        saved = dict(metadata)
        saved.pop("vocabulary", None)
    vector.check_metadata(saved)
    for key in ("mask_version", "id_version"):
        theirs = metadata.get(key)
        ours = getattr(vector, key)
        if theirs is not None and ours is not None and theirs != ours:
            print(f"warning: the policy was trained on {key} {theirs}, the vector has {ours}", flush=True)


class Evaluator:
    """Fixed battles of the learner against the frozen imitation policy. Battles 2k and 2k + 1 share a
    seed and the decks (deck a on seat 0, deck b on seat 1); the learner plays seat 0 in the first and
    seat 1 in the second, so it plays the matchup from both sides."""

    def __init__(self, vector, pool: list[dict], cfg: dict, obs_ints: int, device: torch.device):
        self.vector = vector  # autoreset stays on: crforge refuses to step a done battle without it
        self.obs_ints = obs_ints
        self.device = device
        self.max_steps = cfg["eval_max_steps"]
        self.seed = cfg["seed"]
        n = vector.count
        rng = np.random.default_rng([cfg["seed"], 1])
        self.seeds = []
        self.cards = [[], []]
        self.slots = [[], []]
        self.learner_seat = np.zeros(n, dtype=np.int64)
        for pair in range(n // 2):
            deck_a = sample_deck(pool, rng)
            deck_b = sample_deck(pool, rng)
            seed = int(rng.integers(0, TRAIN_SEED_LOW))
            for side in (0, 1):
                self.seeds.append(seed)
                self.cards[0].append(list(deck_a["cards"]))
                self.slots[0].append(list(deck_a["slots"]))
                self.cards[1].append(list(deck_b["cards"]))
                self.slots[1].append(list(deck_b["slots"]))
                self.learner_seat[2 * pair + side] = side

    def act(self, model, envs: np.ndarray, seats: np.ndarray, generator: torch.Generator) -> np.ndarray:
        v = self.vector
        observations = torch.from_numpy(v.observations[envs, seats, : self.obs_ints]).to(self.device)
        masks = torch.from_numpy(v.masks[envs, seats].astype(bool)).to(self.device)
        with torch.no_grad():
            logits = model(observations, masks)[0]
            actions, _ = sample_actions(logits, generator)
        return actions.cpu().numpy()

    def run(self, model, reference) -> dict:
        v = self.vector
        s = v.schema
        n = v.count
        v.reset(self.seeds, self.cards[0], self.cards[1], self.slots[0], self.slots[1])
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.seed + 7)
        finished = np.zeros(n, dtype=bool)
        result = {"episodes": 0, "wins": 0, "losses": 0, "draws": 0, "truncated": 0, "faults": 0,
                  "plays": 0, "decisions": 0}
        steps = 0
        while not finished.all() and steps < self.max_steps:
            active = np.flatnonzero(~finished)
            seats = self.learner_seat[active]
            learner_actions = self.act(model, active, seats, generator)
            reference_actions = self.act(reference, active, 1 - seats, generator)
            v.actions[:] = s.wait
            v.actions[active, seats] = learner_actions
            v.actions[active, 1 - seats] = reference_actions
            for k in range(len(active)):
                result["decisions"] += 1
                if learner_actions[k] != s.wait:
                    result["plays"] += 1
            v.step()
            steps += 1
            for i in active:
                if not v.dones[i]:
                    continue
                finished[i] = True
                result["episodes"] += 1
                winner = int(v.infos[i, s.info["winner"]])
                if int(v.infos[i, s.info["fault"]]) != 0:
                    result["faults"] += 1
                if winner == self.learner_seat[i]:
                    result["wins"] += 1
                elif winner == 1 - self.learner_seat[i]:
                    result["losses"] += 1
                elif winner == s.winner_draw:
                    result["draws"] += 1
                else:
                    result["truncated"] += 1
        unfinished = int((~finished).sum())
        result["episodes"] += unfinished
        result["truncated"] += unfinished
        result["score"] = score_of(result)
        result["play_rate"] = result["plays"] / max(result["decisions"], 1)
        result["steps"] = steps
        return result


# -- the trainer -----------------------------------------------------------------------------------


class Trainer:
    def __init__(self, cfg: dict, args):
        self.cfg = cfg
        self.args = args
        self.device = pick_device(args.device)
        self.run_dir = Path(cfg["run_dir"])
        self.run_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg["seed"])
        self.rng = np.random.default_rng(cfg["seed"])
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(cfg["seed"])

        decks_file = cfg["decks_file"]
        if args.engine == "synthetic":
            decks_file = ""  # a synthetic battle plays no deck
        if decks_file and not Path(decks_file).exists():
            raise FileNotFoundError(f"no deck pool at {decks_file}: make it with "
                                    f"python -m clashai.crforge_decks --repo <dataset> --out {decks_file}")
        self.pool = load_pool(decks_file)

        policy, init_state = load_imitation(cfg["init_checkpoint"], self.device)
        self.metadata = init_state["metadata"]
        self.model_config = imitation_model_config(init_state)
        self.obs_ints = policy.obs_ints
        self.reference = make_reference(policy)
        self.snapshot = make_reference(policy)
        self.model = RLPolicy(policy, cfg["value_width"], cfg["value_detach_trunk"]).to(self.device)
        self.optimizer = torch.optim.Adam([
            {"params": list(self.model.policy.parameters()), "lr": cfg["lr"]},
            {"params": list(self.model.value_head.parameters()), "lr": cfg["value_lr"]},
        ], eps=1e-5)
        self.snapshots = [cpu_state(self.reference)]  # the imitation policy stays first
        self.update = 0
        self.decisions = 0
        self.best_score = -1.0
        self.seconds_before = 0.0  # training time of earlier runs this one resumed
        self.started = None
        self.kinds = battle_kinds(cfg)
        self.layout = seat_layout(self.kinds)

    # checkpoints

    def elapsed(self) -> float:
        """Training seconds so far, earlier runs included."""
        if self.started is None:
            return self.seconds_before
        return self.seconds_before + time.time() - self.started

    def checkpoint_state(self, full: bool) -> dict:
        state = {
            "kind": "crforge_rl",
            "model": self.model.state_dict(),
            "config": self.cfg,
            "model_config": self.model_config,
            "metadata": self.metadata,
            "init_checkpoint": self.cfg["init_checkpoint"],
            "update": self.update,
            "decisions": self.decisions,
            "best_score": self.best_score,
            "seconds": self.elapsed(),
        }
        if full:
            state["optimizer"] = self.optimizer.state_dict()
            state["snapshots"] = self.snapshots
            state["snapshot_opponent"] = cpu_state(self.snapshot)
            state["numpy_rng"] = self.rng.bit_generator.state
            state["torch_rng"] = torch.get_rng_state()
            state["generator"] = self.generator.get_state()
        return state

    def save(self, name: str, full: bool) -> None:
        path = self.run_dir / name
        temporary = self.run_dir / (name + ".tmp")
        torch.save(self.checkpoint_state(full), temporary)
        temporary.replace(path)

    def resume(self) -> None:
        path = self.run_dir / "last.pt"
        if not path.exists():
            print(f"no {path}: starting from {self.cfg['init_checkpoint']}", flush=True)
            return
        # On the CPU: the RNG states must stay CPU tensors, and the snapshot pool stays off the GPU;
        # load_state_dict moves the weights and the optimizer state to the parameters' device.
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.snapshots = state["snapshots"]
        self.snapshot.load_state_dict(state["snapshot_opponent"])
        self.update = state["update"]
        self.decisions = state["decisions"]
        self.best_score = state["best_score"]
        self.seconds_before = state.get("seconds", 0.0)
        self.rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        self.generator.set_state(state["generator"])
        # rows logged after the last save are played again: drop them
        for name in ("train_log.jsonl", "eval_log.jsonl"):
            trim_log(self.run_dir / name, self.update)
        print(f"resumed {path} at update {self.update}", flush=True)

    # opponents

    def add_snapshot(self) -> None:
        """The learner joins the pool (the oldest past copy leaves once it is full; the imitation
        policy stays), then the snapshot opponent is drawn from the pool again."""
        self.snapshots.append(cpu_state(self.model.policy))
        while len(self.snapshots) > max(self.cfg["snapshot_pool"], 2):
            del self.snapshots[1]
        pick = int(self.rng.integers(0, len(self.snapshots)))
        self.snapshot.load_state_dict(self.snapshots[pick])

    def act_opponent(self, vector, kind: str) -> None:
        envs, seats = self.layout[kind]
        if len(envs) == 0:
            return
        model = self.reference
        if kind == "snapshot":
            model = self.snapshot
        observations = torch.from_numpy(vector.observations[envs, seats, : self.obs_ints]).to(self.device)
        masks = torch.from_numpy(vector.masks[envs, seats].astype(bool)).to(self.device)
        with torch.no_grad():
            logits, _ = model(observations, masks)
            actions, _ = sample_actions(logits, self.generator)
        vector.actions[envs, seats] = actions.cpu().numpy()

    # battles

    def redeal(self, vector) -> None:
        """Restarts every battle with new decks and seeds."""
        cards, slots = deal(self.pool, vector.count, self.rng)
        seeds = []
        for _ in range(vector.count):
            seeds.append(int(self.rng.integers(TRAIN_SEED_LOW, SEED_HIGH)))
        vector.reset(seeds, cards[0], cards[1], slots[0], slots[1])

    def learner_inputs(self, vector):
        envs, seats = self.layout["learner"]
        raw = vector.observations[envs, seats, : self.obs_ints]
        observations = torch.from_numpy(raw).to(self.device)
        masks = torch.from_numpy(vector.masks[envs, seats].astype(bool)).to(self.device)
        return observations, masks, raw

    def make_buffers(self, actions: int) -> dict:
        steps = self.cfg["steps"]
        seats = len(self.layout["learner"][0])
        d = self.device
        buffers = {
            "observations": torch.zeros((steps, seats, self.obs_ints), dtype=torch.int32, device=d),
            "masks": torch.zeros((steps, seats, actions), dtype=torch.bool, device=d),
            "actions": torch.zeros((steps, seats), dtype=torch.long, device=d),
        }
        for name in ("logp", "values", "rewards", "dones", "valid"):
            buffers[name] = torch.zeros((steps, seats), dtype=torch.float32, device=d)
        return buffers

    def collect(self, vector, buffers: dict, resetting: np.ndarray):
        """Plays `steps` decisions of every battle into the buffers. resetting: the battles the next
        step restarts (their samples are left out). Returns (stats, resetting after the rollout)."""
        cfg = self.cfg
        s = vector.schema
        envs, seats = self.layout["learner"]
        winner_at = s.info["winner"]
        fault_at = s.info["fault"]
        illegal_at = [s.info["illegal_0"], s.info["illegal_1"]]
        stats = {"episodes": 0, "faults": 0, "truncated": 0, "start_faults": 0, "decisions": 0, "plays": 0,
                 "illegal": 0}
        for kind in OPPONENT_KINDS:
            for outcome in ("wins", "losses", "draws"):
                stats[outcome + "_" + kind] = 0
        for t in range(cfg["steps"]):
            observations, masks, raw = self.learner_inputs(vector)
            with torch.no_grad():
                logits, values = self.model(observations, masks)
                actions, logp = sample_actions(logits, self.generator)
            valid = ~resetting[envs]
            buffers["observations"][t] = observations
            buffers["masks"][t] = masks
            buffers["actions"][t] = actions
            buffers["logp"][t] = logp
            buffers["values"][t] = values
            buffers["valid"][t] = torch.from_numpy(valid.astype(np.float32)).to(self.device)
            before = tower_balance(s.header, raw)

            actions_np = actions.cpu().numpy()
            vector.actions[envs, seats] = actions_np
            for kind in OPPONENT_KINDS:
                self.act_opponent(vector, kind)
            vector.step()

            done = vector.dones.astype(bool)
            winner = vector.infos[:, winner_at]
            cut = done & (winner == s.winner_none)  # cut short: no result, its observation cleared
            seat_cut = cut[envs]
            after = tower_balance(s.header, vector.observations[envs, seats, : s.header_ints])
            rewards = vector.rewards[envs, seats].astype(np.float64)
            rewards = rewards + cfg["shaping"] * (after - before) * (~seat_cut)
            rewards_t = torch.from_numpy(rewards.astype(np.float32)).to(self.device)
            # an episode cut short bootstraps from the value of its last observation
            rewards_t = rewards_t + cfg["gamma"] * values * torch.from_numpy(seat_cut.astype(np.float32)).to(self.device)
            buffers["rewards"][t] = rewards_t * buffers["valid"][t]
            buffers["dones"][t] = torch.from_numpy(done[envs].astype(np.float32)).to(self.device)

            for k in range(len(envs)):
                if not valid[k]:
                    continue
                stats["decisions"] += 1
                if actions_np[k] != s.wait:
                    stats["plays"] += 1
                stats["illegal"] += int(vector.infos[envs[k], illegal_at[seats[k]]])
            for i in range(len(done)):
                if done[i] and resetting[i]:
                    # The restart itself faulted (a deck the core refuses at the match start, say):
                    # the battle gives no samples until the next redeal.
                    stats["start_faults"] += 1
                    continue
                if not done[i]:
                    continue
                stats["episodes"] += 1
                if int(vector.infos[i, fault_at]) != 0:
                    stats["faults"] += 1
                if winner[i] == s.winner_none:
                    stats["truncated"] += 1
                    continue
                kind = self.kinds[i]
                if kind == "self":
                    continue
                if winner[i] == s.winner_draw:
                    stats["draws_" + kind] += 1
                elif winner[i] == i % 2:
                    stats["wins_" + kind] += 1
                else:
                    stats["losses_" + kind] += 1
            resetting = done
        return stats, resetting

    def learn(self, buffers: dict, advantages: torch.Tensor, returns: torch.Tensor, update: int) -> dict:
        cfg = self.cfg
        flat = {
            "observations": buffers["observations"].flatten(0, 1),
            "masks": buffers["masks"].flatten(0, 1),
            "actions": buffers["actions"].flatten(0, 1),
            "old_logp": buffers["logp"].flatten(0, 1),
            "advantages": advantages.flatten(0, 1),
            "returns": returns.flatten(0, 1),
        }
        kept = buffers["valid"].flatten().nonzero().squeeze(1)
        warmup = in_value_warmup(update, cfg)
        if cfg["normalize_advantages"] and len(kept) > 1:
            # over the whole rollout's valid samples, once
            a = flat["advantages"][kept]
            flat["advantages"] = (flat["advantages"] - a.mean()) / (a.std() + 1e-8)
        if not warmup:
            # The frozen reference's log-probabilities, once per update rather than once per epoch.
            # During the warm-up the policy is the reference and ppo_loss needs none.
            flat["ref_logp"] = self.reference_logp(flat["observations"], flat["masks"], kept)
        totals = {}
        for name in LOSS_PIECES:
            totals[name] = 0.0
        batches = 0
        epochs_run = 0
        stopped_early = False
        kl_coef = 0.0
        policy_params = list(self.model.policy.parameters())
        value_params = list(self.model.value_head.parameters())
        for _ in range(cfg["epochs"]):
            order = kept[torch.randperm(len(kept), device=kept.device, generator=self.generator)]
            epoch_kl = 0.0
            epoch_batches = 0
            for index in order.chunk(cfg["minibatches"]):
                if len(index) < 2:
                    continue
                batch = {}
                for name in flat:
                    batch[name] = flat[name][index]
                loss, pieces = ppo_loss(self.model, self.reference, batch, cfg, update)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # apart: a large value gradient must not shrink the policy's, nor the other way
                if not warmup:
                    torch.nn.utils.clip_grad_norm_(policy_params, cfg["max_grad_norm"])
                torch.nn.utils.clip_grad_norm_(value_params, cfg["max_grad_norm"])
                self.optimizer.step()
                for name in LOSS_PIECES:
                    totals[name] += pieces[name]
                kl_coef = pieces["kl_coef"]
                batches += 1
                epoch_kl += pieces["approx_kl_old"]
                epoch_batches += 1
            epochs_run += 1
            if not warmup and cfg["target_kl"] and epoch_batches > 0 and epoch_kl / epoch_batches > cfg["target_kl"]:
                stopped_early = True
                break
        out = {}
        for name in LOSS_PIECES:
            out[name] = totals[name] / max(batches, 1)
        out["kl_coef"] = kl_coef
        out["epochs_run"] = epochs_run
        out["stopped_early"] = stopped_early
        out["explained_variance"] = explained_variance(buffers["values"], returns, buffers["valid"])
        out["warmup"] = warmup
        return out

    def reference_logp(self, observations: torch.Tensor, masks: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
        """The reference policy's log-probabilities of every flat sample (rows not kept stay 0),
        in chunks the size of a minibatch."""
        out = torch.zeros(masks.shape, dtype=torch.float32, device=masks.device)
        rows = max(1, math.ceil(len(kept) / self.cfg["minibatches"]))
        with torch.no_grad():
            for start in range(0, len(kept), rows):
                index = kept[start: start + rows]
                logits, _ = self.reference(observations[index], masks[index])
                out[index] = torch.log_softmax(logits.float(), dim=-1)
        return out

    def evaluate(self, evaluator: Evaluator, seconds: float) -> dict:
        result = evaluator.run(self.model, self.reference)
        result["update"] = self.update
        result["decisions_trained"] = self.decisions
        result["seconds"] = round(seconds)
        append_jsonl(self.run_dir / "eval_log.jsonl", result)
        score = result["score"]
        score_text = "none decided" if score is None else f"{score:.3f}"
        print(f"eval   update {self.update:5d}  vs imitation: won {result['wins']} lost {result['losses']} "
              f"drew {result['draws']} cut {result['truncated']} of {result['episodes']}  "
              f"score {score_text}  play rate {result['play_rate']:.3f}", flush=True)
        if score is not None and score > self.best_score:
            self.best_score = score
            self.save("best.pt", full=False)
        return result

    def run(self) -> None:
        cfg = self.cfg
        with contextlib.ExitStack() as stack:
            vector = stack.enter_context(make_vector(len(self.kinds), cfg["threads"], self.args, cfg))
            check_compatible(vector, self.metadata)
            vector.write_metadata(self.run_dir / "metadata.json")
            vector.set_autoreset_seeds(TRAIN_SEED_LOW, SEED_HIGH)
            evaluator = None
            if cfg["eval_envs"] > 0:
                eval_vector = stack.enter_context(make_vector(cfg["eval_envs"], cfg["eval_threads"], self.args, cfg))
                evaluator = Evaluator(eval_vector, self.pool, cfg, self.obs_ints, self.device)
            buffers = self.make_buffers(vector.schema.actions)
            self.started = time.time()
            started = self.started
            if evaluator is not None and self.update == 0:
                self.evaluate(evaluator, 0.0)
            self.redeal(vector)
            resetting = np.zeros(vector.count, dtype=bool)
            last_eval = self.update
            while self.update < cfg["updates"] and time.time() - started < cfg["max_hours"] * 3600:
                if self.update > 0 and self.update % cfg["redeal_every"] == 0:
                    self.redeal(vector)
                    resetting[:] = False
                update = self.update
                set_policy_trainable(self.model, not in_value_warmup(update, cfg))
                rollout_start = time.time()
                stats, resetting = self.collect(vector, buffers, resetting)
                rollout_seconds = time.time() - rollout_start
                with torch.no_grad():
                    observations, masks, _ = self.learner_inputs(vector)
                    next_value = self.model(observations, masks)[1]
                advantages, returns = compute_gae(buffers["rewards"], buffers["values"], buffers["dones"],
                                                  next_value, cfg["gamma"], cfg["gae_lambda"])
                losses = self.learn(buffers, advantages, returns, update)
                self.update += 1
                self.decisions += stats["decisions"]
                if not losses["warmup"] and self.update % cfg["snapshot_every"] == 0:
                    self.add_snapshot()

                seconds = self.elapsed()
                row = {"update": self.update, "seconds": round(seconds, 1), "rollout_seconds": round(rollout_seconds, 2)}
                for name in stats:
                    row[name] = stats[name]  # "decisions": this update's learner samples
                row["decisions_total"] = self.decisions
                row["play_rate"] = stats["plays"] / max(stats["decisions"], 1)
                for name in losses:
                    row[name] = losses[name]
                append_jsonl(self.run_dir / "train_log.jsonl", row)
                against = ""
                for kind in OPPONENT_KINDS:
                    against += f"  vs {kind} {stats['wins_' + kind]}-{stats['losses_' + kind]}"
                ev = losses["explained_variance"]
                ev_text = "nan" if math.isnan(ev) else f"{ev:.2f}"
                print(f"update {self.update:5d}{' (value warm-up)' if losses['warmup'] else ''}  "
                      f"decisions {self.decisions:10d}  {stats['decisions'] / max(rollout_seconds, 1e-9):6.0f}/s  "
                      f"episodes {stats['episodes']:3d}{against}  faults {stats['faults']}"
                      f"{'+' + str(stats['start_faults']) + ' at start' if stats['start_faults'] else ''}  "
                      f"play rate {row['play_rate']:.3f}  policy {losses['policy']:+.4f}  "
                      f"value {losses['value']:.4f}  ev {ev_text}  kl_ref {losses['kl_ref']:.4f}  "
                      f"kl_old {losses['approx_kl_old']:.4f}  clip {losses['clip_fraction']:.3f}  "
                      f"epochs {losses['epochs_run']}", flush=True)

                # no evaluation during the warm-up: the policy has not changed
                if evaluator is not None and not losses["warmup"] and self.update % cfg["eval_every"] == 0:
                    self.evaluate(evaluator, seconds)
                    last_eval = self.update
                if self.update % cfg["save_every"] == 0:
                    self.save("last.pt", full=True)
                if cfg["keep_every"] and self.update % cfg["keep_every"] == 0:
                    self.save(f"update_{self.update:05d}.pt", full=False)  # to go back to, if a run degrades
            warmup_only = in_value_warmup(self.update - 1, cfg)
            if evaluator is not None and last_eval != self.update and not warmup_only:
                self.evaluate(evaluator, self.elapsed())
            self.save("last.pt", full=True)
        print(f"done: update {self.update}, best score {self.best_score:.3f} ({self.elapsed() / 3600:.2f} h), "
              f"{self.run_dir}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--install", required=True, help="crforge's env/build/install/env")
    ap.add_argument("--tables", default="", help="the game tables of the data version (ladder engine)")
    ap.add_argument("--engine", default="ladder", choices=["ladder", "synthetic"],
                    help="synthetic: crforge's battle-less environments, for tests only")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true", help="continue from run_dir/last.pt")
    ap.add_argument("--updates", type=int, default=0, help="override the config's updates")
    args = ap.parse_args(argv)
    if args.engine == "ladder" and not args.tables:
        ap.error("--tables is required for the ladder engine")
    if args.tables:
        args.tables = str(Path(args.tables).expanduser())
    cfg = load_config(args.config)
    if args.updates:
        cfg["updates"] = args.updates
    trainer = Trainer(cfg, args)
    if args.resume:
        trainer.resume()
    trainer.run()


if __name__ == "__main__":
    main()
