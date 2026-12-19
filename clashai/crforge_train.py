"""Imitation training of the crforge policy on the crforge-labelled IL_Replay rows.

Usage:
    python -m clashai.crforge_train --config configs/crforge_gpu.json [--device cuda] [--resume]
    python -m clashai.crforge_train --config configs/crforge_gpu.json --eval-only --split test

Loss per row, from the one masked categorical over all actions:
- act:    -log P(wait) on wait rows, -log P(not wait) on play rows, weighted so the kept wait rows
          count for the ones the labeller left out (summary.json `wait_keep_every`)
- choice: -log P(action | not wait) on play rows
- win:    binary cross-entropy of the win head on rows of decided battles (weighted as act)
total = act + choice_weight * choice + win_weight * win

best.pt is the epoch with the lowest validation policy loss (act + choice_weight * choice). The win
loss is left out of that choice: the win head overfits and would otherwise pick an older policy.

A run stopped by max_hours or max_steps in the middle of an epoch saves last.pt marked as an
unfinished epoch, and --resume runs that epoch again from its start.

Checkpoints and logs go to run_dir (gitignored, never committed): best.pt, last.pt, train_log.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from . import crforge_data as cd
from .crforge_policy import build_policy, count_params


def pick_device(requested=None):
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_dtype(device, amp):
    if not amp or device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def lr_at(progress: float, warmup_fraction: float, peak: float, floor: float = 0.05) -> float:
    """Linear warm-up then cosine decay to floor * peak, by the fraction of training done."""
    if progress < warmup_fraction:
        return peak * progress / max(warmup_fraction, 1e-9)
    t = (progress - warmup_fraction) / max(1.0 - warmup_fraction, 1e-9)
    t = min(max(t, 0.0), 1.0)
    return peak * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t)))


def row_losses(logits: torch.Tensor, win_logit: torch.Tensor, batch: dict) -> dict:
    """Per-row pieces of the loss (float32)."""
    actions = batch["actions"]
    logp = torch.log_softmax(logits, dim=-1)
    taken = logp.gather(1, actions[:, None]).squeeze(1)
    log_wait = logp[:, 0]
    log_act = torch.logsumexp(logp[:, 1:], dim=-1)
    is_play = actions != 0
    act_nll = torch.where(is_play, -log_act, -log_wait)
    choice_nll = torch.where(is_play, -(taken - log_act), torch.zeros_like(taken))
    win = batch["win"]
    known = win >= 0
    win_bce = F.binary_cross_entropy_with_logits(win_logit, win.clamp(min=0.0), reduction="none")
    win_bce = torch.where(known, win_bce, torch.zeros_like(win_bce))
    return {"logp": logp, "log_act": log_act, "act_nll": act_nll, "choice_nll": choice_nll,
            "is_play": is_play, "win_bce": win_bce, "known": known}


def combine(parts: dict, weights: torch.Tensor, cfg: dict):
    w = weights
    act = (w * parts["act_nll"]).sum() / w.sum().clamp(min=1e-6)
    plays = parts["is_play"].float()
    choice = (plays * parts["choice_nll"]).sum() / plays.sum().clamp(min=1.0)
    known = parts["known"].float() * w
    win = (known * parts["win_bce"]).sum() / known.sum().clamp(min=1e-6)
    total = act + cfg["choice_weight"] * choice + cfg["win_weight"] * win
    return total, {"act": float(act.detach()), "choice": float(choice.detach()), "win": float(win.detach())}


def to_device(batch: dict, device) -> dict:
    out = {}
    for name in batch:
        out[name] = batch[name].to(device, non_blocking=True)
    return out


def make_loader(files, model, cfg, shuffle, epoch, device, workers):
    stream = cd.ChunkStream(files, model.obs_ints, cfg["batch_size"], shuffle, cfg["seed"], epoch,
                            cfg.get("mix_chunks", 2))
    kwargs = {}
    if workers > 0:
        kwargs["prefetch_factor"] = cfg.get("prefetch_factor", 4)
    return torch.utils.data.DataLoader(stream, batch_size=None, num_workers=workers,
                                       pin_memory=device.type == "cuda", **kwargs)


@torch.no_grad()
def evaluate(model, files, cfg, device, amp_dtype, workers, act_rate=None) -> dict:
    """Metrics over every trainable row of the files.

    act_auc: P(not wait) against whether the player played (weighted).
    first_top1: of play rows, the most likely non-wait first choice (hand slot or ability) is the
        player's. action_top1: the most likely non-wait action is the player's exactly.
    tile_top1 / tile_within1: for play rows of a card, the most likely tile of the player's slot is
        the player's tile / within one tile (king-move distance).
    choice_uniform: the choice loss of a uniform pick among the open non-wait actions.
    act_constant: the act loss of a constant P(not wait) = act_rate (the training rows' rate).
    """
    model.eval()
    s = model.schema
    sums = {"w": 0.0, "act": 0.0, "plays": 0.0, "choice": 0.0, "choice_uniform": 0.0, "first": 0.0,
            "action": 0.0, "card_plays": 0.0, "tile": 0.0, "tile1": 0.0, "win_w": 0.0, "win": 0.0,
            "win_brier": 0.0, "act_constant": 0.0, "rows": 0.0}
    act_scores = []
    act_labels = []
    act_weights = []
    win_scores = []
    win_labels = []
    win_weights = []
    for batch in make_loader(files, model, cfg, False, 0, device, workers):
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, win_logit = model(batch["observations"], batch["masks"])
        parts = row_losses(logits.float(), win_logit.float(), batch)
        w = batch["weights"]
        actions = batch["actions"]
        is_play = parts["is_play"]
        plays = is_play.float()
        sums["rows"] += float(len(actions))
        sums["w"] += float(w.sum())
        sums["act"] += float((w * parts["act_nll"]).sum())
        sums["plays"] += float(plays.sum())
        sums["choice"] += float((plays * parts["choice_nll"]).sum())
        open_non_wait = batch["masks"][:, 1:].sum(1).float().clamp(min=1.0)
        sums["choice_uniform"] += float((plays * torch.log(open_non_wait)).sum())
        if act_rate is not None:
            p = min(max(act_rate, 1e-6), 1 - 1e-6)
            constant = torch.where(is_play, torch.full_like(w, -math.log(p)), torch.full_like(w, -math.log(1 - p)))
            sums["act_constant"] += float((w * constant).sum())

        logp = parts["logp"]
        batch_n = logp.shape[0]
        slots_tiles = model.slots * model.tiles
        play_logp = logp[:, 1: 1 + slots_tiles].reshape(batch_n, model.slots, model.tiles)
        first = torch.cat([torch.logsumexp(play_logp, dim=-1), logp[:, 1 + slots_tiles:]], dim=1)
        first_pred = first.argmax(1)
        label_first = torch.where(actions >= s.first_ability,
                                  model.slots + (actions - s.first_ability),
                                  ((actions - 1).clamp(min=0) // model.tiles))
        sums["first"] += float(((first_pred == label_first) & is_play).sum())
        action_pred = logp[:, 1:].argmax(1) + 1
        sums["action"] += float(((action_pred == actions) & is_play).sum())
        is_card = is_play & (actions < s.first_ability)
        slot = ((actions - 1).clamp(min=0) // model.tiles).clamp(max=model.slots - 1)
        tile = (actions - 1).clamp(min=0) % model.tiles
        slot_tiles = play_logp[torch.arange(batch_n, device=device), slot]
        tile_pred = slot_tiles.argmax(1)
        sums["card_plays"] += float(is_card.sum())
        sums["tile"] += float(((tile_pred == tile) & is_card).sum())
        dr = (tile_pred // s.cols - tile // s.cols).abs()
        dc = (tile_pred % s.cols - tile % s.cols).abs()
        sums["tile1"] += float(((torch.maximum(dr, dc) <= 1) & is_card).sum())

        known = parts["known"]
        kw = w * known.float()
        sums["win_w"] += float(kw.sum())
        sums["win"] += float((kw * parts["win_bce"]).sum())
        prob = torch.sigmoid(win_logit.float())
        sums["win_brier"] += float((kw * (prob - batch["win"].clamp(min=0.0)) ** 2).sum())

        act_scores.append(parts["log_act"].cpu().numpy())
        act_labels.append(is_play.cpu().numpy())
        act_weights.append(w.cpu().numpy())
        win_scores.append(win_logit.float()[known].cpu().numpy())
        win_labels.append(batch["win"][known].cpu().numpy())
        win_weights.append(w[known].cpu().numpy())
    model.train()
    out = {"rows": int(sums["rows"]), "play_rows": int(sums["plays"])}
    if sums["rows"] == 0:
        return out
    out["act"] = sums["act"] / sums["w"]
    out["choice"] = sums["choice"] / max(sums["plays"], 1.0)
    out["win"] = sums["win"] / max(sums["win_w"], 1e-9)
    out["total"] = out["act"] + cfg["choice_weight"] * out["choice"] + cfg["win_weight"] * out["win"]
    out["policy"] = policy_loss(out, cfg)
    out["choice_uniform"] = sums["choice_uniform"] / max(sums["plays"], 1.0)
    if act_rate is not None:
        out["act_constant"] = sums["act_constant"] / sums["w"]
    out["first_top1"] = sums["first"] / max(sums["plays"], 1.0)
    out["action_top1"] = sums["action"] / max(sums["plays"], 1.0)
    out["tile_top1"] = sums["tile"] / max(sums["card_plays"], 1.0)
    out["tile_within1"] = sums["tile1"] / max(sums["card_plays"], 1.0)
    out["win_brier"] = sums["win_brier"] / max(sums["win_w"], 1e-9)
    labels = np.concatenate(act_labels)
    if labels.min() != labels.max():
        out["act_auc"] = float(roc_auc_score(labels, np.concatenate(act_scores),
                                             sample_weight=np.concatenate(act_weights)))
    labels = np.concatenate(win_labels)
    if len(labels) > 0 and labels.min() != labels.max():
        out["win_auc"] = float(roc_auc_score(labels, np.concatenate(win_scores),
                                             sample_weight=np.concatenate(win_weights)))
    for name in out:
        if isinstance(out[name], float):
            out[name] = round(out[name], 5)
    return out


def policy_loss(val: dict, cfg: dict):
    """The validation loss best.pt is chosen on: act + choice_weight * choice, without the win loss.
    None when the metrics have no act or choice (no validation rows)."""
    if "act" not in val or "choice" not in val:
        return None
    return val["act"] + cfg["choice_weight"] * val["choice"]


def best_from_log(log: list, cfg: dict):
    """The lowest policy loss over the logged epochs (None if none has one). Recomputed from the
    log on resume, so a last.pt written before best.pt was chosen on the policy loss resumes right."""
    best = None
    for entry in log:
        value = policy_loss(entry.get("val", {}), cfg)
        if value is None:
            continue
        if best is None or value < best:
            best = value
    return best


def resume_point(state: dict):
    """Where a resumed run starts: (epoch, rows_seen). An epoch that was stopped in the middle runs
    again from its start, with rows_seen put back to that start so the learning-rate schedule
    lines up. Checkpoints written before the flag existed count as finished epochs."""
    if state.get("epoch_complete", True):
        return state["epoch"] + 1, state["rows_seen"]
    return state["epoch"], state.get("epoch_start_rows", state["rows_seen"])


def save_checkpoint(path, model, opt, cfg, metadata, epoch, step, rows_seen, act_rate, val, best,
                    epoch_complete=True, epoch_start_rows=0):
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "config": cfg,
                "metadata": metadata, "epoch": epoch, "step": step, "rows_seen": rows_seen,
                "act_rate": act_rate, "val": val, "best": best, "best_metric": "policy",
                "epoch_complete": epoch_complete, "epoch_start_rows": epoch_start_rows}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/crforge_gpu.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--loader-workers", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="continue from run_dir/last.pt")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--split", default="test", help="split for --eval-only")
    ap.add_argument("--checkpoint", default=None, help="for --eval-only (default run_dir/best.pt)")
    ap.add_argument("--out", default=None, help="metrics json for --eval-only")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    if args.loader_workers is not None:
        cfg["loader_workers"] = args.loader_workers
    workers = cfg["loader_workers"]
    torch.manual_seed(cfg["seed"])
    if workers > 0:
        torch.multiprocessing.set_sharing_strategy("file_system")
    if cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])
    device = pick_device(args.device)
    amp_dtype = autocast_dtype(device, cfg.get("amp", True))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(cfg["run_dir"], exist_ok=True)

    units = cd.list_units(cfg["data_dir"])
    splits = cd.split_units(units, cd.parse_shards(cfg["val_shards"]), cd.parse_shards(cfg["test_shards"]))
    max_chunks = cfg.get("max_chunks_per_unit", 0)
    files = {}
    for name in splits:
        files[name] = cd.chunk_list(splits[name], max_chunks)
    if len(files["val"]) > cfg.get("max_val_chunks", 0) > 0:
        rng = np.random.default_rng(cfg["seed"])
        picked = sorted(rng.choice(len(files["val"]), cfg["max_val_chunks"], replace=False))
        subset = []
        for i in picked:
            subset.append(files["val"][i])
        files["val"] = subset
    for name in files:
        print(f"{name}: {len(splits[name])} units, {len(files[name])} chunks", flush=True)
    metadata = cd.load_metadata(units[0])
    print(f"device {device} amp {amp_dtype} data version {metadata['vocabulary']['data_version']}", flush=True)

    model = build_policy(metadata, cfg["model"]).to(device)
    print(f"params {count_params(model)}", flush=True)

    if args.eval_only:
        path = args.checkpoint or os.path.join(cfg["run_dir"], "best.pt")
        state = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        metrics = evaluate(model, files[args.split], cfg, device, amp_dtype, workers, state.get("act_rate"))
        metrics["checkpoint"] = path
        metrics["split"] = args.split
        print(json.dumps(metrics, indent=1), flush=True)
        out = args.out or os.path.join(cfg["run_dir"], f"metrics_{args.split}.json")
        with open(out, "w") as f:
            json.dump(metrics, f, indent=1)
        return

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    rows_per_epoch = cd.estimate_rows(splits["train"], max_chunks) * cfg.get("keep_estimate", 0.9)
    total_rows = rows_per_epoch * cfg["epochs"]
    print(f"about {rows_per_epoch / 1e6:.1f}M train rows per epoch, {cfg['epochs']} epochs", flush=True)

    start_epoch = 0
    step = 0
    rows_seen = 0
    best = None
    log = []
    act_w = 0.0
    act_plays = 0.0
    last_path = os.path.join(cfg["run_dir"], "last.pt")
    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_epoch, rows_seen = resume_point(state)
        step = state["step"]
        if state.get("act_rate") is not None:
            act_w = 1.0
            act_plays = state["act_rate"]
        log_path = os.path.join(cfg["run_dir"], "train_log.json")
        if os.path.exists(log_path):
            with open(log_path) as f:
                log = json.load(f)
        best = best_from_log(log, cfg)
        if start_epoch == state["epoch"]:
            print(f"resumed in unfinished epoch {state['epoch']} (step {step}): running it again", flush=True)
        else:
            print(f"resumed after epoch {state['epoch']} (step {step})", flush=True)

    max_seconds = cfg.get("max_hours", 0) * 3600
    max_steps = cfg.get("max_steps", 0)
    t0 = time.time()
    rows_this_run = 0
    stop = False
    running = {"act": 0.0, "choice": 0.0, "win": 0.0}
    running_n = 0
    for epoch in range(start_epoch, cfg["epochs"]):
        if stop:
            break
        if max_seconds and time.time() - t0 > max_seconds:
            print(f"stopping: max_hours {cfg['max_hours']} reached before epoch {epoch}", flush=True)
            break
        epoch_start_rows = rows_seen
        for batch in make_loader(files["train"], model, cfg, True, epoch, device, workers):
            if max_steps and step >= max_steps:
                stop = True
                break
            if max_seconds and time.time() - t0 > max_seconds:
                print(f"stopping: max_hours {cfg['max_hours']} reached at step {step}", flush=True)
                stop = True
                break
            lr = lr_at(rows_seen / max(total_rows, 1.0), cfg.get("warmup_fraction", 0.02), cfg["lr"])
            for g in opt.param_groups:
                g["lr"] = lr
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, win_logit = model(batch["observations"], batch["masks"])
            parts = row_losses(logits.float(), win_logit.float(), batch)
            loss, pieces = combine(parts, batch["weights"], cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 1.0))
            scaler.step(opt)
            scaler.update()
            step += 1
            n = len(batch["actions"])
            rows_seen += n
            rows_this_run += n
            act_w += float(batch["weights"].sum())
            act_plays += float((batch["weights"] * parts["is_play"].float()).sum())
            for name in running:
                running[name] += pieces[name]
            running_n += 1
            if step % cfg.get("log_every", 200) == 0:
                elapsed = time.time() - t0
                msg = {}
                for name in running:
                    msg[name] = round(running[name] / running_n, 4)
                    running[name] = 0.0
                running_n = 0
                left = max(total_rows - rows_seen, 0.0)
                eta = left / max(rows_this_run / elapsed, 1e-9)
                print(f"epoch {epoch} step {step} {msg} lr {lr:.2e} {rows_this_run / elapsed:.0f} rows/s "
                      f"elapsed {elapsed / 60:.1f} min eta {eta / 60:.1f} min", flush=True)
        # stop is only set inside the batch loop, so it means this epoch was cut short.
        complete = not stop
        act_rate = act_plays / max(act_w, 1e-9)
        val = evaluate(model, files["val"], cfg, device, amp_dtype, workers, act_rate)
        print(f"epoch {epoch} val {json.dumps(val)}" + ("" if complete else " (unfinished epoch)"), flush=True)
        log.append({"epoch": epoch, "complete": complete, "step": step, "rows_seen": rows_seen, "val": val,
                    "elapsed_s": round(time.time() - t0, 1)})
        score = val.get("policy")
        is_best = score is not None and (best is None or score < best)
        if is_best:
            best = score
        save_checkpoint(last_path, model, opt, cfg, metadata, epoch, step, rows_seen, act_rate, val, best,
                        complete, epoch_start_rows)
        if is_best:
            save_checkpoint(os.path.join(cfg["run_dir"], "best.pt"), model, opt, cfg, metadata, epoch, step,
                            rows_seen, act_rate, val, best, complete, epoch_start_rows)
        with open(os.path.join(cfg["run_dir"], "train_log.json"), "w") as f:
            json.dump(log, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
