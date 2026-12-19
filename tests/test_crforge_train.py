"""Checks of crforge_train's checkpoint choice and resume on a tiny synthetic dataset."""

import json
import shutil
import sys

import torch

from clashai import crforge_train
from clashai.crforge_train import best_from_log, policy_loss, resume_point
from test_crforge_policy import SMALL, synthetic_metadata, write_unit

CFG = {"choice_weight": 1.0, "win_weight": 0.5}


def test_best_is_chosen_on_the_policy_loss_not_the_win_loss():
    log = [
        {"epoch": 0, "val": {"act": 0.14, "choice": 3.40, "win": 0.60, "total": 3.84}},
        {"epoch": 1, "val": {"act": 0.13, "choice": 3.30, "win": 0.90, "total": 3.88}},
    ]
    # total prefers epoch 0 because of the win loss; the policy loss prefers epoch 1
    assert log[0]["val"]["total"] < log[1]["val"]["total"]
    assert policy_loss(log[1]["val"], CFG) < policy_loss(log[0]["val"], CFG)
    assert abs(best_from_log(log, CFG) - 3.43) < 1e-9
    assert best_from_log([], CFG) is None
    assert policy_loss({"rows": 0}, CFG) is None


def test_resume_point():
    assert resume_point({"epoch": 3, "rows_seen": 400}) == (4, 400)  # older checkpoints
    assert resume_point({"epoch": 3, "rows_seen": 400, "epoch_complete": True, "epoch_start_rows": 300}) == (4, 400)
    assert resume_point({"epoch": 3, "rows_seen": 350, "epoch_complete": False, "epoch_start_rows": 300}) == (3, 300)


def make_data(root):
    metadata = synthetic_metadata()
    data = root / "data"
    data.mkdir()
    for shard in (3, 48, 49):
        scratch = root / f"scratch{shard}"
        unit = write_unit(scratch, metadata)
        shutil.move(str(unit), str(data / f"part-{shard:06d}-s0"))
    return data


def run_main(monkeypatch, config_path, resume=False):
    argv = ["crforge_train", "--config", str(config_path), "--device", "cpu"]
    if resume:
        argv.append("--resume")
    monkeypatch.setattr(sys, "argv", argv)
    crforge_train.main()


def test_mid_epoch_stop_runs_the_epoch_again_on_resume(tmp_path, monkeypatch):
    data = make_data(tmp_path)
    run = tmp_path / "run"
    cfg = {"data_dir": str(data), "run_dir": str(run), "val_shards": "48", "test_shards": "49", "seed": 0,
           "model": SMALL, "epochs": 2, "max_steps": 2, "batch_size": 8, "mix_chunks": 1, "lr": 1e-3,
           "weight_decay": 0.0, "warmup_fraction": 0.0, "choice_weight": 1.0, "win_weight": 0.5,
           "amp": False, "loader_workers": 0, "log_every": 1000}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg))

    # 36 train rows in batches of 8 is 5 steps an epoch: max_steps 2 stops in the middle of epoch 0
    run_main(monkeypatch, config_path)
    state = torch.load(run / "last.pt", weights_only=False)
    assert state["epoch"] == 0 and state["epoch_complete"] is False
    assert state["epoch_start_rows"] == 0 and state["step"] == 2
    assert state["best_metric"] == "policy"

    cfg["max_steps"] = 0
    config_path.write_text(json.dumps(cfg))
    run_main(monkeypatch, config_path, resume=True)
    log = json.loads((run / "train_log.json").read_text())
    epochs = []
    complete = []
    for entry in log:
        epochs.append(entry["epoch"])
        complete.append(entry["complete"])
    assert epochs == [0, 0, 1]
    assert complete == [False, True, True]
    state = torch.load(run / "last.pt", weights_only=False)
    assert state["epoch"] == 1 and state["epoch_complete"] is True
    assert state["step"] == 2 + 5 + 5

    best = torch.load(run / "best.pt", weights_only=False)
    scores = []
    for entry in log:
        scores.append(entry["val"]["policy"])
    assert abs(best["val"]["policy"] - min(scores)) < 1e-9
