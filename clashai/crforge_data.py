"""The crforge-labelled rows (`crforge_dataset.py`'s units) for training: download, split, stream.

Layout of a unit folder `part-XXXXXX-sK/` (see docs/crforge_data.md): `chunk-NNNN.npz` with
`observations`, `masks`, `actions`, `ticks`, `seats`, `flags`, `battle`; `battles.jsonl` (result
for the team and `team_side` per battle); `metadata.json` (crforge's schema export);
`summary.json` (`wait_keep_every`: only every n-th wait row was kept).

Splits are by IL_Replay shard (the XXXXXX of the unit), so a battle is never in two splits.

Download (needs HF_TOKEN with read access to the private dataset):
    python -m clashai.crforge_data --repo Fisherboy927/clash-crforge-il --out data/crforge_il
    python -m clashai.crforge_data --repo ... --out data/crforge_smoke --shards 0,48,49 --max-chunks 2
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

FLAG_LABEL_MASKED = 1
FLAG_INEXPRESSIBLE = 4
DROP_FLAGS = FLAG_LABEL_MASKED | FLAG_INEXPRESSIBLE


def parse_shards(text: str) -> list[int]:
    """'0-47' or '0,48,49' or '0-3,10' -> list of ints."""
    out = []
    for part in text.split(","):
        part = part.strip()
        if part == "":
            continue
        if "-" in part:
            lo, hi = part.split("-")
            for k in range(int(lo), int(hi) + 1):
                out.append(k)
        else:
            out.append(int(part))
    return out


def unit_shard(name: str) -> int:
    """part-000012-s3 -> 12"""
    return int(name.split("-")[1])


def list_units(root: str | Path) -> list[Path]:
    """Unit folders under root that hold at least one chunk."""
    units = []
    for path in sorted(Path(root).glob("part-*-s*")):
        if not path.is_dir():
            continue
        if not (path / "metadata.json").exists():
            continue
        if len(list(path.glob("chunk-*.npz"))) == 0:
            continue
        units.append(path)
    return units


def split_units(units: list[Path], val_shards: list[int], test_shards: list[int]) -> dict:
    splits = {"train": [], "val": [], "test": []}
    for unit in units:
        shard = unit_shard(unit.name)
        if shard in test_shards:
            splits["test"].append(unit)
        elif shard in val_shards:
            splits["val"].append(unit)
        else:
            splits["train"].append(unit)
    return splits


def load_metadata(unit: Path) -> dict:
    with open(unit / "metadata.json") as f:
        return json.load(f)


def battle_wins(unit: Path) -> np.ndarray:
    """(battles, 2) int8: 1 if game side s won battle b, 0 if it lost, -1 for a draw or unknown."""
    rows = []
    with open(unit / "battles.jsonl") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    wins = np.full((len(rows), 2), -1, dtype=np.int8)
    for b in range(len(rows)):
        result = rows[b]["result"]
        team = rows[b]["team_side"]
        for side in range(2):
            if result == "victory":
                wins[b, side] = 1 if side == team else 0
            elif result == "defeat":
                wins[b, side] = 0 if side == team else 1
    return wins


def wait_keep_every(unit: Path) -> int:
    path = unit / "summary.json"
    if path.exists():
        with open(path) as f:
            return int(json.load(f).get("wait_keep_every", 10))
    return 10


def chunk_list(units: list[Path], max_chunks_per_unit: int = 0) -> list[tuple[Path, Path]]:
    out = []
    for unit in units:
        chunks = sorted(unit.glob("chunk-*.npz"))
        if max_chunks_per_unit:
            chunks = chunks[:max_chunks_per_unit]
        for chunk in chunks:
            out.append((unit, chunk))
    return out


def estimate_rows(units: list[Path], max_chunks_per_unit: int = 0) -> int:
    """Rows kept by the labeller (before this module's filter) in the chunks used, from each
    unit's battles.jsonl (`chunk`, `rows_kept` per battle)."""
    total = 0
    for unit in units:
        used = set()
        for unit_, chunk in chunk_list([unit], max_chunks_per_unit):
            used.add(chunk.name)
        with open(unit / "battles.jsonl") as f:
            for line in f:
                if not line.strip():
                    continue
                battle = json.loads(line)
                if battle["chunk"] in used:
                    total += int(battle["rows_kept"])
    return total


def load_chunk(unit: Path, chunk: Path, obs_ints: int, wins: np.ndarray, wait_weight: float) -> dict:
    """A chunk's trainable rows: label open in the mask, not flagged masked or inexpressible, and
    more than the wait open. Observations cut after obs_ints (the entity rows the model reads)."""
    z = np.load(chunk)
    actions = z["actions"].astype(np.int64)
    masks = z["masks"]
    flags = z["flags"]
    n = len(actions)
    keep = (flags & DROP_FLAGS) == 0
    keep &= masks[np.arange(n), actions] != 0
    keep &= masks.sum(axis=1, dtype=np.int32) > 1
    observations = np.ascontiguousarray(z["observations"][:, :obs_ints][keep])
    actions = actions[keep]
    battle = z["battle"][keep]
    seats = z["seats"][keep]
    weights = np.where(actions == 0, np.float32(wait_weight), np.float32(1.0)).astype(np.float32)
    win = wins[battle, seats].astype(np.float32)
    return {
        "observations": observations,
        "masks": np.ascontiguousarray(masks[keep]).view(np.bool_),
        "actions": actions,
        "weights": weights,
        "win": win,
    }


def concat_rows(parts: list[dict]) -> dict:
    out = {}
    for name in parts[0]:
        pieces = []
        for part in parts:
            pieces.append(part[name])
        out[name] = np.concatenate(pieces)
    return out


class ChunkStream(torch.utils.data.IterableDataset):
    """Batches from chunk files. Each loader worker takes every n-th file of the (shuffled) file
    list, mixes `mix_chunks` chunks at a time and yields shuffled batches of `batch_size` rows."""

    def __init__(self, files: list[tuple[Path, Path]], obs_ints: int, batch_size: int, shuffle: bool,
                 seed: int = 0, epoch: int = 0, mix_chunks: int = 2):
        super().__init__()
        self.files = files
        self.obs_ints = obs_ints
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = epoch
        self.mix_chunks = mix_chunks
        self.wins = {}
        self.wait_weight = {}
        for unit, _ in files:
            if unit not in self.wins:
                self.wins[unit] = battle_wins(unit)
                self.wait_weight[unit] = float(wait_keep_every(unit))

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = 0
        workers = 1
        if info is not None:
            worker = info.id
            workers = info.num_workers
        files = list(self.files)
        rng = np.random.default_rng([self.seed, self.epoch, worker])
        if self.shuffle:
            order = np.random.default_rng([self.seed, self.epoch]).permutation(len(files))
            shuffled = []
            for i in order:
                shuffled.append(files[i])
            files = shuffled
        mine = files[worker::workers]
        buffer = []
        for k in range(len(mine)):
            unit, chunk = mine[k]
            rows = load_chunk(unit, chunk, self.obs_ints, self.wins[unit], self.wait_weight[unit])
            if len(rows["actions"]) > 0:
                buffer.append(rows)
            if len(buffer) < self.mix_chunks and k < len(mine) - 1:
                continue
            if len(buffer) == 0:
                continue
            merged = concat_rows(buffer)
            buffer = []
            n = len(merged["actions"])
            if self.shuffle:
                order = rng.permutation(n)
            else:
                order = np.arange(n)
            for start in range(0, n, self.batch_size):
                index = order[start: start + self.batch_size]
                batch = {}
                for name in merged:
                    batch[name] = torch.from_numpy(merged[name][index])
                yield batch


def download(repo: str, out: str, shards: list[int] | None, max_chunks: int, workers: int) -> None:
    from huggingface_hub import HfApi, snapshot_download

    files = HfApi().list_repo_files(repo, repo_type="dataset")
    by_unit = {}
    for name in files:
        if "/" not in name:
            continue
        unit, base = name.split("/", 1)
        if not unit.startswith("part-"):
            continue
        if shards is not None and unit_shard(unit) not in shards:
            continue
        if unit not in by_unit:
            by_unit[unit] = []
        by_unit[unit].append(base)
    patterns = []
    if shards is None and not max_chunks:
        patterns = ["part-*/*"]
        by_unit = {}
    for unit in sorted(by_unit):
        chunks = []
        for base in sorted(by_unit[unit]):
            if base.startswith("chunk-"):
                chunks.append(base)
            else:
                patterns.append(unit + "/" + base)
        if max_chunks:
            chunks = chunks[:max_chunks]
        for base in chunks:
            patterns.append(unit + "/" + base)
    print(f"downloading to {out}: {len(patterns)} file patterns", flush=True)
    snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=patterns, max_workers=workers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the crforge-labelled rows from Hugging Face")
    parser.add_argument("--repo", default="Fisherboy927/clash-crforge-il")
    parser.add_argument("--out", default="data/crforge_il")
    parser.add_argument("--shards", default="", help="e.g. 0-51 or 0,48,49 (default: all)")
    parser.add_argument("--max-chunks", type=int, default=0, help="chunks per unit (0: all)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN") and os.environ.get("Hf_token"):
        os.environ["HF_TOKEN"] = os.environ["Hf_token"]
    shards = None
    if args.shards:
        shards = parse_shards(args.shards)
    download(args.repo, args.out, shards, args.max_chunks, args.workers)


if __name__ == "__main__":
    main()
