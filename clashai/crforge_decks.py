"""Deck pool for RL self-play: real decks (eight cards and their evolution/hero slot flags) read from
the crforge-labelled rows.

Each row's header holds its seat's deck (`deck`, vocabulary ids) and slot flags (`deck_slot`), so the
first row of each (battle, seat) gives one real deck. The pool counts how often each deck was seen.

Usage (HF_TOKEN with read access to the private dataset):
    python -m clashai.crforge_decks --repo Fisherboy927/clash-crforge-il --out data/crforge_decks.json
    python -m clashai.crforge_decks --data data/crforge_il --out data/crforge_decks.json

The decks come from scraped replays, so the pool stays in data/ (gitignored): never commit it.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .crforge_data import parse_shards, unit_shard

# crforge's examples/ppo.py deck, used when no pool is given.
DEFAULT_DECK = {"cards": ["Knight", "Archer", "Musketeer", "Giant", "MiniPekka", "Fireball", "Arrows", "Zap"],
                "slots": [0, 0, 0, 0, 0, 0, 0, 0], "count": 1}


def deck_fields(metadata: dict) -> tuple[list[int], list[int]]:
    """Header indices of the deck's 8 vocabulary ids and its 8 slot flags."""
    names = metadata["schema"]["header_fields"]
    deck_at = []
    slot_at = []
    for i in range(len(names)):
        if names[i] == "deck":
            deck_at.append(i)
        elif names[i] == "deck_slot":
            slot_at.append(i)
    if len(deck_at) != 8 or len(slot_at) != 8:
        raise ValueError("the schema has no 8 deck and 8 deck_slot header fields")
    return deck_at, slot_at


def decks_in_chunk(path: str | Path, metadata: dict) -> list[tuple[tuple[str, ...], tuple[int, ...]]]:
    """One (cards, slots) per (battle, seat) of a chunk-*.npz, from its first row."""
    deck_at, slot_at = deck_fields(metadata)
    vocabulary = metadata["vocabulary"]["names"]
    z = np.load(path)
    observations = z["observations"]
    battles = z["battle"]
    seats = z["seats"]
    seen = set()
    out = []
    for i in range(len(observations)):
        key = (int(battles[i]), int(seats[i]))
        if key in seen:
            continue
        seen.add(key)
        cards = []
        slots = []
        for k in range(8):
            card_id = int(observations[i, deck_at[k]])
            if card_id < 0 or card_id >= len(vocabulary):
                cards = []
                break
            cards.append(vocabulary[card_id])
            slots.append(int(observations[i, slot_at[k]]))
        if len(cards) == 8:
            out.append((tuple(cards), tuple(slots)))
    return out


def build_pool(chunks: list[str | Path], metadata: dict) -> list[dict]:
    """The decks of the chunks, each once with how often it was seen, most seen first."""
    counts = {}
    for path in chunks:
        for deck in decks_in_chunk(path, metadata):
            counts[deck] = counts.get(deck, 0) + 1
    pool = []
    for deck in counts:
        pool.append({"cards": list(deck[0]), "slots": list(deck[1]), "count": counts[deck]})
    pool.sort(key=lambda entry: -entry["count"])
    return pool


def load_pool(path: str | None) -> list[dict]:
    """The pool written by this module, or crforge's example deck alone when path is empty."""
    if not path:
        return [dict(DEFAULT_DECK)]
    with open(path) as f:
        pool = json.load(f)["decks"]
    if len(pool) == 0:
        raise ValueError(f"no decks in {path}")
    for entry in pool:
        if len(entry["cards"]) != 8 or len(entry["slots"]) != 8:
            raise ValueError(f"a deck in {path} is not 8 cards with 8 slot flags")
    return pool


def sample_deck(pool: list[dict], rng: np.random.Generator) -> dict:
    """One deck, drawn evenly from the pool (each distinct deck once, whatever its count)."""
    return pool[int(rng.integers(0, len(pool)))]


def download_chunks(repo: str, shards: list[int], units: int, out: str) -> tuple[list[Path], dict]:
    """The first chunk and the metadata of up to `units` units spread over the shards."""
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(repo, repo_type="dataset")
    names = set()
    for f in files:
        if f.endswith("/chunk-0000.npz"):
            unit = f.split("/")[0]
            if unit_shard(unit) in shards:
                names.add(unit)
    names = sorted(names)
    if len(names) > units:
        picked = []
        for k in range(units):
            picked.append(names[k * len(names) // units])
        names = picked
    chunks = []
    metadata = None
    for unit in names:
        path = hf_hub_download(repo, f"{unit}/chunk-0000.npz", repo_type="dataset", local_dir=out)
        chunks.append(Path(path))
        if metadata is None:
            meta_path = hf_hub_download(repo, f"{unit}/metadata.json", repo_type="dataset", local_dir=out)
            with open(meta_path) as f:
                metadata = json.load(f)
    return chunks, metadata


def local_chunks(root: str, shards: list[int], units: int) -> tuple[list[Path], dict]:
    unit_dirs = []
    for path in sorted(Path(root).glob("part-*-s*")):
        if unit_shard(path.name) in shards and (path / "chunk-0000.npz").exists():
            unit_dirs.append(path)
    if len(unit_dirs) > units:
        picked = []
        for k in range(units):
            picked.append(unit_dirs[k * len(unit_dirs) // units])
        unit_dirs = picked
    if len(unit_dirs) == 0:
        raise FileNotFoundError(f"no units of shards {shards} under {root}")
    chunks = []
    for unit in unit_dirs:
        chunks.append(unit / "chunk-0000.npz")
    with open(unit_dirs[0] / "metadata.json") as f:
        metadata = json.load(f)
    return chunks, metadata


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default="", help="private HF dataset to read chunks from")
    ap.add_argument("--data", default="", help="or a local dataset folder (crforge_data.py's --out)")
    ap.add_argument("--out", default="data/crforge_decks.json")
    ap.add_argument("--shards", default="0-47", help="training shards only, by default")
    ap.add_argument("--units", type=int, default=24, help="units to read one chunk of")
    ap.add_argument("--cache", default="data/crforge_decksrc")
    args = ap.parse_args()
    shards = parse_shards(args.shards)
    if args.data:
        chunks, metadata = local_chunks(args.data, shards, args.units)
    elif args.repo:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        chunks, metadata = download_chunks(args.repo, shards, args.units, args.cache)
    else:
        raise SystemExit("give --repo or --data")
    pool = build_pool(chunks, metadata)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"data_version": metadata["vocabulary"].get("data_version"), "chunks": len(chunks),
                   "decks": pool}, f)
    seen = 0
    for entry in pool:
        seen += entry["count"]
    print(f"wrote {out}: {len(pool)} decks from {seen} seats in {len(chunks)} chunks", flush=True)


if __name__ == "__main__":
    main()
