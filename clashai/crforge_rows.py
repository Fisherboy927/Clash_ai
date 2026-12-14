"""Label IL_Replay battles with crforge: (observation, mask, action) rows in crforge's schema.

Each battle is rebuilt as a crforge replay (`crforge_convert.py`), its account low words are
searched so that each side's opening deal fits its plays, and crforge's ReplayLabeller steps the
battle and writes, at every decision of each seat, the observation and mask the environment would
show it and the action the player took.

Needs crforge's Python package (`crforge_env`, from crforge's python/ folder) and its env module's
install plus the tables of the data version (see docs/crforge_data.md).

Usage:
    python -m clashai.crforge_rows --replays data/il/replays/part-000000.parquet \
        --install ../crforge/env/build/install/env --tables ~/.crforge/tables/17.456.261210 \
        --out data/crforge/part-000000 --limit 50
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import crforge_convert as cc

MAX_DEAL_TRIES = 200000
DEFAULT_KEY_MAP = Path(__file__).resolve().parent.parent / "configs" / "crforge_card_keys.json"


class Crforge:
    """The crforge classes this module calls, through crforge_env's JVM."""

    def __init__(self, install: str, tables: str, decision_ticks: int):
        from crforge_env import _jvm

        _jvm.start(install, ["-Xmx1g"])
        self.path = _jvm.java_class("java.nio.file.Path")
        self.mapper = _jvm.java_class("com.fasterxml.jackson.databind.ObjectMapper")()
        self.array_list = _jvm.java_class("java.util.ArrayList")
        self.scenario_class = _jvm.java_class("org.crforge.core.battle.replay.ReplayScenario")
        self.battle_class = _jvm.java_class("org.crforge.core.battle.replay.ReplayBattle")
        self.shuffle = _jvm.java_class("org.crforge.core.battle.match.DeckShuffle")
        vector_env = _jvm.java_class("org.crforge.env.VectorEnv")
        self.tables = vector_env.tables(self.path.of(str(Path(tables).expanduser().resolve())))
        labeller_class = _jvm.java_class("org.crforge.env.ReplayLabeller")
        self.labeller = labeller_class.of(self.tables, int(decision_ticks), "replay")
        self.metadata = json.loads(str(self.labeller.metadataJson()))

    def build(self, document: dict):
        """The replay's battle as crforge builds it (refuses a document it cannot read)."""
        node = self.mapper.readTree(json.dumps(document))
        plan = self.scenario_class(self.tables).translate(node)
        return self.battle_class.build(self.tables, plan)

    def draws_and_decks(self, document: dict) -> tuple[list[int], list]:
        """Each side's shuffle draw from the battle source, and its deck as match cards."""
        probe = cc.set_accounts(document, [0, 1])
        battle = self.build(probe)
        match = battle.getMatch()
        draws = []
        decks = []
        for side in range(2):
            draws.append(int(match.shuffleDraw(side)))
            cards = self.array_list()
            deck = match.side(side).deck()
            for i in range(deck.size()):
                cards.add(deck.get(i))
            decks.append(cards)
        return draws, decks

    def order(self, cards, seed: int) -> list[int]:
        java_order = self.shuffle.order(cards, int(seed))
        out = []
        for i in range(java_order.size()):
            out.append(int(java_order.get(i)))
        return out

    def label(self, document: dict) -> dict:
        from crforge_env.labels import _bytes, _ints

        labels = self.labeller.label(json.dumps(document))
        schema = self.metadata["schema"]
        return {
            "observations": _ints(labels.observations()).reshape(-1, schema["seat_ints"]),
            "masks": _bytes(labels.masks()).reshape(-1, schema["actions"]),
            "actions": _ints(labels.actions()),
            "ticks": _ints(labels.ticks()),
            "seats": _ints(labels.seats()),
            "flags": _ints(labels.flags()),
            "counts": json.loads(str(labels.countsJson())),
        }


def search_low_word(crforge: Crforge, cards, draw: int, states: set, start: int, avoid: int):
    """An account low word whose deal fits the side's plays: seed = draw + low word."""
    for k in range(MAX_DEAL_TRIES):
        seed = cc.to_int32(start + k)
        state = cc.deal_state(crforge.order(cards, seed))
        if state in states:
            low = cc.to_int32(seed - draw)
            if low != avoid:
                return low, k + 1
    return None, MAX_DEAL_TRIES


def prepare(crforge: Crforge, plan: dict) -> dict:
    """The battle's replay document with account low words whose deals fit both sides' plays."""
    draws, decks = crforge.draws_and_decks(plan["document"])
    low_words = [None, None]
    tries = [0, 0]
    start = cc.to_int32(int(plan["tag"][8:16], 16))
    for side in range(2):
        states = cc.consistent_states(plan["play_order"][side])
        if len(states) == 0:
            raise cc.Drop("no_deal_fits_plays")
        avoid = None
        if side == 1:
            avoid = low_words[0]
        low, used = search_low_word(crforge, decks[side], draws[side], states, start, avoid)
        if low is None:
            raise cc.Drop("deal_search_failed")
        low_words[side] = low
        tries[side] = used
    document = cc.set_accounts(plan["document"], low_words)
    object_ids = resolve_abilities(crforge, document, plan["abilities"])
    document = cc.with_abilities(document, plan["abilities"], object_ids)
    found = 0
    for object_id in object_ids:
        if object_id is not None:
            found += 1
    return {"document": document, "deal_tries": tries,
            "abilities": {"recorded": len(plan["abilities"]), "given": found}}


def champion_unit(world, side: int, sources: list[str]):
    """The object id of the unit a side's ability command names, now: the unit a champion slot
    follows (a champion, or a hero form), preferring the slot whose champion is the source card."""
    found = []
    for slot in (1, 2):
        controller = world.kingTower(side).championSlot(slot)
        if controller is None:
            continue
        champion = controller.getChampion()
        if champion is None or champion.ability() is None:
            continue
        units = controller.champions()
        if units.size() == 0:
            continue
        found.append((str(champion.name()), int(units.get(0).getId())))
    if len(found) == 0:
        return None
    for name, object_id in found:
        for source in sources:
            if source.lower() in name.lower() or name.lower() in source.lower():
                return object_id
    return found[0][1]


def resolve_abilities(crforge: Crforge, document: dict, abilities: list[dict]) -> list:
    """Each ability command's unit, found by stepping the battle of the plays to the command's
    tick and giving the commands found so far as it goes; None where no slot's unit stands."""
    object_ids = []
    if len(abilities) == 0:
        return object_ids
    standard = crforge.build(document)
    world = standard.getWorld()
    battle = standard.getBattle()
    for k in range(len(abilities)):
        ability = abilities[k]
        while int(battle.getTick()) < ability["tick"] and not battle.getMode().isOver():
            battle.step()
        if battle.getMode().isOver():
            object_ids.append(None)
            continue
        object_id = champion_unit(world, ability["side"], ability["sources"])
        object_ids.append(object_id)
        if object_id is not None:
            standard.useAbility(ability["tick"], ability["tick"] + cc.PLAY_DELAY_TICKS,
                              ability["side"], object_id, "ability" + str(k))
    return object_ids


def keep_rows(rows: dict, wait_keep_every: int) -> np.ndarray:
    """Which rows to keep: every row labelled with a command, and every n-th wait row."""
    keep = []
    waits = 0
    for i in range(len(rows["actions"])):
        if rows["actions"][i] != 0:
            keep.append(i)
            continue
        if waits % wait_keep_every == 0:
            keep.append(i)
        waits += 1
    return np.array(keep, dtype=np.int64)


class ChunkWriter:
    """Writes the kept rows of many battles into compressed chunk files of a fixed battle count.

    Each chunk-XXXX.npz holds observations, masks, actions, ticks, seats, flags and `battle`, the
    row's battle number in battles.jsonl."""

    def __init__(self, folder: Path, battles_per_chunk: int):
        self.folder = folder
        self.battles_per_chunk = battles_per_chunk
        self.chunk = 0
        self.parts = []
        self.battles_in_chunk = 0

    def add(self, battle: int, rows: dict, keep: np.ndarray) -> str:
        part = {}
        for name in ("observations", "masks", "actions", "ticks", "seats", "flags"):
            part[name] = rows[name][keep]
        part["battle"] = np.full(len(keep), battle, dtype=np.int32)
        self.parts.append(part)
        self.battles_in_chunk += 1
        name = f"chunk-{self.chunk:04d}.npz"
        if self.battles_in_chunk >= self.battles_per_chunk:
            self.flush()
        return name

    def flush(self) -> None:
        if len(self.parts) == 0:
            return
        arrays = {}
        for name in self.parts[0]:
            pieces = []
            for part in self.parts:
                pieces.append(part[name])
            arrays[name] = np.concatenate(pieces)
        np.savez_compressed(self.folder / f"chunk-{self.chunk:04d}.npz", **arrays)
        self.chunk += 1
        self.parts = []
        self.battles_in_chunk = 0


def run(args, crforge: Crforge | None = None, db: cc.CardDb | None = None) -> dict:
    if db is None:
        db = cc.CardDb(args.tables, args.key_map)
    if crforge is None:
        crforge = Crforge(args.install, args.tables, args.decision_ticks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(crforge.metadata) + "\n")

    table = pq.read_table(args.replays, columns=["replay_tag", "battle_type", "game_mode",
                                                "result", "payload_json"])
    writer = ChunkWriter(out, args.battles_per_chunk)
    dropped = collections.Counter()
    totals = collections.Counter()
    labelled = 0
    started = time.time()
    stop = table.num_rows
    if args.stop and args.stop < stop:
        stop = args.stop
    with (out / "battles.jsonl").open("w") as report:
        for i in range(args.start, stop):
            if args.limit and labelled >= args.limit:
                break
            row = {}
            for name in table.column_names:
                row[name] = table.column(name)[i].as_py()
            try:
                plan = cc.convert(row, db)
                prepared = prepare(crforge, plan)
            except cc.Drop as drop:
                dropped[str(drop).split(":")[0]] += 1
                continue
            except Exception as error:  # crforge refused the document
                dropped["crforge_refused"] += 1
                print("refused", row["replay_tag"], str(error)[:300], flush=True)
                continue
            rows = crforge.label(prepared["document"])
            keep = keep_rows(rows, args.wait_keep_every)
            chunk = writer.add(labelled, rows, keep)
            counts = rows["counts"]
            for name in counts:
                if name not in ("refusal", "decision_ticks", "stop_tick"):
                    totals[name] += int(counts[name])
            if counts.get("refusal") is not None:
                totals["refused_midway"] += 1
            totals["rows_kept"] += int(len(keep))
            totals["abilities_recorded"] += prepared["abilities"]["recorded"]
            totals["abilities_given"] += prepared["abilities"]["given"]
            report.write(json.dumps({
                "battle": labelled,
                "tag": plan["tag"],
                "chunk": chunk,
                "result": plan["result"],
                "team_side": plan["team_side"],
                "left_out": plan["left_out"],
                "deal_tries": prepared["deal_tries"],
                "abilities": prepared["abilities"],
                "counts": counts,
                "rows_kept": int(len(keep)),
            }) + "\n")
            labelled += 1
            if args.keep_documents:
                (out / f"{plan['tag']}.replay.json").write_text(json.dumps(prepared["document"]))
    writer.flush()
    summary = {
        "source": str(args.replays),
        "rows_of_file": [args.start, stop],
        "labelled": labelled,
        "dropped": dict(dropped),
        "totals": dict(totals),
        "decision_ticks": args.decision_ticks,
        "wait_keep_every": args.wait_keep_every,
        "seconds": round(time.time() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--install", required=True, help="crforge env/build/install/env")
    parser.add_argument("--tables", required=True, help="crforge tables folder of one version")
    parser.add_argument("--key-map", default=str(DEFAULT_KEY_MAP))
    parser.add_argument("--decision-ticks", type=int, default=5)
    parser.add_argument("--wait-keep-every", type=int, default=10,
                        help="keep every n-th wait row (rows labelled with a command are all kept)")
    parser.add_argument("--battles-per-chunk", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0, help="stop after this many labelled")
    parser.add_argument("--start", type=int, default=0, help="first replay row of the file")
    parser.add_argument("--stop", type=int, default=0, help="replay row to stop before (0: all)")
    parser.add_argument("--keep-documents", action="store_true")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replays", required=True, help="an IL_Replay replays/part-*.parquet")
    parser.add_argument("--out", required=True)
    add_arguments(parser)
    args = parser.parse_args()
    summary = run(args)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
