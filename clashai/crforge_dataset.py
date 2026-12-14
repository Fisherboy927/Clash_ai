"""Build the crforge-labelled IL_Replay dataset shard by shard, and upload it to a private
Hugging Face dataset as it goes.

Each work unit is a slice of one IL_Replay replays shard: it is downloaded (once per shard),
labelled by `crforge_rows.run` into `<work>/part-XXXXXX-sK/`, uploaded to the dataset repo under
the same folder name, and deleted locally. A unit whose `<work>/done/<unit>.json` exists is
skipped, so a stopped run resumes where it left off.

Usage (HF_TOKEN must hold a write token; the repo is created private if missing):
    python -m clashai.crforge_dataset --install ../crforge/env/build/install/env \
        --tables ~/.crforge/tables/17.456.261210 --work data/crforge/v1 \
        --shards 0-50 --slices 4 --workers 3 --repo <user>/clash-crforge-il
Without --repo nothing is uploaded and the labelled folders are kept.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import shutil
import time
import urllib.request
from pathlib import Path

SOURCE = "https://huggingface.co/datasets/VanguardX101/IL_Replay/resolve/main/replays/"
ROWS_PER_SHARD = 5000

_worker = {}


def shard_list(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            first, last = part.split("-")
            for k in range(int(first), int(last) + 1):
                out.append(k)
        else:
            out.append(int(part))
    return out


def download(shard: int, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    name = f"part-{shard:06d}.parquet"
    target = folder / name
    if target.exists():
        return target
    partial = folder / (name + ".partial")
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(SOURCE + name, partial)
            partial.rename(target)
            return target
        except OSError:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("could not download " + name)


def init_worker(args) -> None:
    from . import crforge_convert as cc
    from . import crforge_rows as cr

    _worker["db"] = cc.CardDb(args.tables, args.key_map)
    _worker["crforge"] = cr.Crforge(args.install, args.tables, args.decision_ticks)


def label_unit(task) -> dict:
    from . import crforge_rows as cr

    args, shard, start, stop, unit, parquet = task
    unit_args = argparse.Namespace(**vars(args))
    unit_args.replays = str(parquet)
    unit_args.out = str(Path(args.work) / unit)
    unit_args.start = start
    unit_args.stop = stop
    unit_args.limit = 0
    unit_args.keep_documents = False
    summary = cr.run(unit_args, crforge=_worker["crforge"], db=_worker["db"])
    summary["unit"] = unit
    (Path(args.work) / "labelled" / (unit + ".json")).write_text(json.dumps(summary) + "\n")
    return summary


def upload(api, repo: str, folder: Path, unit: str) -> None:
    for attempt in range(4):
        try:
            api.upload_folder(folder_path=str(folder), path_in_repo=unit, repo_id=repo,
                              repo_type="dataset", commit_message="add " + unit)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(30 * (attempt + 1))


def main() -> None:
    from . import crforge_rows as cr

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--shards", default="0-50")
    parser.add_argument("--slices", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--repo", default="", help="private HF dataset repo to upload to")
    cr.add_arguments(parser)
    args = parser.parse_args()

    work = Path(args.work)
    done = work / "done"
    done.mkdir(parents=True, exist_ok=True)
    api = None
    if args.repo:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(args.repo, repo_type="dataset").private:
            raise SystemExit(args.repo + " is public: the rows must stay private")

    tasks = []
    for shard in shard_list(args.shards):
        size = ROWS_PER_SHARD // args.slices
        for k in range(args.slices):
            unit = f"part-{shard:06d}-s{k}"
            if (done / (unit + ".json")).exists():
                continue
            start = k * size
            stop = (k + 1) * size
            if k == args.slices - 1:
                stop = 0  # to the end of the file
            tasks.append((shard, start, stop, unit))
    print(len(tasks), "units to do", flush=True)

    downloads = work / "downloads"
    (work / "labelled").mkdir(parents=True, exist_ok=True)
    by_shard = {}
    for shard, start, stop, unit in tasks:
        by_shard.setdefault(shard, []).append(unit)

    # a unit labelled before a stop but not yet uploaded is uploaded first
    pending = []
    for shard, start, stop, unit in tasks:
        if (work / "labelled" / (unit + ".json")).exists():
            pending.append(unit)

    def finish(unit: str) -> None:
        summary = json.loads((work / "labelled" / (unit + ".json")).read_text())
        folder = work / unit
        if api is not None:
            upload(api, args.repo, folder, unit)
            shutil.rmtree(folder)
        (done / (unit + ".json")).write_text(json.dumps(summary) + "\n")
        shard = int(unit.split("-")[1])
        by_shard[shard].remove(unit)
        if len(by_shard[shard]) == 0:
            (downloads / f"part-{shard:06d}.parquet").unlink(missing_ok=True)
        print(unit, summary["labelled"], "battles", summary["totals"].get("rows_kept", 0),
              "rows", summary["seconds"], "s", flush=True)

    for unit in pending:
        finish(unit)

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context, initializer=init_worker,
                             initargs=(args,)) as pool:
        futures = []
        for shard, start, stop, unit in tasks:
            if unit in pending:
                continue
            parquet = download(shard, downloads)
            futures.append(pool.submit(label_unit, (args, shard, start, stop, unit, parquet)))
        # a worker killed (for example for memory) breaks the pool: rerun to resume
        for future in as_completed(futures):
            finish(future.result()["unit"])


if __name__ == "__main__":
    main()
