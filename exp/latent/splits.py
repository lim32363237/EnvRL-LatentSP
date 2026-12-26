"""Stable task split, independent of F/Q assignment."""

import hashlib
import json
import os
from pathlib import Path


def instance(game):
    return "/".join(Path(game).parts[-3:-1])


def partition(games):
    # Never validate on instances touched during the local CPU diagnostics.
    reserved = set(Path(__file__).with_name("pilot_train_ids.txt").read_text().splitlines())
    ordered = sorted(
        games,
        key=lambda g: (
            instance(g) in reserved,
            hashlib.sha256(("validation/" + instance(g)).encode()).digest(),
        ),
    )
    n = round(0.1 * len(ordered))
    return ordered[n:], ordered[:n]


def manifest():
    root = Path(os.environ["ALFWORLD_DATA"]) / "json_2.1.1"

    def collect(split):
        for path in (root / split).glob("*/*/game.tw-pddl"):
            if not (path.parent / "traj_data.json").exists() or "movable" in str(path) or "Sliced" in str(path):
                continue
            if json.loads(path.read_text()).get("solvable"):
                yield path

    train, val = partition(collect("train"))
    for split, paths in [("train", train), ("val", val), ("test", sorted(collect("valid_unseen")))]:
        for p in paths:
            print(split, instance(p), hashlib.sha256(p.read_bytes()).hexdigest(), sep="\t")


if __name__ == "__main__":
    manifest()
