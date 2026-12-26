"""Summarize real validation curves. Never extrapolate an unfinished run."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def auc(points, budget):
    x, y = np.asarray(points, dtype=float).T
    if (
        x[0] != 0
        or x[-1] < budget
        or (np.diff(x) <= 0).any()
        or not np.isfinite([x, y]).all()
        or ((y < 0) | (y > 1)).any()
    ):
        raise ValueError("missing baseline, incomplete budget or invalid curve")
    grid = np.append(x[x < budget], budget)
    values = np.interp(grid, x, y)
    return float((np.diff(grid) * (values[1:] + values[:-1]) / 2).sum() / budget), float(values[-1])


def summarize(paths, budget):
    from scipy.stats import t

    arms = defaultdict(dict)
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        arm, seed = rows[0]["arm"], rows[0]["seed"]
        if seed in arms[arm] or any((r["arm"], r["seed"]) != (arm, seed) for r in rows):
            raise ValueError("mixed or duplicate run")
        a, last = auc([(r["actions"], r["success"]) for r in rows], budget)
        arms[arm][seed] = a
        print(json.dumps(dict(arm=arm, seed=seed, auc=a, final=last)))
    for first, second in [("V", "R"), ("T", "R"), ("V", "T"), ("VP", "V"), ("P", "R"), ("VP", "VP-perm")]:
        seeds = sorted(arms[first].keys() & arms[second].keys())
        if not seeds:
            continue
        diffs = np.array([arms[first][s] - arms[second][s] for s in seeds])
        mean = diffs.mean()
        width = (
            t.ppf(0.975, len(seeds) - 1) * diffs.std(ddof=1) / np.sqrt(len(seeds)) if len(seeds) > 1 else None
        )
        print(
            json.dumps(
                dict(
                    pair=[first, second],
                    seeds=seeds,
                    differences=diffs.tolist(),
                    mean=mean,
                    ci95=None if width is None else [mean - width, mean + width],
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("budget", type=int)
    parser.add_argument("curves", type=Path, nargs="+")
    args = parser.parse_args()
    summarize(args.curves, args.budget)
