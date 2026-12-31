"""Run every policy from the same 40 random moments and write results/*.csv."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from simulator import HOUR, Config, Simulator, load, snapshot

DATA = None


def init(path):
    global DATA
    DATA = load(path)


def one(a):
    t0, exp, policy, kw = a
    cfg = Config(**kw)
    r = Simulator(*snapshot(DATA, t0, cfg), policy, cfg).run()
    return {"t0": t0, "exp": exp, **{k: v / HOUR if k.endswith("_s") else v for k, v in kw.items()}, **r}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--starts", type=int, default=40)
    n = ap.parse_args()
    rng = np.random.default_rng(2026)
    lo, hi = pd.Timestamp("2023-03-14", tz="UTC"), pd.Timestamp("2023-08-15", tz="UTC")
    starts = [lo + (hi - lo) * float(x) for x in np.sort(rng.random(n.starts))]
    tasks = []
    for t in starts:
        add = lambda exp, p, **kw: tasks.append((t, exp, p, kw))
        for p in ("none", "kill_all", "rolling_random", "rolling_least_loss", "rolling_cordon"):
            add("main", p)
        for d in (4, 8, 12, 24, 48, 72):
            for p in ("wait", "checkpoint_aware"):
                add("main", p, deadline_s=d * HOUR)
        for p in ("none", "kill_all", "rolling_random", "rolling_least_loss", "rolling_cordon"):
            add("allckpt", p, ckpt_types="all")
        for d in (4, 8, 24, 72):
            for p in ("wait", "checkpoint_aware"):
                add("allckpt", p, deadline_s=d * HOUR, ckpt_types="all")
        for c in (0.5, 8):
            for p in ("kill_all", "rolling_random", "rolling_least_loss", "rolling_cordon"):
                add("ckpt", p, ckpt_s=c * HOUR)
            for p in ("wait", "checkpoint_aware"):
                add("ckpt", p, ckpt_s=c * HOUR, deadline_s=8 * HOUR)
        for b in (0.05, 0.25):
            add("batch", "rolling_random", batch=b)
    with ProcessPoolExecutor(initializer=init, initargs=(n.trace,)) as ex:
        rows = list(ex.map(one, tasks, chunksize=8))
    pd.DataFrame(rows).to_csv("results/runs.csv", index=False)
    print(len(rows), "runs")
