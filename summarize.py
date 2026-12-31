"""Turn results/runs.csv into results/summary.csv and print paired comparisons."""
import numpy as np
import pandas as pd

d = pd.read_csv("results/runs.csv")
base = d[d.policy == "none"].set_index(["exp", "t0"]).useful_gpuh
d["forgone_gpuh"] = [base["allckpt" if e == "allckpt" else "main", t] - u
                     for e, t, u in zip(d.exp, d.t0, d.useful_gpuh)]
cols = ["forgone_gpuh", "lost_gpuh", "evictions", "t50_h", "t95_h", "t100_h", "exposed_node_h"]
keys = ["exp", "policy", "deadline_s", "ckpt_s", "batch"]
d[d.policy != "none"].groupby(keys, dropna=False)[cols].mean().round(1).to_csv("results/summary.csv")

rng = np.random.default_rng(0)
for exp in ("main", "allckpt"):
    m = d[(d.exp == exp) & d.deadline_s.isna()]
    for col in ("evictions", "lost_gpuh", "forgone_gpuh"):
        p = m.pivot(index="t0", columns="policy", values=col)
        for a, b in (("rolling_cordon", "rolling_random"), ("kill_all", "rolling_random")):
            q = (p[a] - p[b]).to_numpy()
            ci = np.percentile(q[rng.integers(0, len(q), (5000, len(q)))].mean(1), [2.5, 97.5])
            print(f"{exp:8}{col:13}{a} vs {b}: {100 * q.mean() / p[b].mean():+.0f}%  mean diff {q.mean():.0f} "
                  f"(95% CI {ci[0]:.0f} to {ci[1]:.0f})  median diff {np.median(q):.0f}  better/same/worse "
                  f"{(q < -1e-6).sum()}/{(abs(q) <= 1e-6).sum()}/{(q > 1e-6).sum()}")
