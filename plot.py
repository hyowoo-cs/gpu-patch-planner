"""Draw results/k8s.png from results/k8s.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = pd.read_csv("results/k8s.csv", parse_dates=["t0"])
p = d.pivot(index="t0", columns="strategy", values="lost_gpuh")
x, w = np.arange(len(p)), 0.34
plt.rcParams.update({"font.size": 11, "text.color": "#191919"})
f, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
for k, (s, name, c) in enumerate((("naive", "Naive rolling patch", "#257de0"),
                                  ("cordon-first", "Restart on patched servers only", "#f47230"))):
    v = p[s].to_numpy() / 1000
    xs = x + (k - .5) * (w + .03)
    ax.bar(xs, v, w, color=c, label=name)
    for a, b in zip(xs, v):
        ax.text(a, b + .25, f"{b:.1f}k", ha="center", color="#191919", fontsize=10)
ax.set_xticks(x, [f"{t:%b} {t.day}" for t in p.index])
ax.set_yticks([0, 5, 10, 15], ["0", "5k", "10k", "15k"])
ax.set_ylim(0, 18.5)
ax.tick_params(length=0, colors="#666666")
ax.grid(axis="y", color="#e6e6e6", lw=.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#bbbbbb")
saving = 100 * (1 - p["cordon-first"].mean() / p["naive"].mean())
f.suptitle(f"One scheduling rule cut lost GPU work by {saving:.0f}%", x=.06, y=.98, ha="left", fontsize=15, weight="bold")
f.text(.06, .885, "GPU-hours of work lost while patching 286 servers, by start date in 2023", color="#666666")
f.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.05, .875), ncols=2, frameon=False)
f.text(.06, .02, "Real jobs (AcmeTrace) on a real Kubernetes scheduler. Nodes and patch times are simulated.", color="#666666", fontsize=9)
f.subplots_adjust(left=.06, right=.98, top=.77, bottom=.14)
f.savefig("results/k8s.png")
