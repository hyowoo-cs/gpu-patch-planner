# gpu-patch-planner

**When every GPU server needs an urgent security patch, how should you empty them?**

This simulator replays real AI jobs on a 286-server, 2,288-GPU cluster and compares ways to
patch every server.

## Main result

A plain rolling patch (10% of servers at a time) lets evicted jobs restart on servers that are
not patched yet, so the same large job can be killed more than once. One rule fixes most of it:
**start jobs only on servers that are already patched.**

Average over 40 random start times, each followed for 7 days:

| Strategy | All servers patched | Jobs evicted | GPU-hours of work lost |
|---|---|---|---|
| Rolling, random order | 5.5 h | 69.8 | 10,636 |
| Rolling, least loss first | 5.5 h | 34.9 | 8,199 |
| **Rolling, restart on patched servers only** | **5.5 h** | **26.1** | **7,439** |
| Stop everything at once | 0.5 h | 53.8 | 8,367 |
| Evict after a checkpoint, 8 h limit | 8.4 h | 22.6 | 6,508 |

Against random rolling, the rule cut lost work by **30%** in the same time, and it was better in
39 of 40 starts (95% CI of the mean saving: 2,516 to 3,881 GPU-hours).

## Tested on a real Kubernetes scheduler

`k8s/patch_rollout.py` applies the rule through the Kubernetes API: close every unpatched node to
new pods, then drain in batches of 10%. I ran it against a real API server and scheduler
(v1.34) with 286 fake GPU nodes and jobs from the trace, at 120 times real speed.

![GPU-hours lost by strategy](results/k8s.png)

| Average of 5 start times | Naive rolling | Restart on patched servers only |
|---|---|---|
| Time to patch all servers | 5.6 h | 5.6 h |
| Jobs evicted | 102 | **24** |
| GPU-hours of work lost | 11,933 | **8,189 (31% less)** |

The rule won in all 5 starts, but the saving ranged from 6% to 70%. These runs skip arriving jobs
shorter than 10 minutes, so they are not directly comparable with the table above.

## Checked on a real GPU: when you evict matters

`gpu/restart_test.py` trains a 218-million-parameter transformer on one NVIDIA T4, kills it without
warning, and times how long it takes to get back to the same step.

| Killed | Restart | Back to the same step |
|---|---|---|
| Just after a checkpoint | 6.3 s | **6.6 s** |
| Just before the next checkpoint | 6.3 s | **24.2 s** |

Medians of 5 trials each, with a checkpoint every 60 steps. The restart costs the same, but evicting
just before a save made recovery 3.7 times longer. This supports the idea behind the
checkpoint-aware strategy. It does not replace the 10-minute restart time assumed in the
simulator: large jobs also wait for machines, start on many servers and load much bigger files.

## The same gap in the NVIDIA GPU Operator

The GPU Operator's driver upgrade code also leaves outdated nodes open until their turn. Closing
them all by hand is not a safe workaround: in a test of its code with a limit of 2 nodes, all 20
started at once. Details, the test and a proposed fix are in
[`gpu-operator/`](gpu-operator/README.md).

## What does not hold up

- **Total useful work over the week is a weaker result.** The rule is 32% better on average, but
  slightly worse in 25 of 40 starts. A few very bad rolling runs drive the average.
- **Checkpoints matter a lot.** The trace does not record them. By default only training jobs
  save, every 2 hours. If every job saves, the rule cuts lost work by 77% instead of 30%, and
  evicting right after a checkpoint loses almost nothing.

## Assumptions

| Item | Value | Source |
|---|---|---|
| Job size, submit time, duration, type | per job | AcmeTrace, Seren cluster |
| Which server each job runs on | tightest fit | assumed, not in the trace |
| Patch time per empty server | 30 min | assumed |
| Restart time after eviction | 10 min | assumed |
| Scheduling | first come first served with backfill | assumed |

The patching results are simulations, not tests on real servers. Stopping everything at once also assumes that
all servers can be patched in parallel. The jobs are from 2023.

## Run it

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/InternLM/AcmeTrace.git
python -m pytest -q
python experiment.py AcmeTrace/data/job_trace/trace_seren.csv
python summarize.py
```

To plan a rollout on your own cluster (this only prints the plan):

```bash
python k8s/patch_rollout.py --selector nvidia.com/gpu.present=true --batch 0.10
```

It has not been used on real GPU servers. Try it on a test cluster before you add `--execute`.

`k8s/replay.py` repeats the Kubernetes test. **It deletes every node object and every pod in the
default namespace, so run it only on a throwaway control plane.**
`k8s/start_control_plane.sh` starts one from local binaries: `kube-apiserver`, `kube-scheduler`,
and `etcdmini`, a small program that runs etcd's `embed` package on port 22379.

## Data

Jobs come from [AcmeTrace](https://github.com/InternLM/AcmeTrace) (Shanghai AI Lab, CC BY 4.0),
described in *Characterization of Large Language Model Development in the Datacenter*, NSDI '24.
The trace is not copied into this repository.
