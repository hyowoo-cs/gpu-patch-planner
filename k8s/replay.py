"""Replay trace jobs on a real Kubernetes API server and scheduler, and patch the nodes meanwhile.

Nodes are fake (no kubelet, no GPUs). This script plays the part of the kubelets and of a job
controller: a multi-node job runs once all its pods are bound, and loses its work back to the
last checkpoint when any pod is evicted. Time runs --speed times faster than real time.
"""
import argparse
import json
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from kubernetes import client, config
from kubernetes.client.rest import ApiException

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from patch_rollout import DONE, Rollout  # noqa: E402
from simulator import HOUR, Config, load, snapshot  # noqa: E402

GPU = "nvidia.com/gpu"


def quiet(f, *a, **k):
    try:
        return f(*a, **k)
    except ApiException as e:
        if e.status not in (404, 409):
            raise


class Replay:
    def __init__(self, api, cfg, speed, pool):
        self.api, self.c, self.speed, self.pool = api, cfg, speed, pool

    def now(self):
        return (time.time() - self.t0) * self.speed

    def reset(self):
        self.api.delete_collection_namespaced_pod("default", grace_period_seconds=0)
        while self.api.list_namespaced_pod("default", limit=1).items:
            time.sleep(.2)
        self.api.delete_collection_node()
        res = {GPU: "8", "cpu": "128", "memory": "1000Gi", "pods": "200"}

        def make(i):
            self.api.create_node({"metadata": {"name": f"gpu-{i:03d}"}})
            self.api.patch_node_status(f"gpu-{i:03d}", {"status": {
                "capacity": res, "allocatable": res,
                "conditions": [{"type": "Ready", "status": "True", "reason": "Fake", "message": "",
                                "lastHeartbeatTime": None, "lastTransitionTime": None}]}})
        list(self.pool.map(make, range(self.c.nodes)))
        for name, v in (("evicted", 1000), ("normal", 0)):
            quiet(client.SchedulingV1Api().create_priority_class, {
                "metadata": {"name": name}, "value": v, "preemptionPolicy": "Never"})

    def pod(self, j, k):
        n = f"j{j.n}-{j.epoch}-{k}"
        return n, {"metadata": {"name": n, "labels": {"job": str(j.n), "epoch": str(j.epoch)}},
                   "spec": {"priorityClassName": "evicted" if j.epoch else "normal",
                            "terminationGracePeriodSeconds": 0, "automountServiceAccountToken": False,
                            "containers": [{"name": "c", "image": "fake",
                                            "resources": {"limits": {GPU: str(j.per)}}}]}}

    def create(self, j):
        list(self.pool.map(lambda k: quiet(self.api.create_namespaced_pod, "default", self.pod(j, k)[1]),
                           range(j.nodes_n)))
        j.made = time.time()

    def delete(self, j):
        list(self.pool.map(lambda k: quiet(self.api.delete_namespaced_pod, self.pod(j, k)[0], "default",
                                           grace_period_seconds=0), range(j.nodes_n)))

    def bound(self):
        out, seen = {}, {}
        for p in self.api.list_namespaced_pod("default", resource_version="0").items:
            key = (int(p.metadata.labels["job"]), int(p.metadata.labels["epoch"]))
            seen.setdefault(key, set()).add(p.metadata.name)
            if p.spec.node_name:
                out[key] = out.get(key, 0) + 1
        return out, seen

    def run(self, jobs, strategy, seed, limit_s):
        running, queued, arrivals = jobs
        self.reset()
        every = running + queued + arrivals
        for n, j in enumerate(every):
            j.n, j.epoch, j.made = n, 0, 0
        live = sorted(running, key=lambda j: -j.nodes_n)
        for j in live:
            self.create(j)
        end = time.time() + 60
        while sum(self.bound()[0].values()) < sum(j.nodes_n for j in live):
            if time.time() > end:
                raise RuntimeError("could not place the jobs that were running at the start")
            time.sleep(.3)
        self.t0 = time.time()
        for j in live:
            j.start = 0.0
        for j in queued:
            self.create(j)
            live.append(j)
        roll = Rollout(self.api, strategy, self.c.batch,
                       lambda node: time.sleep(self.c.patch_s / self.speed), seed=seed, poll=.2)
        err = []

        def go():
            try:
                roll.run()
                err.append(None)
            except BaseException as e:  # reported below
                err.append(e)
        threading.Thread(target=go, daemon=True).start()
        lost = evicted = i = 0
        done_h = None
        while True:
            t = self.now()
            while i < len(arrivals) and arrivals[i].submit <= t:
                self.create(arrivals[i])
                live.append(arrivals[i])
                i += 1
            asked = time.time()
            on, seen = self.bound()
            t = self.now()
            for j in list(live):
                if j.made > asked - 1:
                    continue
                key = (j.n, j.epoch)
                missing = j.nodes_n - len(seen.get(key, ()))
                if j.start is not None and j.progress(t) >= j.dur:
                    self.delete(j)
                    live.remove(j)
                elif missing and j.start is not None:
                    p, d = j.progress(t), j.durable(t, self.c.ckpt_s)
                    lost += (p - d) * j.gpus
                    evicted += 1
                    self.delete(j)
                    j.saved, j.start, j.overhead, j.epoch = d, None, self.c.restart_s, j.epoch + 1
                    self.create(j)
                elif missing:
                    self.create(j)
                elif j.start is None and on.get(key, 0) == j.nodes_n:
                    j.start = t
            if err:
                if err[0]:
                    raise err[0]
                done_h = t / HOUR
                break
            if t > limit_s:
                break
            time.sleep(.1)
        nodes = self.api.list_node().items
        return dict(strategy=strategy, evictions=evicted, lost_gpuh=lost / HOUR, done_h=done_h,
                    patched=sum((n.metadata.labels or {}).get(DONE) == "v1" for n in nodes),
                    waiting_jobs=sum(j.start is None for j in live))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("trace")
    a.add_argument("--speed", type=float, default=120)
    a.add_argument("--starts", type=int, default=5)
    a.add_argument("--min-duration", type=float, default=600, help="skip arriving jobs shorter than this (s)")
    a.add_argument("--out", default="results/k8s.csv")
    a = a.parse_args()
    config.load_kube_config()
    if not client.Configuration.get_default_copy().host.startswith("https://127.0.0.1:"):
        raise SystemExit("replay.py deletes all nodes; it only runs against a local test control plane")
    cc = client.Configuration.get_default_copy()
    cc.connection_pool_maxsize = 64
    api = client.CoreV1Api(client.ApiClient(cc))
    import urllib3
    urllib3.disable_warnings()
    d = load(a.trace)
    lo, hi = pd.Timestamp("2023-03-14", tz="UTC"), pd.Timestamp("2023-08-15", tz="UTC")
    x = np.sort(np.random.default_rng(2026).random(40))  # the same 40 starts as experiment.py
    pick = x[np.linspace(0, 39, a.starts).round().astype(int)]
    cfg = Config(horizon_s=12 * HOUR)
    rows = []
    with ThreadPoolExecutor(32) as pool:
        for t0 in [lo + (hi - lo) * float(v) for v in pick]:
            for s in ("naive", "cordon-first"):
                r, q, n = snapshot(d, t0, cfg)
                n = [j for j in n if j.dur >= a.min_duration]
                row = {"t0": t0, **Replay(api, cfg, a.speed, pool).run((r, q, n), s, 0, 12 * HOUR)}
                print(json.dumps(row, default=str), flush=True)
                rows.append(row)
    pd.DataFrame(rows).to_csv(a.out, index=False)
