"""Event-driven simulator: urgently patch every node of a busy GPU cluster.

Jobs (size, submit time, duration, type) come from a real trace. Node placement,
checkpoint interval, patch time and restart time are assumptions (see Config).
"""
import heapq
import math
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

HOUR = 3600.0
CHECKPOINTED = {"Pretrain", "SFT", "MLLM"}  # assumption: training saves, other work does not
POLICIES = ("none", "kill_all", "rolling_random", "rolling_least_loss", "rolling_cordon",
            "wait", "checkpoint_aware")


@dataclass
class Config:
    nodes: int = 286
    gpus: int = 8
    patch_s: float = 0.5 * HOUR        # an empty node is offline this long
    restart_s: float = 10 * 60.0       # an evicted job reloads this long before progressing
    ckpt_s: float = 2 * HOUR           # training saves every ckpt_s of progress
    deadline_s: float = 24 * HOUR      # wait / checkpoint_aware evict whatever is left here
    batch: float = 0.10                # rolling: share of nodes offline at once
    horizon_s: float = 168 * HOUR
    ckpt_types: str = "training"       # "training", or "all" if every job saves
    seed: int = 0


class Job:
    __slots__ = ("jid", "nodes_n", "per", "gpus", "dur", "ckpt", "submit", "saved",
                 "overhead", "start", "where", "epoch", "n", "made")

    def __init__(self, jid, nodes_n, gpus, dur, ckpt, submit, saved=0.0):
        self.jid, self.nodes_n, self.gpus = jid, int(nodes_n), int(gpus)
        self.per = math.ceil(self.gpus / self.nodes_n)
        self.dur, self.ckpt, self.submit, self.saved = float(dur), ckpt, submit, saved
        self.overhead, self.start, self.where, self.epoch = 0.0, None, None, 0

    def progress(self, t):
        if self.start is None:
            return self.saved
        return min(self.dur, self.saved + max(0.0, t - self.start - self.overhead))

    def durable(self, t, every):
        """Progress that survives an eviction at time t."""
        p = self.progress(t)
        return max(self.saved_floor(every), math.floor(p / every + 1e-9) * every) if self.ckpt else 0.0

    def saved_floor(self, every):
        return math.floor(self.saved / every + 1e-9) * every if self.ckpt else 0.0


class Simulator:
    def __init__(self, running, queued, arrivals, policy, cfg):
        assert policy in POLICIES
        self.c, self.policy, self.t = cfg, policy, 0.0
        self.free = np.full(cfg.nodes, cfg.gpus)
        self.on = [set() for _ in range(cfg.nodes)]
        self.patched = np.zeros(cfg.nodes, bool)
        self.offline = np.zeros(cfg.nodes, bool)
        self.patched_at = np.full(cfg.nodes, np.inf)
        self.waits = policy in ("wait", "checkpoint_aware")
        self.cordon = self.waits or policy == "rolling_cordon"  # new starts only on patched nodes
        self.heap, self.n = [], 0
        self.lost = 0.0
        self.evictions = 0
        self.rng = random.Random(cfg.seed)
        self.arrivals, self.ai = arrivals, 0
        self.jobs = running + queued + arrivals
        self.queue = []
        self.unplaced = 0
        for j in sorted(running, key=lambda j: (-j.per, -j.nodes_n)):
            if not self._place(j, initial=True):
                self.unplaced += 1
                self.queue.append(j)
        self.queue += queued
        self.initial = {j.jid: j.saved for j in self.jobs}

    # ---- helpers
    def _push(self, t, kind, x=None, e=0):
        self.n += 1
        heapq.heappush(self.heap, (t, self.n, kind, x, e))

    def _place(self, j, initial=False, held=None):
        ok = (self.free >= j.per) & ~self.offline
        if self.cordon and not initial:
            ok &= self.patched
        if held is not None:
            ok &= ~held
        idx = np.flatnonzero(ok)
        if len(idx) < j.nodes_n:
            return False
        # Prefer patched nodes, then the tightest fit.
        key = self.free[idx] - 100 * self.patched[idx]
        j.where = idx[np.argsort(key, kind="stable")[:j.nodes_n]]
        self.free[j.where] -= j.per
        for i in j.where:
            self.on[i].add(j)
        j.start = self.t
        j.epoch += 1
        self._push(self.t + j.overhead + j.dur - j.saved, "finish", j, j.epoch)
        return True

    def _release(self, j):
        self.free[j.where] += j.per
        for i in j.where:
            self.on[i].discard(j)
        j.where, j.start = None, None

    def _evict(self, j):
        p, d = j.progress(self.t), j.durable(self.t, self.c.ckpt_s)
        self.lost += (p - d) * j.gpus
        self.evictions += 1
        self._release(j)
        j.epoch += 1
        j.saved, j.overhead = d, self.c.restart_s
        self.queue.insert(0, j)

    def _patch(self, i):
        assert not self.on[i]
        self.offline[i] = True
        self._push(self.t + self.c.patch_s, "patched", int(i))

    def _jobs_on(self, nodes):
        """Distinct jobs on these nodes, in a fixed order so runs are repeatable."""
        return sorted({j for i in nodes for j in self.on[i]}, key=lambda j: str(j.jid))

    def _todo(self):
        return np.flatnonzero(~self.patched & ~self.offline)

    # ---- policies
    def _start(self):
        if self.policy == "none":
            return
        if self.policy == "kill_all":
            for j in self._jobs_on(range(self.c.nodes)):
                self._evict(j)
        if self.waits:
            self._push(self.c.deadline_s, "deadline")
        if self.policy == "checkpoint_aware":
            for j in self._jobs_on(range(self.c.nodes)):
                if j.ckpt:
                    p, k = j.progress(self.t), self.c.ckpt_s
                    wait = (math.floor(p / k + 1e-9) + 1) * k - p
                    self._push(self.t + wait, "evict", j, j.epoch)

    def _advance_patching(self):
        if self.policy == "none":
            return
        if self.policy in ("kill_all", "wait", "checkpoint_aware"):
            for i in self._todo():
                if not self.on[i]:
                    self._patch(i)
            return
        room = max(1, int(self.c.batch * self.c.nodes)) - int(self.offline.sum())
        while room > 0:
            todo = self._todo()
            if not len(todo):
                return
            idle = [k for k in todo if not self.on[k]]
            if self.policy == "rolling_cordon" and idle:
                i = idle[0]
            elif self.policy == "rolling_random":
                i = self.rng.choice(list(todo))
            else:
                loss = {j: (j.progress(self.t) - j.durable(self.t, self.c.ckpt_s)) * j.gpus
                        for k in todo for j in self.on[k]}
                i = min(todo, key=lambda k: sum(loss[j] for j in self.on[k]))
            for j in self._jobs_on([i]):
                self._evict(j)
            self._patch(i)
            room -= 1

    def _schedule(self):
        """FIFO with backfill; the first blocked job holds idle nodes so it cannot starve."""
        failed, held, keep = set(), None, []
        for n, j in enumerate(self.queue):
            if n >= 300:
                keep += self.queue[n:]
                break
            shape = (j.nodes_n, j.per)
            if shape in failed or not self._place(j, held=held):
                failed.add(shape)
                keep.append(j)
                if held is None:
                    idle = np.flatnonzero((self.free == self.c.gpus) & ~self.offline
                                          & (self.patched | (not self.cordon)))
                    held = np.zeros(self.c.nodes, bool)
                    held[idle[:j.nodes_n]] = True
        self.queue = keep

    def run(self):
        self._start()
        self._advance_patching()
        self._schedule()
        while True:
            ta = self.arrivals[self.ai].submit if self.ai < len(self.arrivals) else math.inf
            th = self.heap[0][0] if self.heap else math.inf
            t = min(ta, th)
            if t > self.c.horizon_s:
                break
            self.t = t
            while self.ai < len(self.arrivals) and self.arrivals[self.ai].submit <= t:
                self.queue.append(self.arrivals[self.ai])
                self.ai += 1
            while self.heap and self.heap[0][0] <= t:
                _, _, kind, x, e = heapq.heappop(self.heap)
                if kind == "finish" and x.epoch == e:
                    self._release(x)
                    x.saved, x.epoch = x.dur, x.epoch + 1  # cancels any pending eviction
                elif kind == "patched":
                    self.offline[x], self.patched[x], self.patched_at[x] = False, True, t
                elif kind == "evict" and x.epoch == e:
                    self._evict(x)
                elif kind == "deadline":
                    for j in self._jobs_on(self._todo()):
                        self._evict(j)
            self._advance_patching()
            self._schedule()
            assert (self.free >= 0).all() and (self.free <= self.c.gpus).all()
        self.t = self.c.horizon_s
        useful = sum((j.progress(self.t) - self.initial[j.jid]) * j.gpus for j in self.jobs)
        at = np.minimum(np.sort(self.patched_at), self.c.horizon_s) / HOUR
        return dict(policy=self.policy, useful_gpuh=useful / HOUR, lost_gpuh=self.lost / HOUR,
                    evictions=self.evictions, t50_h=at[len(at) // 2 - 1],
                    t95_h=at[math.ceil(.95 * len(at)) - 1], t100_h=at[-1],
                    exposed_node_h=at.sum(), all_patched=bool(self.patched.all()),
                    unplaced=self.unplaced)


def load(path):
    d = pd.read_csv(path)
    d = d[(d.gpu_num > 0) & d.end_time.notna()].copy()
    for c in ("submit_time", "start_time", "end_time"):
        d[c] = pd.to_datetime(d[c], utc=True, format="mixed")
    return d[d.duration > 0].sort_values("submit_time")


def snapshot(d, t0, cfg):
    """Fresh Job objects: running at t0, waiting at t0, and arriving within the horizon."""
    end = t0 + pd.Timedelta(seconds=cfg.horizon_s)

    def make(x, run):
        out = []
        for r in x.itertuples():
            out.append(Job(r.job_id, r.node_num, r.gpu_num, r.duration, cfg.ckpt_types == "all" or r.type in CHECKPOINTED,
                           (r.submit_time - t0).total_seconds(),
                           (t0 - r.start_time).total_seconds() if run else 0.0))
        return out
    run = d[(d.start_time <= t0) & (d.end_time > t0)]
    wait = d[(d.submit_time <= t0) & (d.start_time > t0)]
    new = d[(d.submit_time > t0) & (d.submit_time <= end)]
    return make(run, True), make(wait, False), make(new, False)
