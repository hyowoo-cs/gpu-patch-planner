"""Roll an urgent patch across a Kubernetes GPU cluster.

cordon-first  close every unpatched node to new pods, then drain in batches. An evicted
              job can only restart on a patched node, so it is not evicted twice.
naive         drain in batches and leave the other unpatched nodes open.

Prints the plan and changes nothing unless --execute is given.
"""
import argparse
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from kubernetes import client, config
from kubernetes.client.rest import ApiException

DONE = "gpu-patch-planner/patched"


class Rollout:
    def __init__(self, api, strategy, batch, patch, selector="", seed=0, version="v1", poll=1.0):
        self.api, self.strategy, self.batch = api, strategy, batch
        self.patch, self.selector, self.version, self.poll = patch, selector, version, poll
        self.rng = random.Random(seed)

    def nodes(self):
        return self.api.list_node(label_selector=self.selector).items

    def pending(self):
        return [n for n in self.nodes() if (n.metadata.labels or {}).get(DONE) != self.version]

    def cordon(self, name, on=True):
        self.api.patch_node(name, {"spec": {"unschedulable": on or None}})

    def pods(self, node=None):
        """Evictable pods by node. DaemonSet and static pods stay, as in kubectl drain."""
        out = {}
        for p in self.api.list_pod_for_all_namespaces(
                field_selector=f"spec.nodeName={node}" if node else "").items:
            owners = {o.kind for o in p.metadata.owner_references or []}
            mirror = "kubernetes.io/config.mirror" in (p.metadata.annotations or {})
            if p.spec.node_name and not owners & {"DaemonSet"} and not mirror \
                    and p.status.phase not in ("Succeeded", "Failed"):
                out.setdefault(p.spec.node_name, []).append(p)
        return out

    def drain(self, name):
        while True:
            left = self.pods(name).get(name, [])
            if not left:
                return
            for p in left:
                if p.metadata.deletion_timestamp:
                    continue
                body = client.V1Eviction(metadata=client.V1ObjectMeta(
                    name=p.metadata.name, namespace=p.metadata.namespace))
                try:
                    self.api.create_namespaced_pod_eviction(p.metadata.name, p.metadata.namespace, body)
                except ApiException as e:
                    if e.status not in (404, 429):  # gone, or a PodDisruptionBudget says wait
                        raise
            time.sleep(self.poll)

    def one(self, name):
        self.cordon(name)
        self.drain(name)
        self.patch(name)
        self.api.patch_node(name, {"metadata": {"labels": {DONE: self.version}},
                                   "spec": {"unschedulable": (name in self.keep_closed) or None}})

    def run(self):
        pending = self.pending()
        todo = [n.metadata.name for n in pending]
        self.keep_closed = {n.metadata.name for n in pending if n.spec.unschedulable}
        size = max(1, int(self.batch * len(self.nodes())))
        if self.strategy == "cordon-first":
            for n in todo:
                self.cordon(n)
        self.rng.shuffle(todo)
        active = {}
        with ThreadPoolExecutor(size) as ex:
            while todo or active:
                for n in [n for n, f in active.items() if f.done()]:
                    active.pop(n).result()
                if todo and len(active) < size:
                    busy = self.pods() if self.strategy == "cordon-first" else {}
                    todo.sort(key=lambda n: bool(busy.get(n)))  # empty nodes first
                    while todo and len(active) < size:
                        n = todo.pop(0)
                        active[n] = ex.submit(self.one, n)
                time.sleep(self.poll / 4)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--strategy", choices=("cordon-first", "naive"), default="cordon-first")
    a.add_argument("--batch", type=float, default=0.10, help="share of nodes offline at once")
    a.add_argument("--selector", default="nvidia.com/gpu.present=true")
    a.add_argument("--version", default="v1", help="label value that marks a node as patched")
    a.add_argument("--patch-command", help="command run for each empty node; {node} is its name")
    a.add_argument("--execute", action="store_true")
    a = a.parse_args()
    config.load_kube_config()

    def patch(node):
        subprocess.run([x.replace("{node}", node) for x in a.patch_command.split()], check=True)
    r = Rollout(client.CoreV1Api(), a.strategy, a.batch, patch, a.selector, version=a.version)
    todo = r.pending()
    print(f"{len(todo)} nodes to patch, {max(1, int(a.batch * len(r.nodes())))} at a time, {a.strategy}")
    if not a.execute:
        print("Plan only. Add --execute and --patch-command to start.")
        return
    if not a.patch_command:
        raise SystemExit("--execute needs --patch-command")
    r.run()


if __name__ == "__main__":
    main()
