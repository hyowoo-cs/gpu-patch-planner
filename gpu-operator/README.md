# Does the NVIDIA GPU Operator have this problem?

I read and ran the driver upgrade code in the GPU Operator (commit `e54aec5`, which uses
`k8s-operator-libs` `46abec60aee7`). The test makes one pass of the upgrade state machine over 20
outdated nodes, using a fake Kubernetes client, with `maxParallelUpgrades: 2` and
`maxUnavailable: 25%`.

| Before the upgrade | Nodes that start upgrading | Outdated nodes still open to new pods |
|---|---|---|
| No nodes cordoned | 2 | 18 |
| All nodes cordoned by hand | **20** | 0 |

1. **Outdated nodes stay open until their turn.** An evicted pod can restart on a node that has
   not been upgraded, and be evicted again.
2. **Cordoning every node first is not a safe workaround.** Nodes that are already cordoned skip
   the limit (`ProcessUpgradeRequiredNodes` in `upgrade_inplace.go`), so all 20 start together.
   The code does this on purpose, but the
   [documentation](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.3/gpu-driver-upgrades.html)
   says the upgrade does not progress when cordoned nodes already meet `maxUnavailable`.

I have not tested this on real GPU nodes.

## A proposed fix

[`cordon-pending-nodes.patch`](cordon-pending-nodes.patch) adds an option, `cordonPendingNodes`, to
`k8s-operator-libs` (commit `6865729`). It is off by default. When it is on:

- Outdated nodes are closed to new pods while they wait, and are marked with an annotation.
- Marked nodes still respect `maxParallelUpgrades`, and do not use up `maxUnavailable`.
- If any node fails its upgrade, the waiting nodes are opened again.
- A node that an administrator cordoned is never marked.

The library's existing tests pass with the patch. Five new tests run against a real Kubernetes API
server, including a full rollout of 10 nodes. The pod eviction steps are mocked.

Known limits: it does not cover requestor mode, waiting nodes stay closed if automatic upgrades are
switched off in the middle of a rollout, and new jobs may wait longer because less of the cluster is
open to them. NVIDIA has not reviewed it.

[k8s-operator-libs #159](https://github.com/NVIDIA/k8s-operator-libs/pull/159) changes how the
library restores cordoned nodes. At commit `bc3ba01` it does not change the limit behavior above,
but this patch would need to be adapted if it is merged.

## Run it

```bash
git clone https://github.com/NVIDIA/gpu-operator.git && cd gpu-operator && git checkout e54aec5
cp ../precordon_probe_test.go controllers/
go test ./controllers -run TestPreCordonProbe -v
```

The patch is a change to `k8s-operator-libs`, which NVIDIA publishes under the Apache License 2.0.
