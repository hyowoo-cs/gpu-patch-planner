#!/usr/bin/env bash
# Start etcd, kube-apiserver and kube-scheduler on localhost for testing. No kubelets.
# Usage: start_control_plane.sh BIN_DIR WORK_DIR
set -euo pipefail
B=$1; W=$2; mkdir -p "$W"
export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
openssl genrsa -out "$W/sa.key" 2048 2>/dev/null
echo 'test-only,admin,admin,"system:masters"' > "$W/tokens.csv"
cat > "$W/kubeconfig" <<K
apiVersion: v1
kind: Config
clusters: [{name: t, cluster: {server: "https://127.0.0.1:26443", insecure-skip-tls-verify: true}}]
users: [{name: t, user: {token: test-only}}]
contexts: [{name: t, context: {cluster: t, user: t}}]
current-context: t
K
cat > "$W/sched.yaml" <<K
apiVersion: kubescheduler.config.k8s.io/v1
kind: KubeSchedulerConfiguration
clientConnection: {kubeconfig: "$W/kubeconfig", qps: 1000, burst: 2000}
leaderElection: {leaderElect: false}
podInitialBackoffSeconds: 1
podMaxBackoffSeconds: 1
profiles:
- schedulerName: default-scheduler
  pluginConfig:
  - name: NodeResourcesFit
    args: {scoringStrategy: {type: MostAllocated, resources: [{name: nvidia.com/gpu, weight: 1}]}}
K
"$B/etcdmini" --data-dir="$W/etcd" > "$W/etcd.log" 2>&1 & echo $! > "$W/pids"
sleep 2
"$B/kube-apiserver" --etcd-servers=http://127.0.0.1:22379 --secure-port=26443 --bind-address=127.0.0.1 \
  --cert-dir="$W/certs" --token-auth-file="$W/tokens.csv" --authorization-mode=RBAC \
  --service-account-issuer=https://t --service-account-key-file="$W/sa.key" --service-account-signing-key-file="$W/sa.key" \
  --disable-admission-plugins=ServiceAccount,TaintNodesByCondition --service-cluster-ip-range=10.0.0.0/24 \
  --max-requests-inflight=2000 --max-mutating-requests-inflight=1000 > "$W/api.log" 2>&1 & echo $! >> "$W/pids"
for i in $(seq 60); do curl -sk -H 'Authorization: Bearer test-only' https://127.0.0.1:26443/readyz | grep -q ok && break; sleep 1; done
"$B/kube-scheduler" --config="$W/sched.yaml" --secure-port=0 > "$W/sched.log" 2>&1 & echo $! >> "$W/pids"
echo ready
