package controllers

import (
	"context"
	"fmt"
	"testing"

	"github.com/NVIDIA/k8s-operator-libs/api/upgrade/v1alpha1"
	"github.com/NVIDIA/k8s-operator-libs/pkg/upgrade"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/record"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func TestPreCordonProbe(t *testing.T) {
	for _, preCordon := range []bool{false, true} {
		upgrade.SetDriverName("gpu")
		key := upgrade.GetUpgradeStateLabelKey()
		b := fake.NewClientBuilder()
		state := upgrade.NewClusterUpgradeState()
		for i := 0; i < 20; i++ {
			n := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: fmt.Sprintf("n%02d", i),
				Labels: map[string]string{key: upgrade.UpgradeStateUpgradeRequired}, Annotations: map[string]string{}},
				Spec: corev1.NodeSpec{Unschedulable: preCordon},
				Status: corev1.NodeStatus{Conditions: []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}}}}
			b = b.WithObjects(n)
		}
		c := b.Build()
		list := &corev1.NodeList{}
		require.NoError(t, c.List(context.Background(), list))
		for i := range list.Items {
			state.NodeStates[upgrade.UpgradeStateUpgradeRequired] = append(state.NodeStates[upgrade.UpgradeStateUpgradeRequired],
				&upgrade.NodeUpgradeState{Node: &list.Items[i], DriverPod: &corev1.Pod{}, DriverDaemonSet: &appsv1.DaemonSet{}})
		}
		m, err := upgrade.NewClusterUpgradeStateManager(logr.Discard(), &rest.Config{Host: "http://127.0.0.1:1"}, c,
			record.NewFakeRecorder(1000), upgrade.StateOptions{})
		require.NoError(t, err)
		mu := intstr.FromString("25%")
		require.NoError(t, m.ApplyState(context.Background(), &state,
			&v1alpha1.DriverUpgradePolicySpec{AutoUpgrade: true, MaxParallelUpgrades: 2, MaxUnavailable: &mu}))
		require.NoError(t, c.List(context.Background(), list))
		started, open := 0, 0
		for _, n := range list.Items {
			if n.Labels[key] == upgrade.UpgradeStateCordonRequired {
				started++
			} else if !n.Spec.Unschedulable {
				open++
			}
		}
		t.Logf("preCordon=%v limit=2 of 20: started=%d, outdated and open to new pods=%d", preCordon, started, open)
	}
}
