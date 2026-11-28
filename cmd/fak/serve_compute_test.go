package main

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func serveComputeBackendMessages(rt *serveRuntime) []string {
	var out []string
	for _, m := range rt.startupMessages {
		if m.Kind == "compute-backend" {
			out = append(out, m.Text)
		}
	}
	return out
}

// fak-test:runtime fast est=50ms lane=default
func TestServeComputeProxyOnlyStageRecordsUpstreamOwnership(t *testing.T) {
	sf := independentProxyComputeFlags(t, "--base-url", "http://127.0.0.1:18091/v1")
	rt := &serveRuntime{}
	if err := rt.resolveComputeWithEnv(sf, func(string) string { return "" }); err != nil {
		t.Fatalf("proxy-only compute stage refused: %v", err)
	}
	msgs := serveComputeBackendMessages(rt)
	if len(msgs) != 1 || msgs[0] != "upstream planner owns model execution" {
		t.Fatalf("compute-backend startup messages = %q, want the upstream-ownership line only", msgs)
	}
	if rt.chatBackend != nil || rt.useMetal || rt.requireDeviceExecution || rt.ep.ranks != 0 {
		t.Fatalf("proxy-only stage resolved local compute: backend=%v metal=%v device=%v ep=%+v", rt.chatBackend, rt.useMetal, rt.requireDeviceExecution, rt.ep)
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestServeComputeGetenvSelectsNativeCompute(t *testing.T) {
	for _, key := range []string{"FAK_BACKEND", "FAK_METAL", agent.ExpertSpillEnv, FakExpertRingBytesEnv, "FAK_EP_RANK", "FAK_EP_COORD_ADDR", "FAK_CUDA_GRAPH", "FAK_UP_KV_PRECISION"} {
		t.Run(key, func(t *testing.T) {
			sf := independentProxyComputeFlags(t, "--base-url", "http://127.0.0.1:18091/v1")
			rt := &serveRuntime{}
			getenv := func(name string) string {
				if name == key {
					return "1"
				}
				return ""
			}
			proxyOnly, err := rt.selectProxyOnlyCompute(sf, getenv)
			if err != nil {
				t.Fatalf("selection errored: %v", err)
			}
			if proxyOnly {
				t.Fatalf("%s set through getenv still selected proxy-only compute", key)
			}
			if msgs := serveComputeBackendMessages(rt); len(msgs) != 0 {
				t.Fatalf("native selection recorded proxy ownership: %q", msgs)
			}
		})
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestServeComputeSelectionWrapsIncompleteFlags(t *testing.T) {
	_, err := (&serveRuntime{}).selectProxyOnlyCompute(&serveFlags{}, func(string) string { return "" })
	if err == nil || !strings.HasPrefix(err.Error(), "fak serve: ") {
		t.Fatalf("incomplete flags error = %v, want a fak serve: refusal", err)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestServeComputeRankTopology(t *testing.T) {
	cases := []struct {
		ep, tp  int
		sharded bool
		refuse  string
	}{
		{ep: 1, tp: 1},
		{ep: 2, tp: 2},
		{ep: 4, tp: 1, sharded: true},
		{ep: 2, tp: 2, sharded: true, refuse: "does not combine with --tensor-parallel"},
		{ep: 2, tp: 4, refuse: "must match when both are >1"},
	}
	for _, c := range cases {
		err := validateServeRankTopology(c.ep, c.tp, c.sharded)
		if c.refuse == "" && err != nil {
			t.Fatalf("ep=%d tp=%d sharded=%v refused: %v", c.ep, c.tp, c.sharded, err)
		}
		if c.refuse != "" && (err == nil || !strings.Contains(err.Error(), c.refuse)) {
			t.Fatalf("ep=%d tp=%d sharded=%v error = %v, want %q", c.ep, c.tp, c.sharded, err, c.refuse)
		}
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestServeComputeRankPlanRequiresDeviceCollective(t *testing.T) {
	t.Setenv("FAK_EP_RANK", "")
	t.Setenv("FAK_EP_COORD_ADDR", "")
	if ep, err := resolveServeRankPlan(1, 1, nil); err != nil || ep.sharded || ep.ranks != 1 {
		t.Fatalf("single-rank plan = %+v, %v; want unsharded rank world of 1", ep, err)
	}
	if _, err := resolveServeRankPlan(0, 1, nil); err == nil || !strings.Contains(err.Error(), "must be >= 1") {
		t.Fatalf("zero expert-parallel error = %v", err)
	}
	if _, err := resolveServeRankPlan(1, 2, nil); err == nil || !strings.Contains(err.Error(), "Caps().Collective") {
		t.Fatalf("tensor-parallel without a collective backend error = %v", err)
	}
	t.Setenv("FAK_EP_COORD_ADDR", "127.0.0.1:29500")
	if ep, err := resolveServeRankPlan(2, 1, nil); err != nil || !ep.sharded {
		t.Fatalf("sharded EP plan = %+v, %v; want sharded without the device-collective gate", ep, err)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestServeComputePQ2RefusesDeviceAndQ4KOff(t *testing.T) {
	noEnv := func(string) string { return "" }
	if err := refuseServePQ2DeviceBackend(false, true, nil, func(string) string { return "0" }); err != nil {
		t.Fatalf("non-PQ2 checkpoint refused: %v", err)
	}
	if err := refuseServePQ2DeviceBackend(true, false, nil, noEnv); err != nil {
		t.Fatalf("PQ2 checkpoint on CPU refused: %v", err)
	}
	q4kOff := func(name string) string {
		if name == "FAK_Q4K" {
			return "0"
		}
		return ""
	}
	if err := refuseServePQ2DeviceBackend(true, false, nil, q4kOff); err == nil || !strings.Contains(err.Error(), "unset FAK_Q4K=0") {
		t.Fatalf("PQ2 with FAK_Q4K=0 error = %v", err)
	}
	if servePQ2CheckpointAt("  ") || servePQ2CheckpointAt(t.TempDir()) {
		t.Fatal("blank path or directory classified as a PQ2 checkpoint")
	}
}
