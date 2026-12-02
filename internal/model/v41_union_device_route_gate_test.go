package model

import "testing"

// The union cohort dispatches the device routed SwiGLU and BF16 publish seams, whose numerics
// differ from the host route. With union on and either seam not opted in by its own env, the
// cohort is not offered (one device_route_off decline per group) and the default route runs.
// fak-test:runtime fast est=20ms lane=default
func TestV41UnionCohortNeedsDeviceRoute(t *testing.T) {
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "on")
	t.Setenv("FAK_CUDA_V41_BF16_PUBLISH", "")
	t.Setenv("FAK_CUDA_V41_ROUTED_SWIGLU", "")
	before := v41GroupedPathSnapshot()["union_decline_device_route_off"]
	if v41UnionCohortAdmitted() {
		t.Fatal("union admitted without the device route opted in")
	}
	if d := v41GroupedPathSnapshot()["union_decline_device_route_off"] - before; d != 1 {
		t.Fatalf("device_route_off declines=%d, want 1", d)
	}
	t.Setenv("FAK_CUDA_V41_BF16_PUBLISH", "on")
	if v41UnionCohortAdmitted() {
		t.Fatal("BF16 publish alone admitted the union cohort")
	}
	t.Setenv("FAK_CUDA_V41_ROUTED_SWIGLU", "on")
	if !v41UnionCohortAdmitted() {
		t.Fatal("both device seams opted in must admit the union cohort")
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestV41UnionCohortUnchangedWithUnionOff(t *testing.T) {
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "")
	if !v41UnionCohortAdmitted() {
		t.Fatal("union off must always admit the historical cohort")
	}
}
