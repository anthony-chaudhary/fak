package main

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fp4CounterBackend reports only the DS4.1 FP4 launch counter; the embedded nil
// Backend panics on any other call, so the test fails if the closure reaches further.
type fp4CounterBackend struct {
	compute.Backend
	launches uint64
}

func (b *fp4CounterBackend) Name() string          { return "fp4-counter-test" }
func (b *fp4CounterBackend) V41FP4Available() bool { return true }
func (b *fp4CounterBackend) V41FP4UploadWeight(_, _ []byte, _ float32, _, _ int) (compute.V41FP4Handle, error) {
	return nil, nil
}
func (b *fp4CounterBackend) V41FP4GEMM(compute.V41FP4Handle, compute.Tensor, int) (compute.Tensor, error) {
	return compute.Tensor{}, nil
}
func (b *fp4CounterBackend) V41FP4LaunchCount() (uint64, error) { return b.launches, nil }

// The FP4 launch counter must reach the logit dump counters, or the KL receipt can
// never record a native-path run.
func TestLogitRouteCountersCarryV41FP4Launches(t *testing.T) {
	b := &fp4CounterBackend{launches: 7}
	got := logitRouteCounters(b)()
	if got["v41_fp4_gemm_launches"] != 7 {
		t.Fatalf("v41_fp4_gemm_launches=%d, want 7 (counters=%v)", got["v41_fp4_gemm_launches"], got)
	}
}
