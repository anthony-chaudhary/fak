package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41PrefillUnionDeclineWitness keeps the union arm declining (V41RoutedExpertGroupAvailable is
// false for every dtype) while exposing the down panel row and swiglu chunk consumers. Each
// consumer call is counted so the test can prove the fallback reaches the same consumers as the
// historical prefill route.
type v41PrefillUnionDeclineWitness struct {
	*v41UnionGroupWitness
	panelRows   int
	swigluChunk int
}

func (b *v41PrefillUnionDeclineWitness) V41RoutedDownPanelRowDeferred(panel compute.Tensor, row int) (compute.Tensor, compute.V41DeferredStatus, error) {
	b.panelRows++
	return b.v41UnionGroupWitness.V41RoutedDownPanelRowDeferred(panel, row)
}

// The cold-cohort admission requires the synchronous BF16 publication interface before it
// consults the union capability, so the witness exposes it (rounding inputs as the device would).
func (b *v41PrefillUnionDeclineWitness) SupportsV41BF16Publish(n int) bool { return n > 0 }

func (b *v41PrefillUnionDeclineWitness) V41BF16Publish(input compute.Tensor, site uint32) (compute.Tensor, error) {
	values := append([]float32(nil), b.Backend.Read(input)...)
	for i, v := range values {
		values[i] = v41RoundBF16(v)
	}
	return b.Backend.Upload(compute.NewF32(compute.Default(), []int{len(values)}, values), compute.F32), nil
}

// The pinned slate's Q2_K gate/up take the historical Q2_K token tile and its Q3_K down takes
// the Q3_K down tile; both need the token-panel kernels. The CPU reference below computes each
// panel row by row, so the env-off and fallback routes reach the same tile and panel consumers.
func (b *v41PrefillUnionDeclineWitness) SupportsV41Q2KTokenPanel(w compute.Tensor, rows int) bool {
	return w.Dtype == compute.Q2_K && (rows == 2 || rows == 4 || rows == 8)
}

func (b *v41PrefillUnionDeclineWitness) V41Q2KTokenPanel(w, x compute.Tensor, rows int) (compute.Tensor, error) {
	return v41DeclineTokenPanel(b.Backend, w, x, rows), nil
}

func (b *v41PrefillUnionDeclineWitness) SupportsV41Q3KTokenPanel(w compute.Tensor, rows int) bool {
	return w.Dtype == compute.Q3_K && (rows == 2 || rows == 4 || rows == 8)
}

func (b *v41PrefillUnionDeclineWitness) V41Q3KTokenPanel(w, x compute.Tensor, rows int) (compute.Tensor, error) {
	return v41DeclineTokenPanel(b.Backend, w, x, rows), nil
}

// v41DeclineTokenPanel is the CPU token-panel contract: row r of the [rows,in] input times w.
func v41DeclineTokenPanel(be compute.Backend, w, x compute.Tensor, rows int) compute.Tensor {
	in, out := w.Shape[1], w.Shape[0]
	values := be.Read(x)
	panel := make([]float32, rows*out)
	for row := 0; row < rows; row++ {
		xr := be.Upload(compute.NewF32(compute.Default(), []int{in}, values[row*in:(row+1)*in]), compute.F32)
		y := be.MatMul(w, xr)
		copy(panel[row*out:(row+1)*out], be.Read(y))
		be.Free(y)
		be.Free(xr)
	}
	return be.Upload(compute.NewF32(compute.Default(), []int{rows * out}, panel), compute.F32)
}

func (b *v41PrefillUnionDeclineWitness) V41RoutedSwiGLUPanelChunkDeferred(gate, up compute.Tensor, first int, limit float32, weights []float32) (compute.Tensor, compute.V41DeferredStatus, error) {
	b.swigluChunk++
	return b.v41UnionGroupWitness.V41RoutedSwiGLUPanelChunkDeferred(gate, up, first, limit, weights)
}

// v41UnionDeclineTotal sums every union decline reason recorded between two snapshots.
func v41UnionDeclineTotal(before, after map[string]int64) int64 {
	var total int64
	for key := range after {
		if len(key) > len("union_decline_") && key[:len("union_decline_")] == "union_decline_" {
			total += after[key] - before[key]
		}
	}
	return total
}

// Env on with the union arm declining must take the historical prefill route: bit-identical to
// the env-off cold prefill caller, the same panel consumers engaged, no union projection run,
// and at least one union decline recorded (proving the union arm was attempted, not skipped).
// The baseline and the candidate both drive the production cold-prefill caller
// (v41ContractRoutedGrouped), which supplies the same handoffs the env-off route receives.
// fak-test:runtime fast est=2s lane=default
func TestV41PrefillUnionDeclineFallsBackToHistoricalRoute(t *testing.T) {
	const tokens = 32
	m := v41PinnedSlateFixture(t, false)
	inputs, picks := v41PrefillUnionInputs(m.Cfg.HiddenSize, tokens), v41PrefillUnionPicks(tokens)

	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "")
	offBackend := &v41PrefillUnionDeclineWitness{v41UnionGroupWitness: newV41UnionGroupWitness(false)}
	before := v41GroupedPathSnapshot()
	want := v41PrefillUnionContract(t, m, offBackend, inputs, picks)
	after := v41GroupedPathSnapshot()
	if d := v41GroupedPathDelta(before, after, "union_projections"); d != 0 {
		t.Fatalf("union_projections delta=%d with env off, want 0", d)
	}
	if d := v41UnionDeclineTotal(before, after); d != 0 {
		t.Fatalf("union declines=%d with env off, want 0 (union arm must not be attempted)", d)
	}

	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "on")
	onBackend := &v41PrefillUnionDeclineWitness{v41UnionGroupWitness: newV41UnionGroupWitness(false)}
	before = v41GroupedPathSnapshot()
	got := v41PrefillUnionContract(t, m, onBackend, inputs, picks)
	after = v41GroupedPathSnapshot()
	if d := v41GroupedPathDelta(before, after, "union_projections"); d != 0 {
		t.Fatalf("union_projections delta=%d with declining union arm, want 0", d)
	}
	if n := onBackend.totalProjects(); n != 0 {
		t.Fatalf("union group projections=%d with declining union arm, want 0", n)
	}
	if d := v41UnionDeclineTotal(before, after); d <= 0 {
		t.Fatalf("union declines=%d with env on and a declining union arm, want > 0", d)
	}
	t.Logf("panel consumers: off down_rows=%d swiglu_chunks=%d batched=%v; on down_rows=%d swiglu_chunks=%d batched=%v",
		offBackend.panelRows, offBackend.swigluChunk, offBackend.batched, onBackend.panelRows, onBackend.swigluChunk, onBackend.batched)
	if offBackend.panelRows == 0 && offBackend.swigluChunk == 0 {
		t.Fatalf("env-off historical route engaged no panel consumer")
	}
	if onBackend.panelRows != offBackend.panelRows || onBackend.swigluChunk != offBackend.swigluChunk {
		t.Fatalf("panel consumers differ: on (down rows=%d swiglu chunks=%d) vs off (down rows=%d swiglu chunks=%d)",
			onBackend.panelRows, onBackend.swigluChunk, offBackend.panelRows, offBackend.swigluChunk)
	}
	if len(got) != len(want) {
		t.Fatalf("returned %d rows, want %d", len(got), len(want))
	}
	for r := range got {
		if !v41SameBits(got[r], want[r]) {
			t.Fatalf("row %d differs bitwise from the env-off historical prefill route", r)
		}
	}
}
