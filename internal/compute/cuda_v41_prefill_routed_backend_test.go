//go:build cuda && cgo

package compute

// cuda_v41_prefill_routed_backend_test.go -- plumbing witness for the CUDA V41PrefillRoutedBackend adapter
// (cuda_v41_prefill_routed_backend.go). Fixture: a tiny H=I=256 layer over E experts with deterministic
// picks. The witness checks, on a device:
//   - qualification follows the FAK_V41_PREFILL_EXPERT_PANEL=1 opt-in only;
//   - the per-expert arm and the grouped arm (U >= v41PrefillGroupedMinExperts) agree to a scale-normalized
//     tolerance, since the grouped scatter sums with atomicAdd and is not bit-identical;
//   - a repeat of the per-expert arm is bit-identical (deterministic ordering within the arm);
//   - Release is idempotent and a foreign handle is refused.
// It does not compare against a host reference of the expert math; that is the job of the kernel witness.
// Run: go test -tags cuda -run V41PrefillRoutedBackend -count=1 ./internal/compute/

import (
	"math"
	"testing"
)

const (
	v41RoutedTestH     = 256
	v41RoutedTestI     = 256
	v41RoutedTestE     = 64
	v41RoutedTestT     = 32
	v41RoutedTestTopK  = 4
	v41RoutedTestLimit = float32(10)
	v41RoutedTestSeed  = uint64(0x5a00)
)

// v41RoutedTestGroups builds a deterministic layer: token t picks experts (5t + 16s) mod E for s in topK.
// The picks are distinct per token and cover enough experts to take the grouped arm.
func v41RoutedTestGroups(t *testing.T) V41RoutedGroups {
	t.Helper()
	perToken := make([][]V41RoutedPick, v41RoutedTestT)
	for tok := range perToken {
		for s := 0; s < v41RoutedTestTopK; s++ {
			perToken[tok] = append(perToken[tok], V41RoutedPick{
				Expert: (5*tok + 16*s) % v41RoutedTestE,
				Weight: 0.25,
			})
		}
	}
	g, err := V41BuildRoutedGroupsBounded(perToken, v41RoutedTestT, v41RoutedTestE)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// v41RoutedTestBlob packs gate|up|down raw IQ bytes of every used expert in groups.Experts order.
func v41RoutedTestBlob(t *testing.T, dt Dtype, groups V41RoutedGroups) []byte {
	t.Helper()
	rawGU, err := cudaV41PrefillRawBytes(dt, v41RoutedTestI, v41RoutedTestH)
	if err != nil {
		t.Fatal(err)
	}
	rawD, err := cudaV41PrefillRawBytes(dt, v41RoutedTestH, v41RoutedTestI)
	if err != nil {
		t.Fatal(err)
	}
	blob := make([]byte, 0, len(groups.Experts)*(2*rawGU+rawD))
	for _, e := range groups.Experts {
		seed := v41RoutedTestSeed + uint64(e)*0x10
		blob = append(blob, iqGEMVTestRawFor(dt, v41RoutedTestI, v41RoutedTestH, seed)...)
		blob = append(blob, iqGEMVTestRawFor(dt, v41RoutedTestI, v41RoutedTestH, seed+1)...)
		blob = append(blob, iqGEMVTestRawFor(dt, v41RoutedTestH, v41RoutedTestI, seed+2)...)
	}
	return blob
}

// v41RoutedTestInput is the window's hidden rows, [T*H] row-major.
func v41RoutedTestInput() []float32 {
	x := make([]float32, 0, v41RoutedTestT*v41RoutedTestH)
	for tok := 0; tok < v41RoutedTestT; tok++ {
		x = append(x, iqGEMVTestX(v41RoutedTestH, tok)...)
	}
	return x
}

// v41RoutedTestRun stages blob, runs one window and releases the ticket, returning the output.
func v41RoutedTestRun(t *testing.T, be *cudaBackend, dt Dtype, blob []byte, groups V41RoutedGroups) []float32 {
	t.Helper()
	h, err := be.V41PrefillRoutedStage(blob)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	y, err := be.V41PrefillRoutedRun(h, dt, v41RoutedTestH, v41RoutedTestI, v41RoutedTestT, v41RoutedTestE, v41RoutedTestInput(), groups, v41RoutedTestLimit)
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	if err := be.V41PrefillRoutedRelease(h); err != nil {
		t.Fatalf("release: %v", err)
	}
	return y
}

func TestV41PrefillRoutedBackendCUDA(t *testing.T) {
	be, ok := Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered (no device)")
	}
	cb, ok := be.(*cudaBackend)
	if !ok {
		t.Fatal("cuda backend is not *cudaBackend")
	}
	var _ V41PrefillRoutedBackend = cb

	t.Run("qualification_is_opt_in", func(t *testing.T) {
		t.Setenv(v41PrefillRoutedQualifyEnv, "")
		if cb.V41PrefillRoutedQualified() {
			t.Fatal("qualified without FAK_V41_PREFILL_EXPERT_PANEL=1")
		}
		t.Setenv(v41PrefillRoutedQualifyEnv, "1")
		if !cb.V41PrefillRoutedQualified() {
			t.Fatal("not qualified under FAK_V41_PREFILL_EXPERT_PANEL=1")
		}
	})

	groups := v41RoutedTestGroups(t)
	if len(groups.Experts) < v41PrefillGroupedMinExperts {
		t.Fatalf("fixture uses %d experts, need >= %d for the grouped arm", len(groups.Experts), v41PrefillGroupedMinExperts)
	}
	dt := IQ2_XXS
	blob := v41RoutedTestBlob(t, dt, groups)
	slab := v41RoutedTestI * v41RoutedTestH * 2

	t.Run("per_expert_is_deterministic", func(t *testing.T) {
		if err := cb.V41PrefillRoutedPrepare(v41RoutedTestT, v41RoutedTestE, v41RoutedTestH, v41RoutedTestI, len(blob), 0); err != nil {
			t.Fatalf("prepare: %v", err)
		}
		a := v41RoutedTestRun(t, cb, dt, blob, groups)
		b := v41RoutedTestRun(t, cb, dt, blob, groups)
		if len(a) != v41RoutedTestT*v41RoutedTestH {
			t.Fatalf("output len %d, want %d", len(a), v41RoutedTestT*v41RoutedTestH)
		}
		var maxAbs float64
		for i := range a {
			if math.IsNaN(float64(a[i])) || math.IsInf(float64(a[i]), 0) {
				t.Fatalf("non-finite output at %d", i)
			}
			if a[i] != b[i] {
				t.Fatalf("per-expert arm not deterministic at %d: %v vs %v", i, a[i], b[i])
			}
			maxAbs = math.Max(maxAbs, math.Abs(float64(a[i])))
		}
		if maxAbs == 0 {
			t.Fatal("per-expert output is all zero")
		}
	})

	t.Run("grouped_matches_per_expert", func(t *testing.T) {
		if err := cb.V41PrefillRoutedPrepare(v41RoutedTestT, v41RoutedTestE, v41RoutedTestH, v41RoutedTestI, len(blob), slab); err != nil {
			t.Fatalf("prepare grouped: %v", err)
		}
		grouped := v41RoutedTestRun(t, cb, dt, blob, groups)
		if err := cb.V41PrefillRoutedPrepare(v41RoutedTestT, v41RoutedTestE, v41RoutedTestH, v41RoutedTestI, len(blob), 0); err != nil {
			t.Fatalf("prepare per-expert: %v", err)
		}
		perExpert := v41RoutedTestRun(t, cb, dt, blob, groups)
		var maxDiff, maxAbs float64
		for i := range perExpert {
			maxDiff = math.Max(maxDiff, math.Abs(float64(grouped[i]-perExpert[i])))
			maxAbs = math.Max(maxAbs, math.Abs(float64(perExpert[i])))
		}
		if maxAbs == 0 {
			t.Fatal("per-expert reference is all zero")
		}
		if scaled := maxDiff / maxAbs; scaled > 1e-3 {
			t.Fatalf("grouped vs per-expert scale-normalized diff %.3e > 1e-3", scaled)
		}
	})

	t.Run("release_and_foreign_handles", func(t *testing.T) {
		if err := cb.V41PrefillRoutedRelease(nil); err != nil {
			t.Fatalf("nil release: %v", err)
		}
		if err := cb.V41PrefillRoutedRelease("not a ticket"); err == nil {
			t.Fatal("foreign handle release accepted")
		}
		// The device releases a slot only once a consumer has waited on it (the slot is IN_USE), so the
		// ticket is consumed by one window before it is released.
		if err := cb.V41PrefillRoutedPrepare(v41RoutedTestT, v41RoutedTestE, v41RoutedTestH, v41RoutedTestI, len(blob), 0); err != nil {
			t.Fatalf("prepare: %v", err)
		}
		h, err := cb.V41PrefillRoutedStage(blob)
		if err != nil {
			t.Fatalf("stage: %v", err)
		}
		if _, err := cb.V41PrefillRoutedRun(h, dt, v41RoutedTestH, v41RoutedTestI, v41RoutedTestT, v41RoutedTestE, v41RoutedTestInput(), groups, v41RoutedTestLimit); err != nil {
			t.Fatalf("run: %v", err)
		}
		if err := cb.V41PrefillRoutedRelease(h); err != nil {
			t.Fatalf("release: %v", err)
		}
		if err := cb.V41PrefillRoutedRelease(h); err != nil {
			t.Fatalf("second release should be a no-op: %v", err)
		}
	})
}
