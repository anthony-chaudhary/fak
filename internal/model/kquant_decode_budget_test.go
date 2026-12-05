package model

import (
	"encoding/binary"
	"testing"
)

func restoreKQuantSDOT(t *testing.T) {
	t.Helper()
	prev := kQuantSDOTForce
	t.Cleanup(func() { kQuantSDOTForce = prev })
}

func q6kTestTensor(out, in int, seed uint64) *kQuantTensor {
	nblk := in / qkK
	bb := kindQ6K.blockBytes()
	raw := make([]byte, out*nblk*bb)
	lcgBytes(raw, seed)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			blk := raw[(o*nblk+b)*bb:]
			binary.LittleEndian.PutUint16(blk[bb-2:], f16One)
		}
	}
	return quantizeKQuantFromRaw(raw, out, in, kindQ6K)
}

func testActivation(in int) []float32 {
	x := make([]float32, in)
	for i := range x {
		x[i] = float32((i*7)%23) - 11
	}
	return x
}

func TestKQuantDecodeWorkersTakesTheWitnessedMixtureKnee(t *testing.T) {
	if got, want := KQuantDecodeWorkers(), Q4KDecodeWorkers(); got != want {
		t.Errorf("KQuantDecodeWorkers()=%d, want %d (=Q4KDecodeWorkers): the q4_k_m Q5_K/Q6_K "+
			"minority is streamed on the same decode step as the Q4_K majority, so it must take "+
			"the same witnessed knee — a second budget would re-open the uncapped regime for "+
			"part of every token", got, want)
	}
}

func TestKQuantDecodeBudgetDerivesFromHostShapeAndStaysOverrideable(t *testing.T) {
	shapes := []struct {
		workers    int
		goos       string
		goarch     string
		want       int
		wantCapped bool
	}{
		{12, "linux", "amd64", 12, false},   // small amd64 — untouched
		{63, "linux", "amd64", 63, false},   // just below the many-core threshold
		{256, "linux", "amd64", 64, true},   // the DA33 shape → the witnessed 64-worker knee
		{512, "linux", "amd64", 64, true},   // wider host, same ceiling
		{16, "darwin", "arm64", 6, true},    // a different topology picks a different regime
		{256, "linux", "arm64", 256, false}, // non-amd64 many-core is NOT assumed to share the knee
	}
	for _, s := range shapes {
		got, source := q4kDecodeWorkersFor(s.workers, defaultWorkerBudgetSource, s.goos, s.goarch)
		if got != s.want {
			t.Errorf("%s/%s workers=%d -> k-quant decode budget %d, want %d",
				s.goos, s.goarch, s.workers, got, s.want)
		}
		if capped := source != defaultWorkerBudgetSource; capped != s.wantCapped {
			t.Errorf("%s/%s workers=%d -> capped=%v (source=%q), want %v",
				s.goos, s.goarch, s.workers, capped, source, s.wantCapped)
		}
	}

	for _, source := range []string{"FAK_WORKERS=256", "FAK_BUDGET=1.0", "-budget=1.0"} {
		got, gotSource := q4kDecodeWorkersFor(256, source, "linux", "amd64")
		if got != 256 || gotSource != source {
			t.Errorf("source=%s -> k-quant decode budget %d (source=%q), want 256/%s",
				source, got, gotSource, source)
		}
	}
}

func TestKQuantMatRowsIntoWorkersIsBitIdenticalAcrossBudgets(t *testing.T) {
	restoreKQuantSDOT(t)
	const out, in = 137, 512 // odd row count, 2 super-blocks per row: exercises the split tail
	qt := q6kTestTensor(out, in, 0x0fedcba987654321)
	x := testActivation(in)

	for _, branch := range []struct {
		name string
		int8 bool
	}{{"int8", true}, {"f32", false}} {
		t.Run(branch.name, func(t *testing.T) {
			setKQuantSDOTForTest(branch.int8)

			ref := make([]float32, out)
			kQuantMatRowsIntoWorkers(qt, x, ref, 1) // serial reference

			for _, workers := range []int{2, 3, 8, 64, 256} {
				got := make([]float32, out)
				kQuantMatRowsIntoWorkers(qt, x, got, workers)
				for o := 0; o < out; o++ {
					if got[o] != ref[o] {
						t.Fatalf("workers=%d row %d: %v, want %v (serial): capping the decode "+
							"budget must not change the answer", workers, o, got[o], ref[o])
					}
				}
			}

			got := make([]float32, out)
			kQuantMatRowsInto(qt, x, got)
			for o := 0; o < out; o++ {
				if got[o] != ref[o] {
					t.Fatalf("kQuantMatRowsInto row %d: %v, want %v (serial)", o, got[o], ref[o])
				}
			}
		})
	}
}

func TestKQuantMatRowsIntoBatchStaysBitIdenticalToPerTokenDecode(t *testing.T) {
	restoreKQuantSDOT(t)
	setKQuantSDOTForTest(true) // force the int8 kind so the batch variant takes the fallback loop
	const out, in, P = 33, 256, 3
	qt := q6kTestTensor(out, in, 0x1234567890abcdef)

	X := make([]float32, P*in)
	for tok := 0; tok < P; tok++ {
		copy(X[tok*in:(tok+1)*in], testActivation(in))
		X[tok*in] += float32(tok) // make the token columns distinguishable
	}

	Y := make([]float32, P*out)
	kQuantMatRowsIntoBatch(qt, X, P, Y)

	for tok := 0; tok < P; tok++ {
		want := make([]float32, out)
		kQuantMatRowsIntoWorkers(qt, X[tok*in:(tok+1)*in], want, numWorkers)
		for o := 0; o < out; o++ {
			if Y[tok*out+o] != want[o] {
				t.Fatalf("token %d row %d: batch=%v, per-token=%v", tok, o, Y[tok*out+o], want[o])
			}
		}
	}
}
