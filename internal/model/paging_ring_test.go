package model

import (
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func ringResident(t *testing.T, be compute.Backend, out, in int, w []float32, xt compute.Tensor) []float32 {
	t.Helper()
	wRes := be.Upload(compute.NewF32(be, []int{out, in}, w), compute.F32)
	return be.Read(be.MatMul(wRes, xt))
}

func ringEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestPagedRingMatMulBitEqualResident(t *testing.T) {
	be := compute.Default()
	const out, in = 8, 16
	rng := rand.New(rand.NewSource(21))
	xt := be.Upload(compute.NewF32(be, []int{in}, pagingRandVec(rng, in)), compute.F32)

	names := []string{"experts.0", "experts.1", "experts.2"}
	weights := map[string][]float32{}
	refs := map[string][]float32{}
	for _, n := range names {
		w := pagingRandVec(rng, out*in)
		weights[n] = w
		refs[n] = ringResident(t, be, out, in, w, xt)
	}

	r := newPagedRing(be, 3*100) // fits all three
	for _, n := range names {
		got := r.matMul(n, []int{out, in}, weights[n], xt, 100, false)
		if !ringEqual(got, refs[n]) {
			t.Fatalf("%s: ring GEMM not bit-equal to resident on miss", n)
		}
	}
	if r.pageIn != 3 || r.hit != 0 || r.evict != 0 {
		t.Fatalf("after 3 distinct misses: pageIn=%d hit=%d evict=%d, want 3/0/0", r.pageIn, r.hit, r.evict)
	}
	if r.residentCount() != 3 {
		t.Fatalf("residentCount=%d, want 3 (all fit the budget)", r.residentCount())
	}
	got := r.matMul("experts.0", []int{out, in}, weights["experts.0"], xt, 100, false)
	if !ringEqual(got, refs["experts.0"]) {
		t.Fatalf("experts.0: ring GEMM not bit-equal to resident on HIT")
	}
	if r.pageIn != 3 || r.hit != 1 {
		t.Fatalf("after a hit: pageIn=%d hit=%d, want 3/1", r.pageIn, r.hit)
	}
}

func TestPagedRingEvictsColdestUnderBudget(t *testing.T) {
	be := compute.Default()
	const out, in = 4, 8
	rng := rand.New(rand.NewSource(22))
	xt := be.Upload(compute.NewF32(be, []int{in}, pagingRandVec(rng, in)), compute.F32)
	w1 := pagingRandVec(rng, out*in)
	w2 := pagingRandVec(rng, out*in)
	ref1 := ringResident(t, be, out, in, w1, xt)
	ref2 := ringResident(t, be, out, in, w2, xt)

	r := newPagedRing(be, 100) // fits exactly one weight of 100 bytes

	assertBudget := func() {
		if r.used() > r.budget() {
			t.Fatalf("used()=%d exceeds budget()=%d — the ring bound was violated", r.used(), r.budget())
		}
		if r.residentCount() > 1 {
			t.Fatalf("residentCount()=%d with a one-weight budget", r.residentCount())
		}
	}

	if got := r.matMul("w1", []int{out, in}, w1, xt, 100, false); !ringEqual(got, ref1) {
		t.Fatal("w1 miss not bit-equal to resident")
	}
	assertBudget()
	if !r.isResident("w1") || r.isResident("w2") {
		t.Fatal("after w1: expected only w1 resident")
	}
	if got := r.matMul("w2", []int{out, in}, w2, xt, 100, false); !ringEqual(got, ref2) {
		t.Fatal("w2 miss not bit-equal to resident")
	}
	assertBudget()
	if r.isResident("w1") || !r.isResident("w2") {
		t.Fatal("after w2: expected w1 evicted, w2 resident")
	}
	if r.pageIn != 2 || r.evict != 1 {
		t.Fatalf("after w1,w2: pageIn=%d evict=%d, want 2/1", r.pageIn, r.evict)
	}
	if got := r.matMul("w1", []int{out, in}, w1, xt, 100, false); !ringEqual(got, ref1) {
		t.Fatal("w1 re-page-in not bit-equal to resident")
	}
	assertBudget()
	if r.pageIn != 3 || r.evict != 2 || r.hit != 0 {
		t.Fatalf("after re-accessing w1: pageIn=%d evict=%d hit=%d, want 3/2/0", r.pageIn, r.evict, r.hit)
	}
}

func TestPagedRingPinnedNeverEvicted(t *testing.T) {
	be := compute.Default()
	const out, in = 4, 8
	rng := rand.New(rand.NewSource(23))
	xt := be.Upload(compute.NewF32(be, []int{in}, pagingRandVec(rng, in)), compute.F32)
	w1 := pagingRandVec(rng, out*in)
	w2 := pagingRandVec(rng, out*in)
	ref1 := ringResident(t, be, out, in, w1, xt)

	r := newPagedRing(be, 100) // one-weight budget
	if got := r.matMul("pinned", []int{out, in}, w1, xt, 100, true); !ringEqual(got, ref1) {
		t.Fatal("pinned weight miss not bit-equal to resident")
	}
	if got := r.matMul("w2", []int{out, in}, w2, xt, 100, false); got != nil {
		t.Fatalf("over-pinned-budget matMul returned %d floats, want nil (caller fallback)", len(got))
	}
	if !r.isResident("pinned") || r.isResident("w2") {
		t.Fatal("pinned weight must survive; w2 must not be admitted")
	}
	if r.pageIn != 1 || r.evict != 0 {
		t.Fatalf("pageIn=%d evict=%d, want 1/0 (pinned held, w2 refused)", r.pageIn, r.evict)
	}
}

func TestPagedRingWeightTooLargeReturnsNil(t *testing.T) {
	be := compute.Default()
	const out, in = 4, 8
	rng := rand.New(rand.NewSource(24))
	xt := be.Upload(compute.NewF32(be, []int{in}, pagingRandVec(rng, in)), compute.F32)
	w := pagingRandVec(rng, out*in)

	r := newPagedRing(be, 50) // budget 50 < the weight's declared 100 bytes
	if got := r.matMul("huge", []int{out, in}, w, xt, 100, false); got != nil {
		t.Fatalf("too-large matMul returned %d floats, want nil", len(got))
	}
	if r.pageIn != 0 || r.residentCount() != 0 {
		t.Fatalf("pageIn=%d residentCount=%d, want 0/0 (nothing admitted)", r.pageIn, r.residentCount())
	}
}

func TestPagedRingMatMulQ8BitEqualResident(t *testing.T) {
	be := compute.Default()
	const out, in = 8, 64 // in must be a multiple of qBlk (32)
	rng := rand.New(rand.NewSource(21))
	xt := be.Upload(compute.NewF32(be, []int{in}, pagingRandVec(rng, in)), compute.F32)

	names := []string{"experts.0", "experts.1", "experts.2"}
	qts := map[string]*q8Tensor{}
	refs := map[string][]float32{}
	for _, n := range names {
		qt := quantizeQ8(pagingRandVec(rng, out*in), out, in)
		qts[n] = qt
		wRes := be.Upload(compute.NewQ8(be, []int{out, in}, qt.q, qt.d, qBlk), compute.Q8_0)
		refs[n] = be.Read(be.MatMul(wRes, xt))
	}

	var total int64
	for _, n := range names {
		total += q8ResidentBytes(qts[n])
	}
	r := newPagedRing(be, total) // fits all three Q8 weights

	for _, n := range names { // three distinct misses
		if got := r.matMulQ8(n, qts[n], xt, q8ResidentBytes(qts[n]), false); !ringEqual(got, refs[n]) {
			t.Fatalf("%s: Q8 ring GEMM not bit-equal to resident on miss", n)
		}
	}
	if r.pageIn != 3 || r.hit != 0 || r.evict != 0 {
		t.Fatalf("after 3 distinct Q8 misses: pageIn=%d hit=%d evict=%d, want 3/0/0", r.pageIn, r.hit, r.evict)
	}
	if got := r.matMulQ8("experts.0", qts["experts.0"], xt, q8ResidentBytes(qts["experts.0"]), false); !ringEqual(got, refs["experts.0"]) {
		t.Fatal("experts.0: Q8 ring GEMM not bit-equal to resident on HIT")
	}
	if r.pageIn != 3 || r.hit != 1 {
		t.Fatalf("after a Q8 hit: pageIn=%d hit=%d, want 3/1", r.pageIn, r.hit)
	}
	if r.used() > r.budget() {
		t.Fatalf("used()=%d exceeds budget()=%d — the ring bound was violated", r.used(), r.budget())
	}
}

func TestPagedRingQ8EvictsAndRepages(t *testing.T) {
	be := compute.Default()
	const out, in = 8, 64
	rng := rand.New(rand.NewSource(7))
	xt := be.Upload(compute.NewF32(be, []int{in}, pagingRandVec(rng, in)), compute.F32)

	names := []string{"experts.0", "experts.1", "experts.2"}
	qts := map[string]*q8Tensor{}
	refs := map[string][]float32{}
	for _, n := range names {
		qt := quantizeQ8(pagingRandVec(rng, out*in), out, in)
		qts[n] = qt
		wRes := be.Upload(compute.NewQ8(be, []int{out, in}, qt.q, qt.d, qBlk), compute.Q8_0)
		refs[n] = be.Read(be.MatMul(wRes, xt))
	}

	r := newPagedRing(be, q8ResidentBytes(qts["experts.0"])+q8ResidentBytes(qts["experts.1"]))
	for _, n := range names {
		if got := r.matMulQ8(n, qts[n], xt, q8ResidentBytes(qts[n]), false); !ringEqual(got, refs[n]) {
			t.Fatalf("%s: Q8 miss not bit-equal to resident", n)
		}
	}
	if r.isResident("experts.0") {
		t.Fatal("experts.0 (LRU) should have been evicted to admit experts.2")
	}
	if r.evict != 1 || r.used() > r.budget() {
		t.Fatalf("3 Q8 admits into a 2-slot budget: evict=%d used=%d budget=%d, want evict 1 and used<=budget", r.evict, r.used(), r.budget())
	}
	if got := r.matMulQ8("experts.0", qts["experts.0"], xt, q8ResidentBytes(qts["experts.0"]), false); !ringEqual(got, refs["experts.0"]) {
		t.Fatal("experts.0 Q8 re-page-in not bit-equal to resident")
	}
	if r.used() > r.budget() {
		t.Fatalf("used()=%d exceeds budget()=%d after repage", r.used(), r.budget())
	}
}

func TestPagedRingMatMulQ4KBitEqualResident(t *testing.T) {
	be := compute.Default()
	const out, in = 8, 256 // in must be a multiple of qkK (the Q4_K super-block K)
	rng := rand.New(rand.NewSource(31))
	xt := be.Upload(compute.NewF32(be, []int{in}, pagingRandVec(rng, in)), compute.F32)

	nblk := in / qkK
	raw := make([]byte, out*nblk*q4kBlockBytes)
	blk := make([]byte, q4kBlockBytes)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			randQ4KBlock(rng, blk)
			copy(raw[(o*nblk+b)*q4kBlockBytes:], blk)
		}
	}
	qt := quantizeQ4KFromRaw(raw, out, in)
	wBytes := int64(len(qt.raw))

	wRes := be.Upload(compute.NewQ4K(be, []int{out, in}, qt.raw), compute.Q4_K)
	ref := be.Read(be.MatMul(wRes, xt))

	r := newPagedRing(be, wBytes) // fits exactly the one Q4_K weight
	if got := r.matMulQ4K("experts.0", qt, xt, wBytes, false); !ringEqual(got, ref) {
		t.Fatal("Q4_K ring GEMM not bit-equal to resident on miss")
	}
	if got := r.matMulQ4K("experts.0", qt, xt, wBytes, false); !ringEqual(got, ref) {
		t.Fatal("Q4_K ring GEMM not bit-equal to resident on hit")
	}
	if r.pageIn != 1 || r.hit != 1 || r.used() > r.budget() {
		t.Fatalf("Q4_K: pageIn=%d hit=%d used=%d budget=%d, want 1/1 and used<=budget", r.pageIn, r.hit, r.used(), r.budget())
	}
}
