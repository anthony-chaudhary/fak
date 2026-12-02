package model

import (
	"bytes"
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

func v41HybridSpec(be compute.Backend, name string, out, in int, w []float32) v41PinSpec {
	return v41PinSpec{
		Name:  name,
		Bytes: 100,
		DType: compute.F32,
		Make: func() compute.Tensor {
			return be.Upload(compute.NewF32(be, []int{out, in}, w), compute.F32)
		},
	}
}

// TestV41DevicePinNeverEvicted: a pinned expert survives demand churn that evicts every
// unpinned resident, so the static device set is exempt from the ring's LRU.
func TestV41DevicePinNeverEvicted(t *testing.T) {
	be := compute.Default()
	const out, in = 4, 8
	rng := rand.New(rand.NewSource(41))
	xt := be.Upload(compute.NewF32(be, []int{in}, pagingRandVec(rng, in)), compute.F32)
	pinW := pagingRandVec(rng, out*in)
	r := newPagedRing(be, 200) // room for two 100-byte weights

	var log bytes.Buffer
	res, err := V41PinDeviceSet(r, []v41PinSpec{v41HybridSpec(be, "pin0", out, in, pinW)}, 200, &log)
	if err != nil {
		t.Fatalf("pin: %v", err)
	}
	if res.Pinned != 1 || res.Bytes != 100 {
		t.Fatalf("pin result = %+v, want 1 tensor / 100 bytes", res)
	}
	if !r.isResident("pin0") {
		t.Fatal("pinned tensor not resident after pin pass")
	}
	for i := 0; i < 8; i++ {
		name := "demand" + string(rune('a'+i))
		w := pagingRandVec(rng, out*in)
		r.matMul(name, []int{out, in}, w, xt, 100, false)
	}
	if !r.isResident("pin0") {
		t.Fatal("pinned tensor evicted by demand churn")
	}
	if r.evict == 0 {
		t.Fatal("churn produced no evictions; test does not exercise the ring")
	}
	if !bytes.Contains(log.Bytes(), []byte("v41 device pin: tensors=1 bytes=100")) {
		t.Fatalf("pin log missing bytes line: %q", log.String())
	}
}

// TestV41DevicePinFailsClosedOverBudget: summed bytes above the declared budget refuse the
// whole pass before any upload.
func TestV41DevicePinFailsClosedOverBudget(t *testing.T) {
	be := compute.Default()
	const out, in = 4, 8
	rng := rand.New(rand.NewSource(42))
	w := pagingRandVec(rng, out*in)
	r := newPagedRing(be, 1000)
	specs := []v41PinSpec{v41HybridSpec(be, "a", out, in, w), v41HybridSpec(be, "b", out, in, w)}
	_, err := V41PinDeviceSet(r, specs, 150, nil)
	if !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("want ErrV41HybridRouting over budget, got %v", err)
	}
	if r.residentCount() != 0 || r.pageIn != 0 {
		t.Fatalf("over-budget pin uploaded: resident=%d pageIn=%d", r.residentCount(), r.pageIn)
	}
	if _, err := V41PinDeviceSet(r, specs, 0, nil); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("want refusal with no declared budget, got %v", err)
	}
}

// TestV41DevicePinRefusedStageAborts: when the ring cannot admit a second pinned tensor the
// pass aborts with an error rather than leaving a silent partial pin set.
func TestV41DevicePinRefusedStageAborts(t *testing.T) {
	be := compute.Default()
	const out, in = 4, 8
	rng := rand.New(rand.NewSource(43))
	w := pagingRandVec(rng, out*in)
	r := newPagedRing(be, 100) // only one 100-byte weight fits
	specs := []v41PinSpec{v41HybridSpec(be, "a", out, in, w), v41HybridSpec(be, "b", out, in, w)}
	res, err := V41PinDeviceSet(r, specs, 1000, nil)
	if !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("want refusal when second pin cannot be admitted, got %v", err)
	}
	if res.Pinned != 0 || res.Bytes != 0 {
		t.Fatalf("refused pass reports pinned=%d bytes=%d, want an empty placement", res.Pinned, res.Bytes)
	}
	if r.residentCount() != 0 || r.used() != 0 {
		t.Fatalf("refused pass left resident=%d used=%d, want rollback to zero", r.residentCount(), r.used())
	}
}

func TestV41HybridRouteFor(t *testing.T) {
	plan := V41StaticPlacementOutcome{DeviceLayers: []int{0, 1, 2}}
	cases := []struct {
		name       string
		layer      int
		static, q8 bool
		want       v41HybridRoute
	}{
		{"static off keeps host route", 5, false, true, v41RouteHostExisting},
		{"device layer existing route", 1, true, false, v41RouteDeviceExisting},
		{"device layer q8 route", 2, true, true, v41RouteDeviceQ8},
		{"host layer q8 route", 7, true, false, v41RouteHostQ8},
		{"host layer q8 route with contract", 7, true, true, v41RouteHostQ8},
	}
	for _, c := range cases {
		if got := v41HybridRouteFor(plan, c.layer, c.static, c.q8); got != c.want {
			t.Errorf("%s: route=%d want %d", c.name, got, c.want)
		}
	}
}

// v41RefQ8Expert is a reference host expert: int8 weights, one 0.5 scale per block, and an
// output that is the exact integer block sum scaled into f32 in block order.
type v41RefQ8Expert struct {
	dim int
	w   [][]int8 // [dim][width]
}

func (e v41RefQ8Expert) ExpertForwardQ8(layer, expert int, x v41Q8Row) ([]float32, error) {
	y := make([]float32, e.dim)
	width := len(x.Quants)
	for i := 0; i < e.dim; i++ {
		var acc float32
		for b := 0; b*v41Q8BlockSize < width; b++ {
			var isum int32
			for j := b * v41Q8BlockSize; j < (b+1)*v41Q8BlockSize; j++ {
				isum += int32(x.Quants[j]) * int32(e.w[i][j])
			}
			acc = acc + float32(x.Scales[b]*float32(0.5)*float32(isum))
		}
		y[i] = acc
	}
	return y, nil
}

// TestV41HybridHostLayerMatchesReference: the hybrid host sum equals a direct computation of
// the same q8 contract, bit for bit, in pick order.
func TestV41HybridHostLayerMatchesReference(t *testing.T) {
	const dim = 512
	rng := rand.New(rand.NewSource(44))
	kern := v41RefQ8Expert{dim: dim, w: make([][]int8, dim)}
	for i := range kern.w {
		kern.w[i] = make([]int8, dim)
		for j := range kern.w[i] {
			kern.w[i][j] = int8(rng.Intn(255) - 127)
		}
	}
	hidden := pagingRandVec(rng, dim)
	picks := []v41HybridPick{{Expert: 3, Weight: 0.25}, {Expert: 9, Weight: 0.5}, {Expert: 40, Weight: 0.125}}

	got, err := V41HybridHostLayerRouted(kern, 6, picks, hidden, dim)
	if err != nil {
		t.Fatalf("hybrid host layer: %v", err)
	}

	xq, err := v41QuantizeRowQ8(hidden)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float32, dim)
	for _, p := range picks {
		y, _ := kern.ExpertForwardQ8(6, p.Expert, xq)
		for i := range want {
			want[i] = want[i] + float32(p.Weight*y[i])
		}
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("out[%d]=%v want %v (bitwise)", i, got[i], want[i])
		}
	}
}

func TestV41QuantizeRowQ8Contract(t *testing.T) {
	zero := make([]float32, v41Q8BlockSize)
	row, err := v41QuantizeRowQ8(zero)
	if err != nil || row.Scales[0] != 0 || row.Quants[0] != 0 {
		t.Fatalf("zero block: err=%v scale=%v q=%d", err, row.Scales[0], row.Quants[0])
	}
	x := make([]float32, v41Q8BlockSize)
	x[0] = 127 // first max |x|: scale = -127/127 = -1, D = -1
	x[1] = -127
	x[2] = 1.5 // -1.5 rounds to even -2
	x[3] = 2.5 // -2.5 rounds to even -2
	row, err = v41QuantizeRowQ8(x)
	if err != nil {
		t.Fatal(err)
	}
	if row.Scales[0] != -1 || row.Quants[0] != -127 || row.Quants[1] != 127 || row.Quants[2] != -2 || row.Quants[3] != -2 {
		t.Fatalf("scale=%v quants = %v %v %v %v", row.Scales[0], row.Quants[0], row.Quants[1], row.Quants[2], row.Quants[3])
	}
	if _, err := v41QuantizeRowQ8(make([]float32, 100)); err == nil {
		t.Fatal("non-multiple width accepted")
	}
}

// TestV41QuantizeRowQ8MatchesHostiq pins the hybrid input quantizer to hostiq.QuantizeQ8K bit
// for bit (scales and quants), so the CPU hybrid path and the hostiq/CUDA contract cannot drift.
func TestV41QuantizeRowQ8MatchesHostiq(t *testing.T) {
	rng := rand.New(rand.NewSource(0x9a11))
	for trial := 0; trial < 64; trial++ {
		nb := 1 + trial%3
		x := pagingRandVec(rng, nb*v41Q8BlockSize)
		if trial%4 == 0 {
			// Exact ties and a negative first maximum exercise RoundToEven and the sign rule.
			for i := range x {
				x[i] = float32(rng.Intn(65)-32) / 2
			}
			x[0] = -64
		}
		row, err := v41QuantizeRowQ8(x)
		if err != nil {
			t.Fatal(err)
		}
		ref := make([]hostiq.Q8KBlock, nb)
		if err := hostiq.QuantizeQ8K(ref, x); err != nil {
			t.Fatal(err)
		}
		for b := range ref {
			if math.Float32bits(row.Scales[b]) != math.Float32bits(ref[b].D) {
				t.Fatalf("trial %d block %d: scale %v want %v", trial, b, row.Scales[b], ref[b].D)
			}
			for j := 0; j < v41Q8BlockSize; j++ {
				if row.Quants[b*v41Q8BlockSize+j] != ref[b].Qs[j] {
					t.Fatalf("trial %d block %d quant %d: %d want %d", trial, b, j, row.Quants[b*v41Q8BlockSize+j], ref[b].Qs[j])
				}
			}
		}
	}
}
