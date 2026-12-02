package model

import (
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"os"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fakeFP4Backend is a test double for the DS4.1 FP4 dense surface. The embedded
// nil Backend makes any non-FP4 call panic, so a test fails loudly if the twin
// path reaches for the default dense kernels.
type fakeFP4Backend struct {
	compute.Backend
	native   bool
	uploads  int
	handles  []*fakeFP4Handle
	gemms    []int
	launches uint64
	gemmErr  error
}

type fakeFP4Handle struct{ freed bool }

func (h *fakeFP4Handle) Free() { h.freed = true }

func (f *fakeFP4Backend) V41FP4Available() bool { return f.native }

func (f *fakeFP4Backend) V41FP4UploadWeight(packed, scales []byte, tensorScale float32, n, k int) (compute.V41FP4Handle, error) {
	f.uploads++
	h := &fakeFP4Handle{}
	f.handles = append(f.handles, h)
	return h, nil
}

func (f *fakeFP4Backend) V41FP4GEMM(w compute.V41FP4Handle, x compute.Tensor, m int) (compute.Tensor, error) {
	f.gemms = append(f.gemms, m)
	if f.gemmErr != nil {
		return compute.Tensor{}, f.gemmErr
	}
	f.launches++
	return compute.Tensor{}, nil
}

func (f *fakeFP4Backend) V41FP4LaunchCount() (uint64, error) { return f.launches, nil }

// withEnvUnset clears key and restores its original state after the test.
func withEnvUnset(t *testing.T, key string) {
	t.Helper()
	prev, had := os.LookupEnv(key)
	if err := os.Unsetenv(key); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if had {
			_ = os.Setenv(key, prev)
		} else {
			_ = os.Unsetenv(key)
		}
	})
}

func v41FP4TestModel(t *testing.T, names ...string) *Model {
	t.Helper()
	m := &Model{Cfg: Config{NumLayers: 1}, q8w: map[string]*q8Tensor{}, kqw: map[string]*kQuantTensor{}}
	rng := rand.New(rand.NewSource(41))
	for _, name := range names {
		w := make([]float32, 32*64)
		for i := range w {
			w[i] = float32(rng.NormFloat64()) * 0.05
		}
		m.q8w[name] = quantizeQ8(w, 32, 64)
	}
	return m
}

func v41FP4RelRMS(got, ref []float32) float64 {
	var num, den float64
	for i := range ref {
		d := float64(got[i] - ref[i])
		num += d * d
		den += float64(ref[i]) * float64(ref[i])
	}
	if den == 0 {
		return 0
	}
	return math.Sqrt(num / den)
}

// v41FP4F16Bits encodes a positive normal float32 as IEEE half bits. Truncating the
// mantissa is fine for the synthetic scales used here.
func v41FP4F16Bits(v float32) uint16 {
	b := math.Float32bits(v)
	exp := int((b>>23)&0xff) - 127 + 15
	mant := uint16((b >> 13) & 0x3ff)
	return uint16(exp)<<10 | mant
}

// v41FP4SyntheticQ5K builds GGUF Q5_K super-blocks with realistic scale ranges and
// random 5-bit codes. Each 256-weight block is 176 bytes: d, dmin (f16), 12 scale
// bytes, 32 high-bit bytes, 128 low-nibble bytes.
func v41FP4SyntheticQ5K(rng *rand.Rand, out, in int) []byte {
	nblk := in / 256
	raw := make([]byte, out*nblk*176)
	for blk := 0; blk < out*nblk; blk++ {
		b := raw[blk*176 : (blk+1)*176]
		d := 0.005 + rng.Float32()*0.025
		dmin := 0.001 + rng.Float32()*0.009
		binary.LittleEndian.PutUint16(b[0:], v41FP4F16Bits(d))
		binary.LittleEndian.PutUint16(b[2:], v41FP4F16Bits(dmin))
		rng.Read(b[4:])
	}
	return raw
}

func TestV41FP4DenseRequant(t *testing.T) {
	rng := rand.New(rand.NewSource(7))

	// Q8_0: synthetic weights quantized to GGUF-style blocks, dequantized with the
	// model's Q8 helper, then requantized to NVFP4.
	const q8Out, q8In = 64, 512
	wq8 := make([]float32, q8Out*q8In)
	for i := range wq8 {
		wq8[i] = float32(rng.NormFloat64()) * 0.04
	}
	deq8 := dequantQ8Tensor(quantizeQ8(wq8, q8Out, q8In))
	p8, s8, ts8 := compute.QuantizeNVFP4Rows(deq8, q8Out, q8In)
	back8, err := compute.DequantizeNVFP4(p8, s8, ts8, q8Out, q8In)
	if err != nil {
		t.Fatal(err)
	}
	rel8 := v41FP4RelRMS(back8, deq8)
	t.Logf("class=Q8_0 shape=%dx%d relRMS=%.4f", q8Out, q8In, rel8)
	if rel8 >= 0.15 {
		t.Fatalf("Q8_0 requant relRMS %.4f >= 0.15", rel8)
	}

	// Q5_K: the real GGUF super-block decoder produces the source values.
	const q5Out, q5In = 64, 1024
	raw5 := v41FP4SyntheticQ5K(rng, q5Out, q5In)
	deq5, err := compute.V41FP4DequantQ5K(raw5, q5Out, q5In)
	if err != nil {
		t.Fatal(err)
	}
	p5, s5, ts5 := compute.QuantizeNVFP4Rows(deq5, q5Out, q5In)
	back5, err := compute.DequantizeNVFP4(p5, s5, ts5, q5Out, q5In)
	if err != nil {
		t.Fatal(err)
	}
	rel5 := v41FP4RelRMS(back5, deq5)
	t.Logf("class=Q5_K shape=%dx%d relRMS=%.4f", q5Out, q5In, rel5)
	if rel5 >= 0.15 {
		t.Fatalf("Q5_K requant relRMS %.4f >= 0.15", rel5)
	}
}

func TestV41FP4TwinEnvUnsetBuildsNothing(t *testing.T) {
	withEnvUnset(t, v41FP4Env)
	name := layerName(0, "attn.wq_a.weight")
	m := v41FP4TestModel(t, name)
	fake := &fakeFP4Backend{native: true}
	if set := requireV41FP4Bind(t, m, fake); set != nil {
		t.Fatal("twin set built with FAK_V41_FP4 unset")
	}
	if fake.uploads != 0 {
		t.Fatalf("uploads=%d with env unset, want 0", fake.uploads)
	}
	if h := requireV41FP4Bind(t, m, fake).v41FP4Handle(name, 8); h != nil {
		t.Fatal("env unset routed a prefill projection to FP4")
	}
}

func TestV41FP4TwinBuiltWhenEnabled(t *testing.T) {
	t.Setenv(v41FP4Env, "1")
	name := layerName(0, "attn.wq_a.weight")
	m := v41FP4TestModel(t, name)
	fake := &fakeFP4Backend{native: true}
	if set := requireV41FP4Bind(t, m, fake); set == nil {
		t.Fatal("no twin set with env on and native backend")
	}
	if fake.uploads != 1 {
		t.Fatalf("uploads=%d, want 1 (one Q8_0 projection)", fake.uploads)
	}
	if m.fp4.set.bytes <= 0 {
		t.Fatal("twin payload bytes not counted")
	}
}

func TestV41FP4TwinStaysWithOwningBackend(t *testing.T) {
	t.Setenv(v41FP4Env, "1")
	m := v41FP4TestModel(t, layerName(0, "attn.wq_a.weight"))
	first, other := &fakeFP4Backend{native: true}, &fakeFP4Backend{native: true}
	if requireV41FP4Bind(t, m, first) == nil || requireV41FP4Bind(t, m, other) != nil {
		t.Fatal("a session must use only weights owned by its backend")
	}
}

func TestV41FP4TwinFallsBackWhenNotNative(t *testing.T) {
	t.Setenv(v41FP4Env, "1")
	name := layerName(0, "attn.wq_a.weight")
	m := v41FP4TestModel(t, name)
	fake := &fakeFP4Backend{native: false}
	if set := requireV41FP4Bind(t, m, fake); set != nil {
		t.Fatal("twin set built on a non-native image")
	}
	if fake.uploads != 0 {
		t.Fatalf("uploads=%d on non-native image, want 0", fake.uploads)
	}
}

func TestV41FP4Dispatch(t *testing.T) {
	name := layerName(0, "attn.wq_a.weight")
	other := layerName(0, "attn.wkv.weight")

	t.Run("env unset never routes", func(t *testing.T) {
		withEnvUnset(t, v41FP4Env)
		m := v41FP4TestModel(t, name, other)
		fake := &fakeFP4Backend{native: true}
		requireV41FP4Bind(t, m, fake)
		for _, rows := range []int{1, 2, 16} {
			if h := requireV41FP4Bind(t, m, fake).v41FP4Handle(name, rows); h != nil {
				t.Fatalf("env unset routed rows=%d to FP4", rows)
			}
		}
		if len(fake.gemms) != 0 {
			t.Fatalf("FP4 GEMM ran %d times with env unset", len(fake.gemms))
		}
	})

	t.Run("prefill routes, decode does not", func(t *testing.T) {
		t.Setenv(v41FP4Env, "1")
		m := v41FP4TestModel(t, name, other)
		fake := &fakeFP4Backend{native: true}
		if requireV41FP4Bind(t, m, fake) == nil {
			t.Fatal("no twins built")
		}
		if h := requireV41FP4Bind(t, m, fake).v41FP4Handle(name, 1); h != nil {
			t.Fatal("rows==1 (decode) routed to FP4")
		}
		if h := requireV41FP4Bind(t, m, fake).v41FP4Handle(name, 4); h == nil {
			t.Fatal("rows>1 (prefill) did not route to FP4")
		}
		if _, err := requireV41FP4Bind(t, m, fake).v41FP4DenseGEMM(name, compute.Tensor{}, 4); err != nil {
			t.Fatal(err)
		}
		if len(fake.gemms) != 1 || fake.gemms[0] != 4 {
			t.Fatalf("gemms=%v, want [4]", fake.gemms)
		}
		if h := requireV41FP4Bind(t, m, fake).v41FP4Handle("model.layers.0.ffn.gate.weight", 4); h != nil {
			t.Fatal("non-twinned projection routed to FP4")
		}
		if _, err := requireV41FP4Bind(t, m, fake).v41FP4DenseGEMM(name, compute.Tensor{}, 1); err == nil {
			t.Fatal("GEMM with rows==1 must not run on the twin path")
		}
	})
}

func TestV41FP4TransientUnavailableRetries(t *testing.T) {
	t.Setenv(v41FP4Env, "1")
	name := layerName(0, "attn.wq_a.weight")
	m := v41FP4TestModel(t, name)
	fake := &fakeFP4Backend{native: false}
	if set := requireV41FP4Bind(t, m, fake); set != nil {
		t.Fatal("twin set built while FP4 was unavailable")
	}
	// A bind during graph capture or a stream fault must not latch the refusal.
	fake.native = true
	if set := requireV41FP4Bind(t, m, fake); set == nil {
		t.Fatal("later bind did not build twins after FP4 became available")
	}
	if fake.uploads != 1 {
		t.Fatalf("uploads=%d after retry, want 1", fake.uploads)
	}
}

func TestV41FP4ReleaseFreesTwins(t *testing.T) {
	t.Setenv(v41FP4Env, "1")
	name := layerName(0, "attn.wq_a.weight")
	m := v41FP4TestModel(t, name)
	fake := &fakeFP4Backend{native: true}
	if requireV41FP4Bind(t, m, fake) == nil {
		t.Fatal("no twins built")
	}
	m.releaseV41FP4Twins()
	if len(fake.handles) != 1 || !fake.handles[0].freed {
		t.Fatalf("handles=%d freed=%v, want one freed handle", len(fake.handles), len(fake.handles) == 1 && fake.handles[0].freed)
	}
	if m.fp4 != nil {
		t.Fatal("twins still routable after release")
	}
}

func TestV41FP4GEMMErrorSurfaces(t *testing.T) {
	t.Setenv(v41FP4Env, "1")
	name := layerName(0, "attn.wq_a.weight")
	m := v41FP4TestModel(t, name)
	fake := &fakeFP4Backend{native: true, gemmErr: errors.New("launch refused")}
	if requireV41FP4Bind(t, m, fake) == nil {
		t.Fatal("no twins built")
	}
	// A selected launch failure must reach the bound projection unchanged.
	if _, err := requireV41FP4Bind(t, m, fake).v41FP4DenseGEMM(name, compute.Tensor{}, 4); err == nil {
		t.Fatal("GEMM refusal was swallowed")
	}
}

func requireV41FP4Bind(t *testing.T, m *Model, be compute.Backend) *v41FP4Twins {
	t.Helper()
	set, err := m.v41FP4EnsureTwins(be)
	if err != nil {
		t.Fatal(err)
	}
	return set
}

type v41FP4FailSecondUpload struct {
	*fakeFP4Backend
	fail bool
}

func (b *v41FP4FailSecondUpload) V41FP4UploadWeight(p, s []byte, g float32, n, k int) (compute.V41FP4Handle, error) {
	if b.fail && b.uploads == 1 {
		return nil, errors.New("device allocation refused")
	}
	return b.fakeFP4Backend.V41FP4UploadWeight(p, s, g, n, k)
}
func TestV41FP4FailedSetupRollsBackAndRetries(t *testing.T) {
	t.Setenv(v41FP4Env, "1")
	m := v41FP4TestModel(t, layerName(0, "attn.wq_a.weight"), layerName(0, "attn.wq_b.weight"))
	be := &v41FP4FailSecondUpload{fakeFP4Backend: &fakeFP4Backend{native: true}, fail: true}
	if set, err := m.v41FP4EnsureTwins(be); err == nil || set != nil || len(be.handles) != 1 || !be.handles[0].freed {
		t.Fatalf("partial setup: set=%v err=%v handles=%v", set, err, be.handles)
	}
	be.fail = false
	if set := requireV41FP4Bind(t, m, be); set == nil || len(set.handles) != 2 {
		t.Fatal("retry did not rebuild both weights")
	}
	m.releaseV41FP4Twins()
}
