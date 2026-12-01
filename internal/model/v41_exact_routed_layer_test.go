package model

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41ExactRoutedTestBackend is a cpu-ref host implementation of the batched
// bit-exact routed SwiGLU seam. It runs compute.V41ExactRoutedLane per lane,
// so it witnesses the seam's wiring and arithmetic on the host only.
type v41ExactRoutedTestBackend struct {
	*v41HalSeamBackend
	batches, gathers int
	clamped          int
	poisonSet        bool
	poison           float32
}

func newV41ExactRoutedTestBackend() *v41ExactRoutedTestBackend {
	return &v41ExactRoutedTestBackend{v41HalSeamBackend: &v41HalSeamBackend{Backend: compute.Default()}}
}

func (b *v41ExactRoutedTestBackend) V41ExactRoutedBatchAvailable() bool { return true }

func (b *v41ExactRoutedTestBackend) V41ExactRoutedSwiGLUBatch(gates, ups []compute.Tensor, weights []float32, limit float32) ([]compute.Tensor, compute.Tensor, error) {
	b.batches++
	if _, err := compute.ValidateV41ExactRoutedBatch(gates, ups, weights, limit); err != nil {
		return nil, compute.Tensor{}, err
	}
	lut := compute.V41ExactSiLULUT(limit)
	var fault uint32
	acts := make([]compute.Tensor, len(gates))
	for p := range gates {
		g := append([]float32(nil), b.Backend.Read(gates[p])...)
		u := append([]float32(nil), b.Backend.Read(ups[p])...)
		if p == 0 && b.poisonSet && len(g) > 0 {
			g[0] = b.poison
		}
		out := make([]float32, len(g))
		for i := range g {
			if limit > 0 && (g[i] > limit || math.Abs(float64(u[i])) > float64(limit)) {
				b.clamped++
			}
			bits, f := compute.V41ExactRoutedLane(math.Float32bits(g[i]), math.Float32bits(u[i]), limit, weights[p], lut)
			fault |= f
			out[i] = math.Float32frombits(bits)
		}
		acts[p] = b.Backend.Upload(compute.NewF32(compute.Default(), []int{len(out)}, out), compute.F32)
	}
	status := []float32{math.Float32frombits(fault), 0, 0, 0}
	return acts, b.Backend.Upload(compute.NewF32(compute.Default(), []int{len(status)}, status), compute.F32), nil
}

func (b *v41ExactRoutedTestBackend) V41ExactRoutedGather(rows []compute.Tensor, width int, status compute.Tensor) (compute.Tensor, error) {
	b.gathers++
	out := make([]float32, 0, len(rows)*width+compute.V41ExactRoutedStatusWords)
	for _, r := range rows {
		v := b.Backend.Read(r)
		if len(v) != width {
			return compute.Tensor{}, fmt.Errorf("test: gather row has %d values, want %d", len(v), width)
		}
		out = append(out, v...)
	}
	st := b.Backend.Read(status)
	if len(st) != compute.V41ExactRoutedStatusWords {
		return compute.Tensor{}, fmt.Errorf("test: gather status has %d words", len(st))
	}
	out = append(out, st...)
	return b.Backend.Upload(compute.NewF32(compute.Default(), []int{len(out)}, out), compute.F32), nil
}

// v41ExactRoutedFusedTestBackend also advertises the fused routed SwiGLU, which
// must keep the batched layer unbound.
type v41ExactRoutedFusedTestBackend struct{ *v41ExactRoutedTestBackend }

func (b *v41ExactRoutedFusedTestBackend) V41RoutedSwiGLUAvailable() bool { return true }

func (b *v41ExactRoutedFusedTestBackend) V41RoutedSwiGLU(gate, up compute.Tensor, limit, weight float32) (compute.Tensor, error) {
	return compute.Tensor{}, errors.New("test: fused routed SwiGLU is not exercised")
}

func v41ExactRoutedSession(t *testing.T, m *Model, b compute.Backend) *Session {
	t.Helper()
	s, err := m.NewBackendSessionChecked(b)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	return s
}

// v41ExactRoutedPickSets returns two pick sets with distinct route weights,
// neither of which is 1, so the weighted product is exercised.
func v41ExactRoutedPickSets(m *Model) [][]routePick {
	k, E := m.Cfg.NumExpertsPerTok, m.Cfg.NumExperts
	a := make([]routePick, k)
	b := make([]routePick, k)
	for slot := 0; slot < k; slot++ {
		a[slot] = routePick{expert: (3*slot + 1) % E, weight: .25 + float32(slot)/8}
		b[slot] = routePick{expert: (5*slot + 2) % E, weight: 1.5 - float32(slot)/8}
	}
	return [][]routePick{a, b}
}

func v41ExactRoutedBitsEqual(t *testing.T, what string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len=%d want %d", what, len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s: index %d got %#x (%g) want %#x (%g)", what, i,
				math.Float32bits(got[i]), got[i], math.Float32bits(want[i]), want[i])
		}
	}
}

// TestSwiGLUExactLUTMatchesModelSilu pins the SiLU lookup to the model's own
// silu for every finite BF16 gate pattern and for the clamp-limit tail.
// fak-test:runtime fast est=1s lane=default
func TestSwiGLUExactLUTMatchesModelSilu(t *testing.T) {
	for _, limit := range []float32{0.01, 0.5, 7, 10} {
		lut := compute.V41ExactSiLULUT(limit)
		if len(lut) != compute.V41ExactSiLULUTLen {
			t.Fatalf("limit %g: LUT len=%d want %d", limit, len(lut), compute.V41ExactSiLULUTLen)
		}
		for b := 0; b < 1<<16; b++ {
			bits := uint32(b) << 16
			if bits&0x7f800000 == 0x7f800000 {
				continue
			}
			want := math.Float32bits(silu(math.Float32frombits(bits)))
			if got := math.Float32bits(lut[b]); got != want {
				t.Fatalf("limit %g: LUT[%#x] bits %#x want %#x (silu(%g))", limit, b, got, want, math.Float32frombits(bits))
			}
		}
		if got, want := math.Float32bits(lut[compute.V41ExactSiLULUTLen-1]), math.Float32bits(silu(limit)); got != want {
			t.Fatalf("limit %g: tail bits %#x want %#x", limit, got, want)
		}
	}
}

// fak-test:runtime fast est=2s lane=default
func TestV41RoutedExactBinderGating(t *testing.T) {
	m := v41IncrementalExpertFixture(t, true, false)

	t.Run("env unset", func(t *testing.T) {
		t.Setenv(v41ExactRoutedBatchEnv, "")
		s := v41ExactRoutedSession(t, m, newV41ExactRoutedTestBackend())
		if s.v41ExactRoutedLayerFunc() != nil {
			t.Fatal("exact routed layer bound with the env unset")
		}
	})
	t.Run("env on, backend lacks the batch seam", func(t *testing.T) {
		t.Setenv(v41ExactRoutedBatchEnv, "1")
		s := v41ExactRoutedSession(t, m, &v41HalSeamBackend{Backend: compute.Default()})
		if s.v41ExactRoutedLayerFunc() != nil {
			t.Fatal("exact routed layer bound without V41ExactRoutedBatchBackend")
		}
	})
	t.Run("env on, device-only policy", func(t *testing.T) {
		t.Setenv(v41ExactRoutedBatchEnv, "1")
		s := v41ExactRoutedSession(t, m, newV41ExactRoutedTestBackend())
		s.SetExecutionPolicy(ExecutionPolicyDeviceOnly)
		if s.v41ExactRoutedLayerFunc() != nil {
			t.Fatal("exact routed layer bound under the device-only policy")
		}
	})
	t.Run("env on, fused routed SwiGLU available", func(t *testing.T) {
		t.Setenv(v41ExactRoutedBatchEnv, "1")
		s := v41ExactRoutedSession(t, m, &v41ExactRoutedFusedTestBackend{newV41ExactRoutedTestBackend()})
		if s.v41ExactRoutedLayerFunc() != nil {
			t.Fatal("exact routed layer bound beside an available fused routed SwiGLU")
		}
	})
	t.Run("env on, eligible backend binds", func(t *testing.T) {
		t.Setenv(v41ExactRoutedBatchEnv, "1")
		s := v41ExactRoutedSession(t, m, newV41ExactRoutedTestBackend())
		if s.v41ExactRoutedLayerFunc() == nil {
			t.Fatal("exact routed layer did not bind for an eligible full-profile backend")
		}
	})
}

// TestV41RoutedExactLayerMatchesPerPick drives the batched exact layer and the
// per-pick device gate/up and down seams over the same full-geometry session,
// then requires the per-pick rows and their routed sum to be bit-identical.
// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime medium est=5s lane=default
func TestV41RoutedExactLayerMatchesPerPick(t *testing.T) {
	t.Setenv(v41ExactRoutedBatchEnv, "1")
	failTriple := func(t *testing.T) v41RoutedTripleLoader {
		return func() ([]float32, []float32, []float32, error) {
			t.Fatal("per-pick reference fell back to the host triple")
			return nil, nil, nil, nil
		}
	}
	failDown := func(t *testing.T) v41RoutedDownLoader {
		return func() ([]float32, error) {
			t.Fatal("per-pick reference fell back to the host down loader")
			return nil, nil
		}
	}
	builds := []struct {
		name  string
		build func(t *testing.T) *Model
	}{
		{"mixed_quant_role", func(t *testing.T) *Model { return v41IncrementalExpertFixture(t, true, false) }},
		{"pinned_slate_plain", func(t *testing.T) *Model { return v41PinnedSlateFixture(t, false) }},
	}
	for _, fx := range builds {
		for _, limit := range []float64{0, 0.05} {
			t.Run(fmt.Sprintf("%s/limit=%g", fx.name, limit), func(t *testing.T) {
				m := fx.build(t)
				m.Cfg.SwigluLimit = limit
				b := newV41ExactRoutedTestBackend()
				s := v41ExactRoutedSession(t, m, b)
				exact := s.v41ExactRoutedLayerFunc()
				gateUp, down := s.v41ExpertGateUpFunc(), s.v41ExpertDownFunc()
				if exact == nil || gateUp == nil || down == nil {
					t.Fatalf("seams not bound: exact=%t gateUp=%t down=%t", exact != nil, gateUp != nil, down != nil)
				}
				H := m.Cfg.HiddenSize
				x := make([]float32, H)
				for i := range x {
					x[i] = v41OracleBF16(float32(i%7-3) * .19)
				}
				for layer := 0; layer < m.Cfg.NumLayers; layer++ {
					for setIdx, picks := range v41ExactRoutedPickSets(m) {
						batches, gathers := b.batches, b.gathers
						rows, outcome, err := exact(layer, picks, x)
						if err != nil || outcome != v41RoutedExpertHandled {
							t.Fatalf("layer %d set %d: outcome=%v err=%v want handled", layer, setIdx, outcome, err)
						}
						if b.batches-batches != 1 || b.gathers-gathers != 1 {
							t.Fatalf("layer %d set %d: batch calls=%d gathers=%d want one each", layer, setIdx, b.batches-batches, b.gathers-gathers)
						}
						want := make([][]float32, len(picks))
						for slot, pick := range picks {
							stem := "ffn.experts." + itoa(pick.expert)
							row, err := m.v41FullRoutedExpertPublished(layer, stem, x, pick.weight, m.Cfg, nil, gateUp, down,
								failTriple(t), failDown(t), false, nil)
							if err != nil {
								t.Fatalf("layer %d set %d slot %d per-pick: %v", layer, setIdx, slot, err)
							}
							want[slot] = row
						}
						for slot := range picks {
							v41ExactRoutedBitsEqual(t, fmt.Sprintf("layer %d set %d slot %d row", layer, setIdx, slot), rows[slot], want[slot])
						}
						wantSum, err := v41FullRoutedSumWith(layer, picks, want, H, nil)
						if err != nil {
							t.Fatal(err)
						}
						gotSum, err := v41FullRoutedSumWith(layer, picks, rows, H, nil)
						if err != nil {
							t.Fatal(err)
						}
						v41ExactRoutedBitsEqual(t, fmt.Sprintf("layer %d set %d sum", layer, setIdx), gotSum, wantSum)
					}
				}
				if limit > 0 && b.clamped == 0 {
					t.Fatal("SwigluLimit never clamped a lane; the clamp arm was not exercised")
				}
			})
		}
	}

	// A selected fault declines the whole layer so the per-pick loop raises its
	// own error; the exact layer never publishes a partial row set.
	for _, c := range []struct {
		name   string
		poison float32
	}{
		{"nan projection", float32(math.NaN())},
		{"inf projection", float32(math.Inf(1))},
		{"bf16 overflow projection", math.MaxFloat32},
	} {
		t.Run("fault/"+c.name, func(t *testing.T) {
			m := v41IncrementalExpertFixture(t, true, false)
			b := newV41ExactRoutedTestBackend()
			b.poisonSet, b.poison = true, c.poison
			s := v41ExactRoutedSession(t, m, b)
			exact := s.v41ExactRoutedLayerFunc()
			if exact == nil {
				t.Fatal("exact routed layer did not bind")
			}
			x := make([]float32, m.Cfg.HiddenSize)
			for i := range x {
				x[i] = v41OracleBF16(float32(i%5-2) * .31)
			}
			rows, outcome, err := exact(0, v41ExactRoutedPickSets(m)[0], x)
			if outcome != v41RoutedExpertDeclined || err != nil || rows != nil {
				t.Fatalf("outcome=%v err=%v rows=%v, want declined with no rows", outcome, err, rows != nil)
			}
		})
	}
}
