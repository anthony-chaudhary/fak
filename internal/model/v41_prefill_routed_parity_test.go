package model

// CPU end-to-end parity for the fused routed prefill hook (v41_prefill_routed_hook.go). The installer
// (v41InstallPrefillRouted) packs the routed experts from real IQ2_XXS raw bytes; a host fake backend computes
// the routed MoE in f32 from those staged blobs with its own matvec loops. The reference is the historical
// token-major contraction on the same dequantized weights. No device is used.

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	v41ParityH     = 256 // one IQ2_XXS superblock per gate/up row
	v41ParityI     = 256
	v41ParityE     = 8
	v41ParityTopK  = 2
	v41ParityLimit = float32(0.75)
	// bf16 0x3A00 == 2^-11: the per-block scale. Keeps row magnitudes O(1) so f32 cancellation stays small, and the
	// SwiGLU clamp engages on the test inputs.
	v41ParityScaleBF16 = 0x3A00
)

// v41ParityFusedBackend is a host V41PrefillRoutedBackend. Run decodes the staged whole-layer blob by
// expert order and contracts each group row with naive f32 matvecs, independent of the model's matRows.
type v41ParityFusedBackend struct {
	compute.Backend
	cfg      Config
	next     int
	live     map[int][]byte
	prepArgs [6]int
	prepN    int
	runs     int
}

func (f *v41ParityFusedBackend) V41PrefillRoutedQualified() bool { return true }

func (f *v41ParityFusedBackend) V41PrefillRoutedPrepare(maxTokens, E, H, I, maxBlobBytes, slabBytes int) error {
	f.prepN++
	f.prepArgs = [6]int{maxTokens, E, H, I, maxBlobBytes, slabBytes}
	return nil
}

func (f *v41ParityFusedBackend) V41PrefillRoutedStage(blob []byte) (any, error) {
	if f.live == nil {
		f.live = map[int][]byte{}
	}
	f.next++
	f.live[f.next] = blob
	return f.next, nil
}

func (f *v41ParityFusedBackend) V41PrefillRoutedRelease(handle any) error {
	if handle == nil {
		return nil
	}
	id, ok := handle.(int)
	if !ok {
		return fmt.Errorf("parity fake: foreign handle %T", handle)
	}
	if _, ok := f.live[id]; !ok {
		return fmt.Errorf("parity fake: release of unknown handle %d", id)
	}
	delete(f.live, id)
	return nil
}

func (f *v41ParityFusedBackend) V41PrefillRoutedRun(handle any, dt compute.Dtype, H, I, T, E int, x []float32, groups compute.V41RoutedGroups, limit float32) ([]float32, error) {
	f.runs++
	id, _ := handle.(int)
	blob, ok := f.live[id]
	if !ok {
		return nil, fmt.Errorf("parity fake: run on unknown handle %v", handle)
	}
	if dt != compute.IQ2_XXS {
		return nil, fmt.Errorf("parity fake: dtype %v", dt)
	}
	if len(x) != T*H || len(groups.Experts) != E {
		return nil, fmt.Errorf("parity fake: shape x=%d T=%d groups=%d E=%d", len(x), T, len(groups.Experts), E)
	}
	gateB, downB := v41ParityBytes(I, H), v41ParityBytes(H, I)
	perExpert := 2*gateB + downB
	if len(blob) != perExpert*E {
		return nil, fmt.Errorf("parity fake: blob %d bytes, want %d for E=%d", len(blob), perExpert*E, E)
	}
	y := make([]float32, T*H)
	for u, e := range groups.Experts {
		if e != u {
			return nil, fmt.Errorf("parity fake: group %d is expert %d, blob is whole-layer ascending", u, e)
		}
		base := u * perExpert
		w1 := v41ParityDecode(blob[base:base+gateB], I, H)
		w3 := v41ParityDecode(blob[base+gateB:base+2*gateB], I, H)
		w2 := v41ParityDecode(blob[base+2*gateB:base+perExpert], H, I)
		for i := int(groups.GroupOff[u]); i < int(groups.GroupOff[u+1]); i++ {
			row := int(groups.Rows[i])
			wt := groups.Weights[i]
			xn := x[row*H : (row+1)*H]
			h1 := v41ParityMatvec(w1, xn, I, H)
			h3 := v41ParityMatvec(w3, xn, I, H)
			for j := range h1 {
				// SwiGLU clamp: gate capped above, up clamped to [-limit, limit].
				g := h1[j]
				if limit > 0 && g > limit {
					g = limit
				}
				u := v41ParityClamp(h3[j], limit)
				h1[j] = float32(float64(g) / (1 + math.Exp(-float64(g))) * float64(u))
			}
			out := v41ParityMatvec(w2, h1, H, I)
			for j := range out {
				y[row*H+j] += wt * out[j]
			}
		}
	}
	return y, nil
}

func v41ParityClamp(v, limit float32) float32 {
	if limit > 0 && v > limit {
		return limit
	}
	if limit > 0 && v < -limit {
		return -limit
	}
	return v
}

// v41ParityBytes is the raw IQ2_XXS size of a [rows, cols] projection (cols is a whole number of superblocks).
func v41ParityBytes(rows, cols int) int {
	return rows * (cols / 256) * kindIQ2XXS.blockBytes()
}

// v41ParityDecode dequantizes a [rows, cols] IQ2_XXS raw projection to row-major f32.
func v41ParityDecode(raw []byte, rows, cols int) []float32 {
	bb := kindIQ2XXS.blockBytes()
	out := make([]float32, rows*cols)
	nblk := cols / 256
	for r := 0; r < rows; r++ {
		for b := 0; b < nblk; b++ {
			off := (r*nblk + b) * bb
			kQuantDequantSuperBlock(out[r*cols+b*256:r*cols+(b+1)*256], raw[off:off+bb], kindIQ2XXS)
		}
	}
	return out
}

func v41ParityMatvec(w, x []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var acc float64
		for c := 0; c < cols; c++ {
			acc += float64(w[r*cols+c]) * float64(x[c])
		}
		out[r] = float32(acc)
	}
	return out
}

// v41ParityRoutedModel builds an L-layer host model whose routed experts are resident IQ2_XXS raw bytes
// (the installer's only admitted source). Each block carries the v41ParityScaleBF16 scale.
func v41ParityRoutedModel(L, E, H, I int) *Model {
	m := &Model{
		Cfg: Config{NumLayers: L, NumExperts: E, HiddenSize: H, MoEIntermediateSize: I,
			SwigluLimit: float64(v41ParityLimit), NumExpertsPerTok: v41ParityTopK},
		kqw: map[string]*kQuantTensor{},
	}
	state := uint64(0x5eed41)
	fill := func(n int) []byte {
		raw := make([]byte, n)
		for j := range raw {
			state ^= state << 13
			state ^= state >> 7
			state ^= state << 17
			raw[j] = byte(state)
		}
		bb := kindIQ2XXS.blockBytes()
		for off := 0; off+bb <= len(raw); off += bb {
			binary.LittleEndian.PutUint16(raw[off:], v41ParityScaleBF16)
		}
		return raw
	}
	for l := 0; l < L; l++ {
		for e := 0; e < E; e++ {
			names := v41PrefillExpertNames(l, e)
			m.kqw[names[0]] = &kQuantTensor{out: I, in: H, nblk: H / 256, kind: kindIQ2XXS, raw: fill(v41ParityBytes(I, H))}
			m.kqw[names[1]] = &kQuantTensor{out: I, in: H, nblk: H / 256, kind: kindIQ2XXS, raw: fill(v41ParityBytes(I, H))}
			m.kqw[names[2]] = &kQuantTensor{out: H, in: I, nblk: I / 256, kind: kindIQ2XXS, raw: fill(v41ParityBytes(H, I))}
		}
	}
	return m
}

// v41ParityPicks routes each token to v41ParityTopK distinct experts with deterministic weights.
func v41ParityPicks(T, layer int) [][]routePick {
	picks := make([][]routePick, T)
	for t := range picks {
		a := (t + 3*layer) % v41ParityE
		b := (t*5 + layer + 1) % v41ParityE
		if b == a {
			b = (a + 1) % v41ParityE
		}
		wa := float32(1+t%3) / 4
		picks[t] = []routePick{{expert: a, weight: wa}, {expert: b, weight: 1 - wa}}
	}
	return picks
}

// rowPeak is the largest |v| in one reference row; the parity tolerance scales with it.
func rowPeak(row []float32) float64 {
	peak := 0.0
	for _, v := range row {
		peak = math.Max(peak, math.Abs(float64(v)))
	}
	return peak
}

func v41ParityRows(T, H, layer int) [][]float32 {
	rows := make([][]float32, T)
	for t := range rows {
		rows[t] = make([]float32, H)
		for j := range rows[t] {
			rows[t][j] = float32(math.Sin(float64(0.37*float64(t*H+j) + float64(layer))))
		}
	}
	return rows
}

// v41ParityHistorical is the token-major reference: each pick contracted by the historical v41SwiGLU on the
// same dequantized weights, weighted and summed in slot order.
func v41ParityHistorical(m *Model, layer int, x [][]float32, picks [][]routePick) [][]float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	out := make([][]float32, len(x))
	for t := range x {
		row := make([]float32, H)
		for _, p := range picks[t] {
			names := v41PrefillExpertNames(layer, p.expert)
			w1 := v41ParityDecode(m.kqw[names[0]].raw, I, H)
			w3 := v41ParityDecode(m.kqw[names[1]].raw, I, H)
			w2 := v41ParityDecode(m.kqw[names[2]].raw, H, I)
			y := v41SwiGLU(w1, w3, w2, x[t], I, H, cfg)
			for j := range y {
				row[j] += p.weight * y[j]
			}
		}
		out[t] = row
	}
	return out
}

// fak-test:runtime fast est=2s lane=default
func TestV41PrefillRoutedHookCPUParityWithHistoricalContraction(t *testing.T) {
	const L = 2
	for _, T := range []int{16, 40, 64} {
		t.Run(fmt.Sprintf("tokens=%d", T), func(t *testing.T) {
			t.Setenv(v41PrefillRoutedGateEnv, "1")
			t.Setenv(v41PrefillUbatchEnv, "16")
			m := v41ParityRoutedModel(L, v41ParityE, v41ParityH, v41ParityI)
			be := &v41ParityFusedBackend{cfg: m.Cfg}
			s := &Session{M: m, Backend: be}
			st := &v41ForwardState{callbackOwner: s}
			s.v41InstallPrefillRouted(st)
			if st.prefillRoutedSource == nil {
				t.Fatal("installer refused the resident IQ2_XXS experts; fused path has no blob source")
			}
			if be.prepN != 1 || be.prepArgs[0] != 16 || be.prepArgs[1] != v41ParityE {
				t.Fatalf("prepare calls=%d args=%v", be.prepN, be.prepArgs)
			}
			clampEngaged, maxDelta, maxPeak := false, 0.0, 0.0
			for layer := 0; layer < L; layer++ {
				x := v41ParityRows(T, v41ParityH, layer)
				picks := v41ParityPicks(T, layer)
				in := v41LayerMoEInput{l: layer, H: v41ParityH}
				got, handled, err := m.v41PrefillRoutedFused(in, st, x, picks)
				if err != nil {
					t.Fatalf("layer %d: %v", layer, err)
				}
				if !handled {
					t.Fatalf("layer %d declined: %v", layer, st.prefillRouted.Fallbacks)
				}
				want := v41ParityHistorical(m, layer, x, picks)
				for tok := range want {
					for j := range want[tok] {
						d := math.Abs(float64(got[tok][j] - want[tok][j]))
						maxDelta = math.Max(maxDelta, d)
						maxPeak = math.Max(maxPeak, math.Abs(float64(want[tok][j])))
						// Tolerance is relative to the token row's peak: the historical matRows accumulates in f32, the fake in f64.
						if d > 1e-4*(1+rowPeak(want[tok])) {
							t.Fatalf("layer %d token %d lane %d: fused=%g historical=%g", layer, tok, j, got[tok][j], want[tok][j])
						}
					}
				}
				for _, p := range picks[0] {
					names := v41PrefillExpertNames(layer, p.expert)
					g := v41ParityDecode(m.kqw[names[0]].raw, v41ParityI, v41ParityH)
					for i := 0; i < v41ParityI; i++ {
						if math.Abs(float64(v41ParityMatvec(g[i*v41ParityH:(i+1)*v41ParityH], x[0], 1, v41ParityH)[0])) > float64(v41ParityLimit) {
							clampEngaged = true
						}
					}
				}
			}
			if err := st.drainPrefillRouted(); err != nil {
				t.Fatalf("drain: %v", err)
			}
			if len(be.live) != 0 {
				t.Fatalf("staged handles still live after forward drain: %d", len(be.live))
			}
			if be.runs != L*len(v41PrefillUbatchWindows(T, 16)) {
				t.Fatalf("runs=%d want %d (one per layer per ubatch window)", be.runs, L*len(v41PrefillUbatchWindows(T, 16)))
			}
			if len(st.prefillRouted.Fallbacks) != 0 {
				t.Fatalf("unexpected fallbacks: %v", st.prefillRouted.Fallbacks)
			}
			if !clampEngaged {
				t.Fatal("SwiGLU clamp never engaged on the test inputs; the clamp is not witnessed")
			}
			t.Logf("tokens=%d layers=%d max_abs_delta=%g max_abs_ref=%g", T, L, maxDelta, maxPeak)
		})
	}
}
