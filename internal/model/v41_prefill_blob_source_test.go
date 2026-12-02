package model

// CPU witnesses for the tier-served raw blob source and the staging budget (v41_prefill_blob_source.go). No
// device is used. The fixture is a GGUF-shaped byte image held by an expert checkpoint tier; the expected blob is
// built from that image directly, never through the tier.

import (
	"bytes"
	"fmt"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41TierFixtureProjs are the three routed projections in blob order: gate (w1), up (w3), down (w2).
var v41TierFixtureProjs = [3]string{"gate_proj", "up_proj", "down_proj"}

// v41TierFixture builds a GGUF-shaped image of L layers, each with gate, up and down fused [E, rows, cols] IQ2_XXS
// tensors, indexes it in a tier, and returns the tier plus the fixture bytes per layer and projection.
func v41TierFixture(t *testing.T, L, E, H, I int) (*ExpertCheckpointTier, [][3][]byte) {
	t.Helper()
	var data []byte
	var fused []FusedExpertTensor
	want := make([][3][]byte, L)
	for l := 0; l < L; l++ {
		for p, proj := range v41TierFixtureProjs {
			rows, cols := I, H
			if p == 2 {
				rows, cols = H, I
			}
			stride := rows * (cols / 256) * iq2xxsBlockBytes
			seg := make([]byte, E*stride)
			for i := range seg {
				seg[i] = byte(i*13 + l*29 + p*71 + (i>>8)*5)
			}
			want[l][p] = seg
			fused = append(fused, FusedExpertTensor{
				Name: fmt.Sprintf("blk.%d.%s.weight", l, proj), Arch: "deepseek41", Layer: l, Proj: proj,
				Quant: ExpertCheckpointIQ2XXS, Offset: int64(len(data)), Experts: E, Rows: rows, Cols: cols,
			})
			data = append(data, seg...)
		}
	}
	tier := NewExpertCheckpointTier(0)
	if err := tier.AddShard(bytes.NewReader(data), int64(len(data)), fused); err != nil {
		t.Fatalf("AddShard: %v", err)
	}
	return tier, want
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillBlobSourceTierServedPacksGGUFBytes(t *testing.T) {
	const L, E, H, I = 2, 2, 256, 256
	tier, image := v41TierFixture(t, L, E, H, I)
	m := &Model{Cfg: Config{NumLayers: L, NumExperts: E, HiddenSize: H, MoEIntermediateSize: I}, kqw: map[string]*kQuantTensor{}}
	m.SetExpertCheckpoint(tier)
	be := &v41WireFake{v41FusedFake: v41FusedFake{qualified: true}}
	s := &Session{M: m, Backend: be}
	st := &v41ForwardState{}
	t.Setenv(v41PrefillRoutedGateEnv, "1")
	t.Setenv(v41PrefillUbatchEnv, "64")
	s.v41InstallPrefillRouted(st)
	src := st.prefillRoutedSource
	if src == nil {
		t.Fatalf("installer did not bind a source for a tier-served model (fallbacks=%v)", st.prefillRouted)
	}
	if src.Dtype != compute.IQ2_XXS {
		t.Fatalf("source dtype = %v, want IQ2_XXS", src.Dtype)
	}
	tier.mu.Lock()
	reads := tier.reads
	tier.mu.Unlock()
	if reads != 0 {
		t.Fatalf("install faulted %d expert ranges; sizing must read the index only", reads)
	}
	all := v41PrefillAllExperts(E)
	for l := 0; l < L; l++ {
		got, err := src.Blob(l, all)
		if err != nil {
			t.Fatalf("layer %d blob: %v", l, err)
		}
		var wantBlob []byte
		for e := 0; e < E; e++ {
			for p := range image[l] {
				stride := len(image[l][p]) / E
				wantBlob = append(wantBlob, image[l][p][e*stride:(e+1)*stride]...)
			}
		}
		if !bytes.Equal(got, wantBlob) {
			t.Fatalf("layer %d tier-served blob differs from the GGUF fixture bytes (gate|up|down per expert)", l)
		}
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillBlobSourceStagingNeedAndFit(t *testing.T) {
	const H, I = 256, 256
	need := v41PrefillStagingNeed(6144, int64(H)*int64(I)*2)
	if want := int64(v41PrefillRoutedSlots)*6144 + int64(H)*int64(I)*2; need != want {
		t.Fatalf("staging need = %d, want slots x blob + fp16 = %d", need, want)
	}
	for _, tc := range []struct {
		name       string
		free, ring int64
		fits       bool
	}{
		{"exact fit", need, 0, true},
		{"one byte short", need - 1, 0, false},
		{"ring ceiling counted", need + 100, 101, false},
		{"ring ceiling fits", need + 100, 100, true},
	} {
		if got := v41PrefillStagingFits(tc.free, tc.ring, need); got != tc.fits {
			t.Fatalf("%s: fits = %v, want %v", tc.name, got, tc.fits)
		}
	}
}

// v41CapacityWireFake reports a probed device capacity, so the installer's budget check runs.
type v41CapacityWireFake struct {
	v41WireFake
	total, free int64
}

func (f *v41CapacityWireFake) Caps() compute.Caps { return compute.Caps{CapacityProbe: true} }

func (f *v41CapacityWireFake) DeviceMemory() (total, free int64, known bool) {
	return f.total, f.free, true
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillStagingBudgetRefusesBeforePrepare(t *testing.T) {
	const L, E, H, I = 2, 3, 256, 256
	maxBlob := int64(E * (4*I + 4*I + 4*H)) // one layer's raw blob, from the v41WireModel sizes
	need := v41PrefillStagingNeed(maxBlob, int64(H)*int64(I)*2)
	for _, tc := range []struct {
		name    string
		free    int64
		install bool
	}{
		{"free one byte short is refused", need - 1, false},
		{"free exactly the need installs", need, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := v41WireModel(L, E, H, I)
			be := &v41CapacityWireFake{v41WireFake: v41WireFake{v41FusedFake: v41FusedFake{qualified: true}}, total: 2 * need, free: tc.free}
			s := &Session{M: m, Backend: be}
			st := &v41ForwardState{}
			t.Setenv(v41PrefillRoutedGateEnv, "1")
			t.Setenv(v41PrefillUbatchEnv, "64")
			s.v41InstallPrefillRouted(st)
			if tc.install {
				if st.prefillRoutedSource == nil || be.prepCalls != 1 {
					t.Fatalf("install refused with free == need: source=%v prepare calls=%d", st.prefillRoutedSource != nil, be.prepCalls)
				}
				return
			}
			if st.prefillRoutedSource != nil {
				t.Fatal("source bound although the staging budget does not fit")
			}
			if be.prepCalls != 0 {
				t.Fatalf("prepare ran %d times; the budget refusal must come before Prepare", be.prepCalls)
			}
			if got := st.prefillRouted.Fallbacks[v41PrefillReasonStagingBudget]; got != 1 {
				t.Fatalf("staging_budget_refused count = %d, want 1 (fallbacks=%v)", got, st.prefillRouted.Fallbacks)
			}
		})
	}
}
