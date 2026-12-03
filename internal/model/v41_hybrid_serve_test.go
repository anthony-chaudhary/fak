package model

import (
	"bytes"
	"errors"
	"expvar"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

func v41HybridCounter(key string) int64 {
	v := v41HybridVars.Get(key)
	if v == nil {
		return 0
	}
	return v.(*expvar.Int).Value()
}

// TestHostiqExpertQ8KernelMatchesLayerReference: one routed expert through the hostiq q8
// kernel equals hostiqLayerForwardLimitScratch on the same activation, bit for bit, with the
// swiglu_limit clamp engaged.
func TestHostiqExpertQ8KernelMatchesLayerReference(t *testing.T) {
	const dim, ffn = 512, 256
	const limit = float32(4)
	rng := rand.New(rand.NewSource(91))
	gate := hostiqRandMatrix(rng, hostiq.IQ2XXS, ffn, dim)
	up := hostiqRandMatrix(rng, hostiq.IQ2XXS, ffn, dim)
	down := hostiqRandMatrix(rng, hostiq.IQ2XXS, dim, ffn)
	x := pagingRandVec(rng, dim)

	// Quantize once with the hostiq contract and hand the same blocks to the kernel as a v41Q8Row,
	// so the comparison exercises the conversion and the expert math, not a second quantizer.
	blocks, err := hostiq.QuantizeTokens(x, 1, dim)
	if err != nil {
		t.Fatal(err)
	}
	row := v41Q8Row{Scales: make([]float32, len(blocks)), Quants: make([]int8, dim)}
	for b, blk := range blocks {
		row.Scales[b] = blk.D
		copy(row.Quants[b*v41Q8BlockSize:], blk.Qs[:])
	}

	kern := &hostiqExpertQ8Kernel{
		mats: func(layer, expert int) (hostiq.Matrix, hostiq.Matrix, hostiq.Matrix, error) {
			if layer != 2 || expert != 7 {
				return hostiq.Matrix{}, hostiq.Matrix{}, hostiq.Matrix{}, errors.New("unexpected expert")
			}
			return gate, up, down, nil
		},
		swigluLimit: limit,
	}
	got, err := kern.ExpertForwardQ8(2, 7, row)
	if err != nil {
		t.Fatalf("kernel: %v", err)
	}

	want := make([]float32, dim)
	if err := hostiqLayerForwardLimitScratch(nil, limit, hostiq.SharedCrew(), hostiq.ModeQ8K,
		[]hostiq.Matrix{gate}, []hostiq.Matrix{up}, []hostiq.Matrix{down},
		[]int32{0}, []float32{1}, x, 1, 1, want); err != nil {
		t.Fatalf("reference: %v", err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("out[%d]=%v want %v", i, got[i], want[i])
		}
	}
}

func TestHostiqExpertQ8KernelRejectsShapeAndNilMats(t *testing.T) {
	var nilKern *hostiqExpertQ8Kernel
	if _, err := nilKern.ExpertForwardQ8(0, 0, v41Q8Row{}); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("nil kernel: err=%v want ErrV41HybridRouting", err)
	}
	kern := &hostiqExpertQ8Kernel{mats: func(int, int) (hostiq.Matrix, hostiq.Matrix, hostiq.Matrix, error) {
		m := hostiq.Matrix{Format: hostiq.IQ2XXS, Rows: 256, Cols: 512, Raw: make([]byte, 256*512/hostiq.BlockWeights*hostiq.IQ2XXS.BlockBytes())}
		return m, m, m, nil // down.Cols must be ffn=256, not 512: a refused shape
	}}
	x := v41Q8Row{Scales: make([]float32, 2), Quants: make([]int8, 512)}
	if _, err := kern.ExpertForwardQ8(0, 0, x); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("bad shape: err=%v want ErrV41HybridRouting", err)
	}
}

func TestV41HybridHostRoutedGateAndCounters(t *testing.T) {
	const dim = 512
	rng := rand.New(rand.NewSource(12))
	hidden := pagingRandVec(rng, dim)
	picks := []routePick{{expert: 3, weight: 0.25}, {expert: 9, weight: 0.5}}
	kern := v41RefQ8Expert{dim: dim, w: make([][]int8, dim)}
	for i := range kern.w {
		kern.w[i] = make([]int8, dim)
		for j := range kern.w[i] {
			kern.w[i][j] = int8(rng.Intn(255) - 127)
		}
	}
	placement := V41StaticPlacementOutcome{DeviceLayers: []int{0}, HostLayers: []int{5}}

	m := &Model{}
	m.Cfg.HiddenSize = dim

	// Flag off: nothing handled, nothing counted.
	t.Setenv(V41StaticPlacementEnvVar, "")
	base := v41HybridCounter(v41HybridVarHostCalls)
	if _, handled, _ := m.v41HybridHostRouted(5, hidden, picks); handled {
		t.Fatal("flag off must not handle the layer")
	}

	t.Setenv(V41StaticPlacementEnvVar, "1")
	noPlace := v41HybridCounter(v41HybridVarFallback + v41HybridReasonNoPlace)
	if _, handled, _ := m.v41HybridHostRouted(5, hidden, picks); handled {
		t.Fatal("no loaded state must fall back")
	}
	if got := v41HybridCounter(v41HybridVarFallback+v41HybridReasonNoPlace) - noPlace; got != 1 {
		t.Fatalf("fallback_no_placement delta=%d want 1", got)
	}

	m.v41Hybrid = newV41HybridServeState(placement, nil)
	noKern := v41HybridCounter(v41HybridVarFallback + v41HybridReasonNoKernel)
	if _, handled, _ := m.v41HybridHostRouted(5, hidden, picks); handled {
		t.Fatal("nil kernel must fall back")
	}
	if got := v41HybridCounter(v41HybridVarFallback+v41HybridReasonNoKernel) - noKern; got != 1 {
		t.Fatalf("fallback_no_host_kernel delta=%d want 1", got)
	}

	m.v41Hybrid = newV41HybridServeState(placement, kern)
	if _, handled, _ := m.v41HybridHostRouted(0, hidden, picks); handled {
		t.Fatal("device layer must keep the existing route")
	}
	got, handled, err := m.v41HybridHostRouted(5, hidden, picks)
	if err != nil || !handled {
		t.Fatalf("host layer: handled=%v err=%v", handled, err)
	}
	want, err := V41HybridHostLayerRouted(kern, 5, []v41HybridPick{{Expert: 3, Weight: 0.25}, {Expert: 9, Weight: 0.5}}, hidden, dim)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("out[%d]=%v want %v", i, got[i], want[i])
		}
	}
	if d := v41HybridCounter(v41HybridVarHostCalls) - base; d != 1 {
		t.Fatalf("host_layer_calls delta=%d want 1", d)
	}
}

func TestV41HybridLoadPlacementLogsOneLine(t *testing.T) {
	layers := []V41StaticLayerBytes{{Layer: 0, Bytes: 100}, {Layer: 1, Bytes: 100}, {Layer: 2, Bytes: 100}, {Layer: 3, Bytes: 100}}
	var log bytes.Buffer
	placement, err := v41HybridLoadPlacement(layers, 50, 350, 0, &log)
	if err != nil {
		t.Fatal(err)
	}
	if len(placement.DeviceLayers) != 3 || len(placement.HostLayers) != 1 || placement.HostLayers[0] != 3 {
		t.Fatalf("placement device=%v host=%v", placement.DeviceLayers, placement.HostLayers)
	}
	want := "moe static placement: device_layers=3 host_layers=1 device_bytes=300 host_bytes=100\n"
	if log.String() != want {
		t.Fatalf("log=%q want %q", log.String(), want)
	}

	log.Reset()
	if _, err := v41HybridLoadPlacement(layers, 50, 40, 0, &log); !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("non-routed over free VRAM: err=%v want ErrV41StaticPlacement", err)
	}
	if strings.Contains(log.String(), "device_layers") {
		t.Fatalf("refused placement must not log a placement line: %q", log.String())
	}
}

func TestV41HybridQ8BlocksRefusesBadRows(t *testing.T) {
	if _, err := v41HybridQ8Blocks(v41Q8Row{}); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("empty row: err=%v", err)
	}
	if _, err := v41HybridQ8Blocks(v41Q8Row{Scales: make([]float32, 1), Quants: make([]int8, 255)}); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("short quants: err=%v", err)
	}
}
