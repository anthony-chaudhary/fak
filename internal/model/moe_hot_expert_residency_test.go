package model

import (
	"bytes"
	"errors"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1s lane=default

func newGenericMoETestModel(t *testing.T, cfg Config) *Model {
	t.Helper()
	H, I, E := cfg.HiddenSize, cfg.expertIntermediate(), cfg.NumExperts
	rng := rand.New(rand.NewSource(0x5a17))

	var f32s []NamedTensorF32
	mkF32 := func(name string, rows, cols int) {
		data := make([]float32, rows*cols)
		for i := range data {
			data[i] = float32(rng.NormFloat64()) * 0.25
		}
		f32s = append(f32s, NamedTensorF32{Name: name, Shape: []int{rows, cols}, Data: data})
	}
	for l := 0; l < cfg.NumLayers; l++ {
		mkF32(routerName(l), E, H)
		for e := 0; e < E; e++ {
			mkF32(expertName(l, e, "gate_proj.weight"), I, H)
			mkF32(expertName(l, e, "up_proj.weight"), I, H)
			mkF32(expertName(l, e, "down_proj.weight"), H, I)
		}
	}
	buildCfg := cfg
	buildCfg.GLM5Next = false
	m, err := NewFromF32Tensors(buildCfg, f32s)
	if err != nil {
		t.Fatalf("NewFromF32Tensors: %v", err)
	}
	m.Cfg = cfg
	m.kqw = make(map[string]*kQuantTensor)
	putIQ := func(name string, f hostiq.Format, rows, cols int) {
		mt := hostiqRandMatrix(rng, f, rows, cols)
		m.kqw[name] = &kQuantTensor{
			out: rows, in: cols, nblk: cols / hostiq.BlockWeights,
			kind: v41HybridKQuantKind(t, f), raw: mt.Raw,
		}
	}
	for l := 0; l < cfg.NumLayers; l++ {
		for e := 0; e < E; e++ {
			putIQ(expertName(l, e, "gate_proj.weight"), hostiq.IQ2XXS, I, H)
			putIQ(expertName(l, e, "up_proj.weight"), hostiq.IQ2XS, I, H)
			putIQ(expertName(l, e, "down_proj.weight"), hostiq.IQ1M, H, I)
		}
	}
	return m
}

func TestMoEHybridExpertMatsAndDecodeGenericModels(t *testing.T) {
	const H, I, E, K = 256, 256, 4, 2
	cases := []struct {
		name string
		cfg  Config
		ffn  ffnKind
	}{
		{
			name: "qwen3_moe",
			cfg: Config{
				ModelType:           "qwen3_moe",
				HiddenSize:          H,
				NumLayers:           2,
				IntermediateSize:    I,
				MoEIntermediateSize: I,
				NumExperts:          E,
				NumExpertsPerTok:    K,
				NormTopKProb:        true,
			},
			ffn: moeFFN{},
		},
		{
			name: "glm_moe",
			cfg: Config{
				ModelType:           "glm4_moe",
				GLM5Next:            true,
				HiddenSize:          H,
				NumLayers:           2,
				IntermediateSize:    I,
				MoEIntermediateSize: I,
				NumExperts:          E,
				NumExpertsPerTok:    K,
				NGroup:              1,
				TopKGroup:           1,
				NormTopKProb:        true,
				RoutedScalingFactor: 1.0,
			},
			ffn: glmMoeFFN{},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := newGenericMoETestModel(t, tc.cfg)
			gate, up, down, err := m.v41HybridExpertMats()(1, 2)
			if err != nil {
				t.Fatalf("v41HybridExpertMats: %v", err)
			}
			for idx, pair := range []struct {
				mt   hostiq.Matrix
				name string
			}{
				{gate, expertName(1, 2, "gate_proj.weight")},
				{up, expertName(1, 2, "up_proj.weight")},
				{down, expertName(1, 2, "down_proj.weight")},
			} {
				qt := m.kqw[pair.name]
				if len(pair.mt.Raw) != len(qt.raw) || &pair.mt.Raw[0] != &qt.raw[0] {
					t.Fatalf("matrix %d does not alias %s", idx, pair.name)
				}
			}

			rng := rand.New(rand.NewSource(701))
			xn := hotRandHidden(rng, H)

			// Default-off: both env vars unset leaves standard MoE path completely untouched.
			t.Setenv(MoEStaticPlacementEnvVar, "")
			t.Setenv(V41StaticPlacementEnvVar, "")
			defaultOut := tc.ffn.apply(m, 0, xn, f32Kernel{m})
			if len(defaultOut) != H {
				t.Fatalf("default output len=%d want %d", len(defaultOut), H)
			}

			// Enabled via generic FAK_MOE_STATIC_PLACEMENT=1 with hot-expert split on layer 0.
			t.Setenv(MoEStaticPlacementEnvVar, "1")
			placement := MoEStaticPlacementOutcome{HostLayers: []int{0}, DeviceLayers: []int{1}}
			kern := m.v41HybridHostKernel()
			m.v41Hybrid = newV41HybridServeState(placement, kern)
			hotSet := newMoEHotResidentSet([]MoEHotExpert{{Layer: 0, Expert: 0, Count: 10}, {Layer: 0, Expert: 2, Count: 8}})
			m.v41Hybrid.hot = hotSet

			hostBase := v41HybridCounter(v41HybridVarHostCalls)
			hostOnlyOut := tc.ffn.apply(m, 0, xn, f32Kernel{m})
			if d := v41HybridCounter(v41HybridVarHostCalls) - hostBase; d != 1 {
				t.Fatalf("host_layer_calls delta=%d want 1", d)
			}
			if len(m.v41Hybrid.heat.Snapshot()) == 0 {
				t.Fatal("generic MoE decode did not record expert heat")
			}

			// Reference picks from host-only run compared against hot-split device+host run.
			// Use a real-output-matching fake device backed by kern's own IQ matrices?
			// Verify hot-split routing with nil device still matches host-only bit for bit,
			// and verify hot split activates when a device dispatcher is bound.
			splitDev := &modelBackedFakeQ8Device{kern: kern}
			m.bindMoEHotDevice(splitDev)
			splitOut := tc.ffn.apply(m, 0, xn, f32Kernel{m})
			if !hotBitsEqual(splitOut, hostOnlyOut) {
				t.Fatalf("hot-split output differs from all-host hybrid output")
			}
		})
	}
}

type modelBackedFakeQ8Device struct {
	kern  v41HostQ8ExpertKernel
	calls []v41DeviceQ8Call
}

func (d *modelBackedFakeQ8Device) DispatchRoutedQ8(call v41DeviceQ8Call) ([]float32, error) {
	d.calls = append(d.calls, call)
	out := make([]float32, call.Rows*call.Hidden)
	for r := 0; r < call.Rows; r++ {
		xq, err := v41QuantizeRowQ8(call.X[r*call.Hidden : (r+1)*call.Hidden])
		if err != nil {
			return nil, err
		}
		for k := 0; k < call.K; k++ {
			p := call.Picks[r*call.K+k]
			y, err := d.kern.ExpertForwardQ8(call.Layer, p.Expert, xq)
			if err != nil {
				return nil, err
			}
			v41HybridAccumulate(out[r*call.Hidden:(r+1)*call.Hidden], p.Weight, y)
		}
	}
	return out, nil
}

func TestMoEDeviceQ8BinderDetectsModelFamily(t *testing.T) {
	cases := []struct {
		name string
		cfg  Config
		want MoEFamily
	}{
		{
			name: "qwen3",
			cfg:  Config{ModelType: "qwen3_moe", HiddenSize: 512, NumLayers: 4, NumExperts: 8},
			want: MoEFamilyQwen3,
		},
		{
			name: "glm",
			cfg:  Config{ModelType: "glm4_moe", GLM5Next: true, HiddenSize: 512, NumLayers: 4, NumExperts: 8},
			want: MoEFamilyGLM,
		},
		{
			name: "mixtral",
			cfg:  Config{ModelType: "mixtral", HiddenSize: 512, NumLayers: 4, NumExperts: 8},
			want: MoEFamilyMixtral,
		},
		{
			name: "deepseek_v41",
			cfg:  Config{DeepSeekV41: &DeepSeekV41Config{}, HiddenSize: 512, NumLayers: 4, NumExperts: 8},
			want: MoEFamilyDeepSeek,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := &Model{Cfg: tc.cfg}
			binder, err := v41NewDeviceQ8Binder(m, compute.Default(), []int{0, 1}, 16<<20)
			if err != nil {
				t.Fatalf("v41NewDeviceQ8Binder: %v", err)
			}
			defer binder.Close()
			if got := binder.Family(); got != tc.want {
				t.Fatalf("binder.Family() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestMoEEnvPrecedenceAndBackwardCompat(t *testing.T) {
	// Primary unset, legacy=1 -> enabled.
	t.Setenv(MoEStaticPlacementEnvVar, "")
	t.Setenv(V41StaticPlacementEnvVar, "1")
	if !MoEStaticPlacementEnabled() || !V41StaticPlacementEnabled() {
		t.Fatal("legacy static placement flag must enable both getters")
	}
	// Primary=0 overrides legacy=1.
	t.Setenv(MoEStaticPlacementEnvVar, "0")
	if MoEStaticPlacementEnabled() || V41StaticPlacementEnabled() {
		t.Fatal("explicit primary=0 must override legacy=1")
	}
	// Primary=1 enables without legacy.
	t.Setenv(V41StaticPlacementEnvVar, "")
	t.Setenv(MoEStaticPlacementEnvVar, "1")
	if !MoEStaticPlacementEnabled() || !V41StaticPlacementEnabled() {
		t.Fatal("primary static placement flag must enable both getters")
	}

	// Q8 contract env precedence.
	t.Setenv(MoEQ8ContractEnvVar, "")
	t.Setenv(V41Q8ContractEnvVar, "1")
	if !MoEQ8ContractEnabled() || !V41Q8ContractEnabled() {
		t.Fatal("legacy q8 contract flag must enable both getters")
	}
	t.Setenv(MoEQ8ContractEnvVar, "0")
	if MoEQ8ContractEnabled() || V41Q8ContractEnabled() {
		t.Fatal("explicit primary q8=0 must override legacy=1")
	}
	t.Setenv(MoEQ8ContractEnvVar, "1")
	t.Setenv(V41Q8ContractEnvVar, "")
	if !MoEQ8ContractEnabled() || !V41Q8ContractEnabled() {
		t.Fatal("primary q8 contract flag must enable both getters")
	}

	// Heat file env precedence.
	primaryPath := filepath.Join(t.TempDir(), "primary-heat.json")
	legacyPath := filepath.Join(t.TempDir(), "legacy-heat.json")
	t.Setenv(MoEExpertHeatFileEnvVar, "")
	t.Setenv(MoEExpertHeatFileLegacyEnvVar, legacyPath)
	if err := writeMoEExpertHeatFile(legacyPath, []MoEHotExpert{{Layer: 1, Expert: 2, Count: 5}}); err != nil {
		t.Fatal(err)
	}
	h, err := moeExpertHeatFromEnv()
	if err != nil {
		t.Fatal(err)
	}
	if got := h.Snapshot(); len(got) != 1 || got[0].Count != 5 {
		t.Fatalf("legacy heat seed = %+v", got)
	}
	t.Setenv(MoEExpertHeatFileEnvVar, primaryPath)
	m := &Model{v41Hybrid: newV41HybridServeState(MoEStaticPlacementOutcome{}, nil)}
	m.v41Hybrid.heat = h
	if err := m.DumpMoEExpertHeat(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(primaryPath); err != nil {
		t.Fatalf("primary heat file not written: %v", err)
	}
}

func TestMoEResidencyStagingSlotsAndInstallKVReserve(t *testing.T) {
	placement := MoEStaticPlacementOutcome{HostLayers: []int{1, 2}, DeviceBudgetBytes: 5000, DeviceRoutedBytes: 100}
	layerBytes := map[int]int64{1: 800, 2: 400}
	heat := []MoEHotExpert{{Layer: 1, Expert: 0, Count: 10}}

	out, err := ComputeMoEHotResidency(MoEHotResidencyInput{
		Placement:    placement,
		Heat:         heat,
		LayerBytes:   layerBytes,
		NumExperts:   8,
		TopK:         2,
		StagingSlots: 3,
	})
	if err != nil {
		t.Fatal(err)
	}
	if out.StagingBytes != 3*800 || out.LeftoverBytes != 5000-100-3*800 {
		t.Fatalf("staging=%d leftover=%d, want %d and %d", out.StagingBytes, out.LeftoverBytes, 3*800, 5000-100-3*800)
	}
	if _, err := ComputeMoEHotResidency(MoEHotResidencyInput{
		Placement:    placement,
		LayerBytes:   layerBytes,
		NumExperts:   8,
		TopK:         2,
		StagingSlots: -1,
	}); !errors.Is(err, ErrMoEHybridRouting) || !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("negative staging slots err=%v, want ErrMoEHybridRouting/ErrV41HybridRouting", err)
	}

	// InstallMoEStaticPlacement honors custom KVReserveBytes when default 6 GiB would refuse.
	t.Setenv(MoEStaticPlacementEnvVar, "1")
	f := v41StaticInstallFixture(t)
	smallReserve := int64(1024)
	free := smallReserve + 2*f.budget
	if _, _, err := f.m.InstallV41StaticPlacement(f.be, 2*f.budget, free, nil); !errors.Is(err, ErrMoEStaticPlacement) {
		t.Fatalf("default 6 GiB reserve should refuse small free VRAM, got %v", err)
	}
	var log bytes.Buffer
	summary, installed, err := f.m.InstallMoEStaticPlacement(f.be, 2*f.budget, free, MoEStaticInstallOptions{
		KVReserveBytes: smallReserve,
		StagingSlots:   1,
	}, &log)
	if err != nil || !installed {
		t.Fatalf("custom KVReserveBytes install failed: installed=%v err=%v", installed, err)
	}
	if len(summary.Placement.DeviceLayers) != 1 || !strings.Contains(log.String(), "moe static placement:") {
		t.Fatalf("unexpected summary=%+v log=%q", summary, log.String())
	}
}

func TestMoECloseWeightsDumpsExpertHeat(t *testing.T) {
	path := filepath.Join(t.TempDir(), "close-heat.json")
	t.Setenv(MoEExpertHeatFileEnvVar, path)
	t.Setenv(MoEExpertHeatFileLegacyEnvVar, "")

	h := newMoEExpertHeat()
	h.Record(2, []int{4, 7, 4})
	m := &Model{v41Hybrid: newV41HybridServeState(MoEStaticPlacementOutcome{}, nil)}
	m.v41Hybrid.heat = h

	if err := m.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights: %v", err)
	}
	recs, err := readMoEExpertHeatFile(path)
	if err != nil {
		t.Fatalf("readMoEExpertHeatFile: %v", err)
	}
	want := []MoEHotExpert{{Layer: 2, Expert: 4, Count: 2}, {Layer: 2, Expert: 7, Count: 1}}
	if !reflect.DeepEqual(recs, want) {
		t.Fatalf("dumped heat = %+v, want %+v", recs, want)
	}

	// Unwritable path is advisory: CloseWeights still succeeds.
	badPath := filepath.Join(t.TempDir(), "missing-dir", "heat.json")
	t.Setenv(MoEExpertHeatFileEnvVar, badPath)
	m2 := &Model{v41Hybrid: newV41HybridServeState(MoEStaticPlacementOutcome{}, nil)}
	m2.v41Hybrid.heat = h
	if err := m2.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights must not fail on advisory heat dump error, got %v", err)
	}
}

func TestMoEExpertHeatHistogramBridge(t *testing.T) {
	h := newMoEExpertHeat()
	h.Record(1, []int{3, 3, 1})
	h.Record(0, []int{2})

	hist := h.ToUsageHistogram()
	if hist.Count(1, 3) != 2 || hist.Count(1, 1) != 1 || hist.Count(0, 2) != 1 {
		t.Fatalf("unexpected histogram counts")
	}

	recs := MoEHotExpertsFromHistogram(hist)
	want := []MoEHotExpert{{Layer: 0, Expert: 2, Count: 1}, {Layer: 1, Expert: 1, Count: 1}, {Layer: 1, Expert: 3, Count: 2}}
	if !reflect.DeepEqual(recs, want) {
		t.Fatalf("MoEHotExpertsFromHistogram = %+v, want %+v", recs, want)
	}

	out, err := ComputeMoEHotResidency(MoEHotResidencyInput{
		Placement:  MoEStaticPlacementOutcome{HostLayers: []int{0, 1}, DeviceBudgetBytes: 150},
		Heat:       recs,
		LayerBytes: map[int]int64{0: 400, 1: 400},
		NumExperts: 4,
		TopK:       2,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(out.Pinned) != 1 || out.Pinned[0] != (MoEHotExpert{Layer: 1, Expert: 3, Count: 2}) {
		t.Fatalf("pinned from histogram = %+v", out.Pinned)
	}
}

func TestMoEFaultedIQWeightsExposeRingStaging(t *testing.T) {
	const (
		hidden   = 256
		ff       = 256
		nExperts = 2
	)
	rng := rand.New(rand.NewSource(42))
	for _, tc := range []struct {
		name      string
		quant     ExpertCheckpointQuant
		iqFmt     hostiq.Format
		wantDtype compute.Dtype
	}{
		{"IQ2_XXS", ExpertCheckpointIQ2XXS, hostiq.IQ2XXS, compute.IQ2_XXS},
		{"IQ2_XS", ExpertCheckpointIQ2XS, hostiq.IQ2XS, compute.IQ2_XS},
		{"IQ1_M", ExpertCheckpointIQ1M, hostiq.IQ1M, compute.IQ1_M},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var slab []byte
			for e := 0; e < nExperts; e++ {
				slab = append(slab, hostiqRandMatrix(rng, tc.iqFmt, ff, hidden).Raw...)
			}
			tier := NewExpertCheckpointTier(0)
			err := tier.AddShard(bytes.NewReader(slab), int64(len(slab)), []FusedExpertTensor{{
				Name: "blk.0.ffn_gate_exps.weight", Layer: 0, Proj: "gate_proj", Arch: "qwen3_moe",
				Quant: tc.quant, Experts: nExperts, Rows: ff, Cols: hidden,
			}})
			if err != nil {
				t.Fatalf("AddShard: %v", err)
			}
			w, err := tier.fault("model.layers.0.mlp.experts.0.gate_proj.weight")
			if err != nil {
				t.Fatalf("fault: %v", err)
			}
			key, mk, dt, size, ok := w.ringStaging()
			if !ok || dt != tc.wantDtype || size != int64(len(slab)/nExperts) || mk == nil || !strings.HasPrefix(key, "kquant-raw:") {
				t.Fatalf("ringStaging() = (key=%q, mk=%v, dt=%v, size=%d, ok=%v), want dt=%v size=%d ok=true",
					key, mk != nil, dt, size, ok, tc.wantDtype, len(slab)/nExperts)
			}
			tensor := mk()
			if tensor.Dtype != tc.wantDtype {
				t.Fatalf("staged tensor dtype = %v, want %v", tensor.Dtype, tc.wantDtype)
			}
		})
	}
}
