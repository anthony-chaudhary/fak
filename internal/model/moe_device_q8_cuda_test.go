//go:build cuda && cgo

package model

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// fak-test:justify why=contract when=changed:internal/model/**,internal/compute/**
// fak-test:runtime slow est=15s lane=cuda

func requireCUDABackendForMoE(t *testing.T) compute.Backend {
	t.Helper()
	be, ok := compute.Lookup("cuda")
	if !ok {
		if os.Getenv("FAK_CUDA_EXPERT_REQUIRED") == "1" || os.Getenv("FAK_CUDA_REQUIRE_DEVICE") == "1" {
			t.Fatal("cuda backend not registered while FAK_CUDA_EXPERT_REQUIRED/FAK_CUDA_REQUIRE_DEVICE=1")
		}
		t.Skip("cuda backend not registered")
	}
	return be
}

func hostiqFormatForCheckpointQuant(t *testing.T, q ExpertCheckpointQuant) hostiq.Format {
	t.Helper()
	switch q {
	case ExpertCheckpointIQ2XXS:
		return hostiq.IQ2XXS
	case ExpertCheckpointIQ2XS:
		return hostiq.IQ2XS
	case ExpertCheckpointIQ1M:
		return hostiq.IQ1M
	default:
		t.Fatalf("unsupported checkpoint quant %v for CUDA Q8 test", q)
		return 0
	}
}

func buildMoECUDACheckpointModel(t *testing.T, arch string, deepSeekV41 bool, quant ExpertCheckpointQuant, seed int64) (*Model, int64, int64) {
	t.Helper()
	const (
		hidden   = 256
		ff       = 256
		nExperts = 4
		topK     = 2
		nLayers  = 2
	)
	cfg := Config{
		ModelType:           arch,
		HiddenSize:          hidden,
		IntermediateSize:    ff,
		MoEIntermediateSize: ff,
		NumLayers:           nLayers,
		NumExperts:          nExperts,
		NumExpertsPerTok:    topK,
		SwigluLimit:         7.0,
	}
	if deepSeekV41 {
		cfg.DeepSeekV41 = &DeepSeekV41Config{}
	}

	rng := rand.New(rand.NewSource(seed))
	iqFmt := hostiqFormatForCheckpointQuant(t, quant)
	tier := NewExpertCheckpointTier(0)

	var totalBytes, layer0Bytes int64
	for layer := 0; layer < nLayers; layer++ {
		for _, proj := range []string{"gate_proj", "up_proj", "down_proj"} {
			var slab []byte
			for e := 0; e < nExperts; e++ {
				mt := hostiqRandMatrix(rng, iqFmt, ff, hidden)
				slab = append(slab, mt.Raw...)
			}
			r := bytes.NewReader(slab)
			fused := FusedExpertTensor{
				Name:    fmt.Sprintf("blk.%d.ffn_%s_exps.weight", layer, strings.TrimSuffix(proj, "_proj")),
				Layer:   layer,
				Proj:    proj,
				Arch:    arch,
				Quant:   quant,
				Experts: nExperts,
				Rows:    ff,
				Cols:    hidden,
			}
			if err := tier.AddShard(r, int64(len(slab)), []FusedExpertTensor{fused}); err != nil {
				t.Fatalf("AddShard(layer=%d proj=%s): %v", layer, proj, err)
			}
			totalBytes += int64(len(slab))
			if layer == 0 {
				layer0Bytes += int64(len(slab))
			}
		}
	}
	if err := tier.SetDeviceRingBudget(totalBytes); err != nil {
		t.Fatalf("SetDeviceRingBudget: %v", err)
	}
	m := &Model{Cfg: cfg}
	m.SetExpertCheckpoint(tier)
	return m, totalBytes, layer0Bytes
}

func assertMoECUDAOutputClose(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s output len=%d, want %d", label, len(got), len(want))
	}
	var maxAbs, sumAbs float64
	var nonZero int
	for i := range want {
		gf, wf := float64(got[i]), float64(want[i])
		if math.IsNaN(gf) || math.IsInf(gf, 0) || math.IsNaN(wf) || math.IsInf(wf, 0) {
			t.Fatalf("%s non-finite element[%d]: got=%v want=%v", label, i, got[i], want[i])
		}
		if got[i] != 0 {
			nonZero++
		}
		diff := math.Abs(gf - wf)
		sumAbs += diff
		if diff > maxAbs {
			maxAbs = diff
		}
		tol := 1e-4 + 1e-5*math.Abs(wf)
		if diff > tol {
			t.Fatalf("%s[%d]=%g want %g (absDiff=%g > tol=%g)", label, i, got[i], want[i], diff, tol)
		}
	}
	if nonZero == 0 {
		t.Fatalf("%s produced all-zero vector; expected non-trivial CUDA output", label)
	}
	t.Logf("%s CUDA/CPU parity: len=%d nonZero=%d maxAbsDiff=%.6g meanAbsDiff=%.6g", label, len(got), nonZero, maxAbs, sumAbs/float64(len(got)))
}

func TestCUDAMoEDeviceQ8StaticPlacementAndHotSplit(t *testing.T) {
	be := requireCUDABackendForMoE(t)

	cases := []struct {
		name        string
		arch        string
		deepSeekV41 bool
		quant       ExpertCheckpointQuant
		wantFamily  MoEFamily
		wantStem    string
	}{
		{
			name:       "qwen3_moe_IQ2_XXS",
			arch:       "qwen3_moe",
			quant:      ExpertCheckpointIQ2XXS,
			wantFamily: MoEFamilyQwen3,
			wantStem:   "model.layers.0.mlp.experts.0.gate_proj.weight",
		},
		{
			name:       "qwen3_moe_IQ2_XS",
			arch:       "qwen3_moe",
			quant:      ExpertCheckpointIQ2XS,
			wantFamily: MoEFamilyQwen3,
			wantStem:   "model.layers.0.mlp.experts.0.gate_proj.weight",
		},
		{
			name:       "qwen3_moe_IQ1_M",
			arch:       "qwen3_moe",
			quant:      ExpertCheckpointIQ1M,
			wantFamily: MoEFamilyQwen3,
			wantStem:   "model.layers.0.mlp.experts.0.gate_proj.weight",
		},
		{
			name:        "deepseek41_IQ2_XXS",
			arch:        "deepseek41",
			deepSeekV41: true,
			quant:       ExpertCheckpointIQ2XXS,
			wantFamily:  MoEFamilyDeepSeek,
			wantStem:    "model.layers.0.ffn.experts.0.w1.weight",
		},
	}

	const hidden = 256
	ffnX := make([]float32, hidden)
	for i := range ffnX {
		ffnX[i] = float32((i%17)-8) * 0.03125
	}

	for ci, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			heatFile := filepath.Join(t.TempDir(), "heat.json")
			t.Setenv(MoEStaticPlacementEnvVar, "1")
			t.Setenv(MoEQ8ContractEnvVar, "1")
			t.Setenv(MoEExpertHeatFileEnvVar, heatFile)
			t.Setenv(MoEExpertHeatFileLegacyEnvVar, "")

			m, totalBytes, layer0Bytes := buildMoECUDACheckpointModel(t, tc.arch, tc.deepSeekV41, tc.quant, 7001+int64(ci))
			if names := m.moeExpertProjectionNames(0, 0); names[0] != tc.wantStem {
				t.Fatalf("moeExpertProjectionNames(0,0)[0] = %q, want %q", names[0], tc.wantStem)
			}

			opts := MoEStaticInstallOptions{KVReserveBytes: 1 << 20}
			freeVRAM := opts.KVReserveBytes + layer0Bytes + 1024
			var logBuf bytes.Buffer
			summary, installed, err := m.InstallMoEStaticPlacement(be, totalBytes, freeVRAM, opts, &logBuf)
			if err != nil {
				t.Fatalf("InstallMoEStaticPlacement: %v", err)
			}
			if !installed {
				t.Fatal("InstallMoEStaticPlacement returned installed=false")
			}
			if len(summary.Placement.DeviceLayers) != 1 || summary.Placement.DeviceLayers[0] != 0 ||
				len(summary.Placement.HostLayers) != 1 || summary.Placement.HostLayers[0] != 1 {
				t.Fatalf("unexpected placement: device=%v host=%v", summary.Placement.DeviceLayers, summary.Placement.HostLayers)
			}
			if m.v41Hybrid == nil || m.v41Hybrid.device == nil || m.v41Hybrid.stager == nil {
				t.Fatalf("hybrid device dispatcher/stager not bound: state=%v", m.v41Hybrid != nil)
			}
			if m.v41Hybrid.binder == nil || m.v41Hybrid.binder.Family() != tc.wantFamily {
				t.Fatalf("binder family=%v, want %v", m.v41Hybrid.binder, tc.wantFamily)
			}

			// 1. Device-placed layer 0 on real CUDA kernel vs hostiq CPU oracle.
			devPicks := []routePick{{expert: 1, weight: 0.625}, {expert: 3, weight: 0.375}}
			devHP := []v41HybridPick{{Expert: 1, Weight: 0.625}, {Expert: 3, Weight: 0.375}}
			devBefore := v41HybridCounter(v41HybridVarDeviceQ8)
			gotDev, handled, err := m.v41HybridDeviceRouted(0, ffnX, devPicks)
			if err != nil || !handled {
				t.Fatalf("v41HybridDeviceRouted(layer=0): handled=%v err=%v", handled, err)
			}
			if v41HybridCounter(v41HybridVarDeviceQ8)-devBefore != 1 {
				t.Fatalf("device_q8_calls did not increment")
			}
			wantDevCPU, err := V41HybridHostLayerRouted(m.v41Hybrid.kernel, 0, devHP, ffnX, hidden)
			if err != nil {
				t.Fatalf("CPU oracle layer 0: %v", err)
			}
			assertMoECUDAOutputClose(t, tc.name+"/device_layer0", gotDev, wantDevCPU)

			// 2. Host-placed layer 1 split: hot expert 0 on CUDA GPU + cold expert 2 on hostiq CPU.
			sh := m.SharedExpertRingFor(be)
			if sh == nil {
				t.Fatal("missing shared expert ring after static install")
			}
			if _, err := v41StaticPinDeviceLayers(sh.ring, m.expertCheckpoint, MoEStaticPlacementOutcome{DeviceLayers: []int{1}}); err != nil {
				t.Fatalf("pin layer 1 for hot-expert CUDA split: %v", err)
			}
			hotStage, err := v41NewDeviceQ8Stager(m, be, sh.ring, []int{1})
			if err != nil {
				t.Fatalf("v41NewDeviceQ8Stager(layer=1): %v", err)
			}
			m.v41Hybrid.hot = newMoEHotResidentSet([]MoEHotExpert{{Layer: 1, Expert: 0, Count: 10}})
			m.bindMoEHotDevice(v41NewDeviceQ8Dispatcher(hotStage))

			hotDevBefore := v41HybridCounter(v41HybridVarHotDevice)
			hotHostBefore := v41HybridCounter(v41HybridVarHostPicks)
			splitPicks := []routePick{{expert: 0, weight: 0.7}, {expert: 2, weight: 0.3}}
			splitHP := []v41HybridPick{{Expert: 0, Weight: 0.7}, {Expert: 2, Weight: 0.3}}
			gotSplit, handled, err := m.v41HybridHostRouted(1, ffnX, splitPicks)
			if err != nil || !handled {
				hotStage.release()
				t.Fatalf("v41HybridHostRouted(layer=1): handled=%v err=%v", handled, err)
			}
			if got := v41HybridCounter(v41HybridVarHotDevice) - hotDevBefore; got != 1 {
				hotStage.release()
				t.Fatalf("hot_device_picks delta=%d, want 1", got)
			}
			if got := v41HybridCounter(v41HybridVarHostPicks) - hotHostBefore; got != 1 {
				hotStage.release()
				t.Fatalf("hot_split_host_picks delta=%d, want 1", got)
			}
			wantSplitCPU, err := V41HybridHostLayerRouted(m.v41Hybrid.kernel, 1, splitHP, ffnX, hidden)
			if err != nil {
				hotStage.release()
				t.Fatalf("CPU oracle layer 1: %v", err)
			}
			assertMoECUDAOutputClose(t, tc.name+"/hot_split_layer1", gotSplit, wantSplitCPU)

			// Clean up stager before CloseWeights releases the shared ring.
			m.bindMoEHotDevice(nil)
			hotStage.release()
			if err := m.CloseWeights(); err != nil {
				t.Fatalf("CloseWeights: %v", err)
			}
			recs, err := readMoEExpertHeatFile(heatFile)
			if err != nil || len(recs) != 4 {
				t.Fatalf("heat file records=%+v err=%v, want 4 recorded picks across layers 0 and 1", recs, err)
			}
		})
	}
}
