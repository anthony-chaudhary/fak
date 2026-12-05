//go:build darwin && arm64 && cgo

package model

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

func denseDecodeGraphTestCfg() Config {
	return Config{
		HiddenSize: 256, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
		IntermediateSize: 256, VocabSize: 64, RMSNormEps: 1e-6, RopeTheta: 10000.0,
		AttentionBias: true, EOSTokenID: -1,
	}
}

type denseDecodeGraphVariant struct {
	name        string
	q6          bool
	q8, allBias bool
}

func newDenseDecodeGraphTestModel(t *testing.T, cfg Config, v denseDecodeGraphVariant) *Model {
	t.Helper()
	extra := map[string][]int{}
	for l := 0; l < cfg.NumLayers; l++ {
		extra[layerName(l, "self_attn.q_proj.bias")] = []int{cfg.NumHeads * cfg.HeadDim}
		extra[layerName(l, "self_attn.k_proj.bias")] = []int{cfg.NumKVHeads * cfg.HeadDim}
		extra[layerName(l, "self_attn.v_proj.bias")] = []int{cfg.NumKVHeads * cfg.HeadDim}
		if v.allBias {
			extra[layerName(l, "self_attn.o_proj.bias")] = []int{cfg.HiddenSize}
			extra[layerName(l, "mlp.gate_proj.bias")] = []int{cfg.IntermediateSize}
			extra[layerName(l, "mlp.up_proj.bias")] = []int{cfg.IntermediateSize}
			extra[layerName(l, "mlp.down_proj.bias")] = []int{cfg.HiddenSize}
		}
	}
	m := newSyntheticExtra(cfg, extra)
	if v.allBias {
		for l := 0; l < cfg.NumLayers; l++ {
			for _, suffix := range []string{"self_attn.o_proj.bias", "mlp.gate_proj.bias", "mlp.up_proj.bias", "mlp.down_proj.bias"} {
				meta := m.manifest[layerName(l, suffix)]
				for off := meta.Offset; off < meta.Offset+meta.Nbytes; off += 4 {
					x := math.Float32frombits(binary.LittleEndian.Uint32(m.raw[off:]))
					binary.LittleEndian.PutUint32(m.raw[off:], math.Float32bits(20*x))
				}
			}
		}
	}
	qw, kvw := cfg.NumHeads*cfg.HeadDim, cfg.NumKVHeads*cfg.HeadDim
	var projs [][2]any
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		projs = append(projs,
			[2]any{p + "self_attn.q_proj.weight", qw},
			[2]any{p + "self_attn.o_proj.weight", cfg.HiddenSize},
			[2]any{p + "mlp.gate_proj.weight", cfg.IntermediateSize},
			[2]any{p + "mlp.up_proj.weight", cfg.IntermediateSize},
		)
		if !v.q8 {
			projs = append(projs, [2]any{p + "self_attn.k_proj.weight", kvw})
		}
		if !v.q6 {
			projs = append(projs,
				[2]any{p + "self_attn.v_proj.weight", kvw},
				[2]any{p + "mlp.down_proj.weight", cfg.HiddenSize},
			)
		}
	}
	fillQ4KW(t, m, projs, 4242)
	if m.kqw == nil {
		m.kqw = map[string]*kQuantTensor{}
	}
	if v.q6 {
		for l := 0; l < cfg.NumLayers; l++ {
			m.kqw[layerName(l, "self_attn.v_proj.weight")] = denseTestQ6K(kvw, cfg.HiddenSize, int64(5100+l))
			m.kqw[layerName(l, "mlp.down_proj.weight")] = denseTestQ6K(cfg.HiddenSize, cfg.IntermediateSize, int64(5200+l))
		}
		m.kqw["lm_head.weight"] = denseTestQ6K(cfg.VocabSize, cfg.HiddenSize, 5300)
	} else if !v.q8 {
		m.q4kw["lm_head.weight"] = randomQ4KTensor(cfg.VocabSize, cfg.HiddenSize, 5301)
	}
	if v.q8 {
		if m.q8w == nil {
			m.q8w = map[string]*q8Tensor{}
		}
		for l := 0; l < cfg.NumLayers; l++ {
			name := layerName(l, "self_attn.k_proj.weight")
			m.q8w[name] = quantizeQ8(m.tensor(name), kvw, cfg.HiddenSize)
		}
		m.q8w["lm_head.weight"] = quantizeQ8(m.tensor("model.embed_tokens.weight"), cfg.VocabSize, cfg.HiddenSize)
	}
	return m
}

func denseTestQ6K(out, in int, seed int64) *kQuantTensor {
	qt := randomQ6KTensor(out, in, seed)
	for b := 0; b < len(qt.raw)/q6kBlockBytes; b++ {
		hi := b*q6kBlockBytes + q6kBlockBytes - 1
		qt.raw[hi] = 0x10 | (qt.raw[hi] & 0x03)
	}
	return qt
}

func newDenseDecodeGraphSession(t *testing.T, cfg Config, v denseDecodeGraphVariant, metal bool) *Session {
	t.Helper()
	s := newDenseDecodeGraphTestModel(t, cfg, v).NewSession()
	s.Q4K = true
	s.MetalQ4K = metal
	t.Cleanup(s.Close)
	return s
}

func denseDecodeGraphPrompt(cfg Config, n int) []int {
	prompt := make([]int, n)
	for i := range prompt {
		prompt[i] = (i*7 + 3) % cfg.VocabSize
	}
	return prompt
}

func requireDenseDecodeParity(t *testing.T, label string, cpu, gpu []float32) {
	t.Helper()
	if cos, maxRel := cosineAndMaxRel(cpu, gpu); cos < 0.999 {
		t.Fatalf("%s: logits cosine %.6f (maxRel %.3g) below 0.999", label, cos, maxRel)
	}
	if a, b := argmaxF(cpu), argmaxF(gpu); a != b {
		t.Fatalf("%s: argmax cpu=%d gpu=%d", label, a, b)
	}
}

func requireDenseDecodeKVClose(t *testing.T, label string, cpu, gpu *KVCache) {
	t.Helper()
	if cpu.Len() != gpu.Len() {
		t.Fatalf("%s: cache Len cpu=%d gpu=%d", label, cpu.Len(), gpu.Len())
	}
	for l := range cpu.K {
		for _, side := range []struct {
			name     string
			cpu, gpu []float32
		}{{"Kraw", cpu.Kraw[l], gpu.Kraw[l]}, {"K", cpu.K[l], gpu.K[l]}, {"V", cpu.V[l], gpu.V[l]}} {
			if len(side.cpu) != len(side.gpu) {
				t.Fatalf("%s: layer %d %s len cpu=%d gpu=%d", label, l, side.name, len(side.cpu), len(side.gpu))
			}
			if cos, maxRel := cosineAndMaxRel(side.cpu, side.gpu); cos < 0.9999 {
				t.Fatalf("%s: layer %d %s cosine %.6f maxRel %.3g", label, l, side.name, cos, maxRel)
			}
		}
	}
}

// fak-test:runtime slow est=10s
func TestMetalDenseQ4KDecodeGraphMatchesCPU(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })
	cfg := denseDecodeGraphTestCfg()
	for _, v := range []denseDecodeGraphVariant{{name: "q4k"}, {name: "q4k_m_q6k_mix", q6: true},
		{name: "q8_head_q8_kproj_all_bias", q8: true, allBias: true}} {
		t.Run(v.name, func(t *testing.T) {
			cpu := newDenseDecodeGraphSession(t, cfg, v, false)
			gpu := newDenseDecodeGraphSession(t, cfg, v, true)
			prompt := denseDecodeGraphPrompt(cfg, 16)
			cpuLg, gpuLg := cpu.Prefill(prompt), gpu.Prefill(prompt)
			requireDenseDecodeParity(t, "prefill", cpuLg, gpuLg)
			var cpuSeq, gpuSeq []int
			for step := 0; step < 10; step++ {
				cpuNext, gpuNext := argmaxF(cpuLg), argmaxF(gpuLg)
				cpuSeq, gpuSeq = append(cpuSeq, cpuNext), append(gpuSeq, gpuNext)
				gpu.ResetMetalCommandBuffers()
				cpuLg, gpuLg = cpu.Step(cpuNext), gpu.Step(gpuNext)
				if cbs := gpu.MetalCommandBuffers(); cbs > 2 {
					t.Fatalf("step %d committed %d Metal command buffers, want <= 2 (receipt %+v)", step, cbs, gpu.DenseQ4KDecodeGraphReceipt())
				}
				r := gpu.DenseQ4KDecodeGraphReceipt()
				if !r.Accepted || r.CommandBuffers != 1 || r.HostReadbackBytes == 0 {
					t.Fatalf("step %d: dense decode graph receipt %+v", step, r)
				}
				requireDenseDecodeParity(t, "step", cpuLg, gpuLg)
			}
			for i := range cpuSeq {
				if cpuSeq[i] != gpuSeq[i] {
					t.Fatalf("greedy token %d differs: cpu=%v gpu=%v", i, cpuSeq, gpuSeq)
				}
			}
			requireDenseDecodeKVClose(t, "after decode", cpu.Cache, gpu.Cache)
			r := gpu.DenseQ4KDecodeGraphReceipt()
			if r.AcceptedTokens < 10 || r.GraphFallbacks != 0 {
				t.Fatalf("receipt after decode %+v", r)
			}
			if r.DeviceKVSeedBytes != 0 {
				t.Fatalf("steady-state decode re-uploaded %d KV bytes", r.DeviceKVSeedBytes)
			}
			t.Logf("%s: greedy %v, receipt encoders=%d gpu_ms=%.3f up=%dB down=%dB reseeds=%d",
				v.name, gpuSeq, r.Encoders, r.GPUMilliseconds, r.HostUploadBytes, r.HostReadbackBytes, r.DeviceKVReseeds)
		})
	}
}

// fak-test:runtime integration est=1s lane=default
func TestMetalDenseQ4KDecodeGraphKillSwitch(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	cfg := denseDecodeGraphTestCfg()
	s := newDenseDecodeGraphSession(t, cfg, denseDecodeGraphVariant{name: "q4k"}, true)
	lg := s.Prefill(denseDecodeGraphPrompt(cfg, 8))
	t.Setenv("FAK_DENSE_Q4K_DECODE_GRAPH", "0")
	s.ResetMetalCommandBuffers()
	s.Step(argmaxF(lg))
	if cbs := s.MetalCommandBuffers(); cbs <= 2 {
		t.Fatalf("kill switch: %d command buffers, want the per-op path (> 2)", cbs)
	}
	if r := s.DenseQ4KDecodeGraphReceipt(); r.Accepted || r.DeclineReason != denseDeclineDisabled {
		t.Fatalf("kill switch receipt %+v", r)
	}
}

// fak-test:runtime slow est=15s
func TestMetalDenseQ4KDecodeGraphFailOpenAndCoherence(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })
	cfg := denseDecodeGraphTestCfg()
	cfg.MaxPositionEmbeddings = 64
	v := denseDecodeGraphVariant{name: "q4k"}
	cpu := newDenseDecodeGraphSession(t, cfg, v, false)
	gpu := newDenseDecodeGraphSession(t, cfg, v, true)
	prompt := denseDecodeGraphPrompt(cfg, 16)
	cpuLg, gpuLg := cpu.Prefill(prompt), gpu.Prefill(prompt)
	step := func(label string, id int) {
		t.Helper()
		cpuLg, gpuLg = cpu.Step(id), gpu.Step(id)
		requireDenseDecodeParity(t, label, cpuLg, gpuLg)
	}
	step("warm", argmaxF(cpuLg))
	if r := gpu.DenseQ4KDecodeGraphReceipt(); !r.Accepted || r.DeviceKVReseeds != 1 {
		t.Fatalf("warm receipt %+v", r)
	}

	gpu.denseDecodeState().injectPostSubmitFailure = true
	before := gpu.Cache.Len()
	step("injected", argmaxF(cpuLg))
	if got := gpu.Cache.Len(); got != before+1 {
		t.Fatalf("injected failure: cache Len %d, want %d (exactly one append)", got, before+1)
	}
	r := gpu.DenseQ4KDecodeGraphReceipt()
	if r.Accepted || r.DeclineReason != denseDeclineGraph || r.GraphFallbacks != 1 {
		t.Fatalf("injected failure receipt %+v", r)
	}
	requireDenseDecodeKVClose(t, "after injected failure", cpu.Cache, gpu.Cache)
	step("after injected", argmaxF(cpuLg))
	if r := gpu.DenseQ4KDecodeGraphReceipt(); !r.Accepted || r.DeviceKVReseeds != 2 {
		t.Fatalf("post-failure reseed receipt %+v", r)
	}

	cpu.Cache.Evict(2, 3)
	gpu.Cache.Evict(2, 3)
	step("after evict", argmaxF(cpuLg))
	if r := gpu.DenseQ4KDecodeGraphReceipt(); !r.Accepted || r.DeviceKVReseeds != 3 {
		t.Fatalf("evict reseed receipt %+v", r)
	}
	requireDenseDecodeKVClose(t, "after evict", cpu.Cache, gpu.Cache)

	for _, c := range []*KVCache{cpu.Cache, gpu.Cache} {
		blob, err := c.SerializeSpan(1, 2)
		if err != nil {
			t.Fatal(err)
		}
		c.Evict(1, 2)
		if _, err := c.RestoreSpan(blob); err != nil {
			t.Fatal(err)
		}
	}
	step("after restore", argmaxF(cpuLg))
	if r := gpu.DenseQ4KDecodeGraphReceipt(); !r.Accepted || r.DeviceKVReseeds != 4 {
		t.Fatalf("restore reseed receipt %+v", r)
	}
	requireDenseDecodeKVClose(t, "after restore", cpu.Cache, gpu.Cache)

	cpu.RollbackSpeculative(3)
	gpu.RollbackSpeculative(3)
	step("after rollback", (argmaxF(cpuLg)+1)%cfg.VocabSize)
	if r := gpu.DenseQ4KDecodeGraphReceipt(); !r.Accepted || r.DeviceKVReseeds != 5 || r.DeviceKVSeedBytes == 0 {
		t.Fatalf("rollback reseed receipt %+v", r)
	}
	requireDenseDecodeKVClose(t, "after rollback", cpu.Cache, gpu.Cache)

	startCap := gpu.DenseQ4KDecodeGraphReceipt().DeviceKVCapacity
	for gpu.Cache.Len() <= startCap {
		step("long", argmaxF(cpuLg))
		if r := gpu.DenseQ4KDecodeGraphReceipt(); !r.Accepted {
			t.Fatalf("long decode declined at Len=%d: %+v", gpu.Cache.Len(), r)
		}
	}
	r = gpu.DenseQ4KDecodeGraphReceipt()
	if startCap != cfg.MaxPositionEmbeddings || r.DeviceKVCapacity <= startCap || r.DeviceKVReseeds != 6 {
		t.Fatalf("capacity growth receipt %+v (start capacity %d)", r, startCap)
	}
	requireDenseDecodeKVClose(t, "after growth", cpu.Cache, gpu.Cache)

	gpu.Close()
	if st := gpu.denseDecode; st == nil || st.kv != nil {
		t.Fatal("Session.Close did not free the dense decode device KV mirror")
	}
}

// fak-test:runtime integration est=2s lane=default
func TestMetalDenseQ4KDecodeGraphKVBudgetDeclines(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	cfg := denseDecodeGraphTestCfg()
	perToken := int64(denseDecodeKVSides * cfg.NumLayers * cfg.NumKVHeads * cfg.HeadDim * 4)
	SetDenseQ4KDecodeKVBudgetBytes(8 * perToken)
	t.Cleanup(func() { SetDenseQ4KDecodeKVBudgetBytes(0) })
	s := newDenseDecodeGraphSession(t, cfg, denseDecodeGraphVariant{name: "q4k"}, true)
	lg := s.Prefill(denseDecodeGraphPrompt(cfg, 6))
	lg = s.Step(argmaxF(lg)) // need 7 <= 8 rows: admitted
	if r := s.DenseQ4KDecodeGraphReceipt(); !r.Accepted || r.DeviceKVCapacity != 8 {
		t.Fatalf("in-budget receipt %+v", r)
	}
	s.Step(argmaxF(lg)) // need 8: still fits
	s.Step(argmaxF(lg)) // need 9 > 8: declines
	if r := s.DenseQ4KDecodeGraphReceipt(); r.Accepted || r.DeclineReason != denseDeclineKVBudget {
		t.Fatalf("over-budget receipt %+v", r)
	}
	if s.Cache.Len() != 9 {
		t.Fatalf("cache Len %d after the declined token, want 9", s.Cache.Len())
	}
}

// fak-test:runtime integration est=1s lane=default
func TestMetalDenseQ4KDecodeGraphCachesNotReadyVerdict(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	cfg := denseDecodeGraphTestCfg()
	s := newDenseDecodeGraphSession(t, cfg, denseDecodeGraphVariant{name: "q4k"}, true)
	delete(s.M.q4kw, "lm_head.weight")
	lg := s.Prefill(denseDecodeGraphPrompt(cfg, 6))
	lg = s.Step(argmaxF(lg))
	st := s.denseDecode
	if r := s.DenseQ4KDecodeGraphReceipt(); r.Accepted || r.DeclineReason != denseDeclineHead {
		t.Fatalf("f32-head receipt %+v", r)
	}
	if st == nil || st.notReadyModel != s.M || st.notReadyReason != denseDeclineHead || st.readyModel != nil {
		t.Fatalf("not-ready verdict not cached: %+v", st)
	}
	st.notReadyReason = denseDeclineTensors
	s.Step(argmaxF(lg))
	if r := s.DenseQ4KDecodeGraphReceipt(); r.DeclineReason != denseDeclineTensors || r.DeclineCounts[denseDeclineHead] != 1 {
		t.Fatalf("second token re-scanned the model: receipt %+v", r)
	}
}
