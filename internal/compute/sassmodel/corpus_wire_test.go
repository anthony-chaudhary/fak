package sassmodel

import (
	"errors"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/sasscorpus"
)

func TestSM120CalibratedPipeLatencies(t *testing.T) {
	for _, arch := range []string{"sm_120", "sm_120f"} {
		p, err := LookupArchProfile(arch)
		if err != nil {
			t.Fatalf("LookupArchProfile(%s): %v", arch, err)
		}
		wantPipes := map[PipeClass]PipeSpec{
			PipeFP32:   {Latency: 4, InitiationInterval: 2},
			PipeHFMA2:  {Latency: 4, InitiationInterval: 1},
			PipeINT32:  {Latency: 4, InitiationInterval: 2},
			PipeI2FU64: {Latency: 43, InitiationInterval: 64},
			PipeSFU:    {Latency: 18, InitiationInterval: 8},
			PipeFP64:   {Latency: 49, InitiationInterval: 74},
			PipeLDG:    {Latency: 368, InitiationInterval: 4},
			PipeLDS:    {Latency: 34, InitiationInterval: 2},
		}
		for pc, want := range wantPipes {
			got, ok := p.Pipe(pc)
			if !ok {
				t.Fatalf("%s missing pipe %s", arch, pc)
			}
			if got != want {
				t.Fatalf("%s pipe %s = %+v, want %+v", arch, pc, got, want)
			}
		}
		if p.LDGL1Latency != 62 {
			t.Fatalf("%s LDGL1Latency = %d, want 62", arch, p.LDGL1Latency)
		}
		if p.DADDLatency != 45 {
			t.Fatalf("%s DADDLatency = %d, want 45", arch, p.DADDLatency)
		}
	}
}

func TestArchProfileFromCorpusEmbedded(t *testing.T) {
	corpus, err := sasscorpus.LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded: %v", err)
	}

	p120, err := ArchProfileFromCorpus(corpus, "sm_120")
	if err != nil {
		t.Fatalf("ArchProfileFromCorpus(sm_120): %v", err)
	}
	if p120.NumSMs != 84 {
		t.Fatalf("NumSMs = %d, want 84", p120.NumSMs)
	}
	if math.Abs(p120.ClockGHz-2.64) > 0.01 {
		t.Fatalf("ClockGHz = %.3f, want 2.64", p120.ClockGHz)
	}
	if p120.PeakHBMGBps != 960.0 {
		t.Fatalf("PeakHBMGBps = %.1f, want 960.0", p120.PeakHBMGBps)
	}
	if p120.LoadWidthBWGBps[128] != 914.0 {
		t.Fatalf("LoadWidthBWGBps[128] = %.1f, want 914.0", p120.LoadWidthBWGBps[128])
	}
	if p120.LDGL1Latency != 62 || p120.DADDLatency != 45 {
		t.Fatalf("LDGL1Latency=%d DADDLatency=%d, want 62 45", p120.LDGL1Latency, p120.DADDLatency)
	}
	if spec, _ := p120.Pipe(PipeFP64); spec.Latency != 49 || spec.InitiationInterval != 74 {
		t.Fatalf("PipeFP64 = %+v, want {49 74}", spec)
	}
	if spec, _ := p120.Pipe(PipeI2FU64); spec.Latency != 43 || spec.InitiationInterval != 64 {
		t.Fatalf("PipeI2FU64 = %+v, want {43 64}", spec)
	}
	if spec, _ := p120.Pipe(PipeSFU); spec.Latency != 18 || spec.InitiationInterval != 8 {
		t.Fatalf("PipeSFU = %+v, want {18 8}", spec)
	}
	if spec, _ := p120.Pipe(PipeLDG); spec.Latency != 368 {
		t.Fatalf("PipeLDG = %+v, want latency 368", spec)
	}
	if spec, _ := p120.Pipe(PipeLDS); spec.Latency != 34 {
		t.Fatalf("PipeLDS = %+v, want latency 34", spec)
	}

	p120f, err := ArchProfileFromEmbeddedCorpus("sm_120f")
	if err != nil {
		t.Fatalf("ArchProfileFromEmbeddedCorpus(sm_120f): %v", err)
	}
	if p120f.Pipes[PipeFP64] != p120.Pipes[PipeFP64] || p120f.Pipes[PipeLDG] != p120.Pipes[PipeLDG] {
		t.Fatalf("sm_120f calibration drifted from sm_120: %+v vs %+v", p120f.Pipes, p120.Pipes)
	}

	p89Base, _ := LookupArchProfile("sm_89")
	p89Corpus, err := ArchProfileFromCorpus(corpus, "sm_89")
	if err != nil {
		t.Fatalf("ArchProfileFromCorpus(sm_89): %v", err)
	}
	if p89Corpus.Pipes[PipeLDG] != p89Base.Pipes[PipeLDG] {
		t.Fatalf("sm_89 PipeLDG was polluted by sm120 measurements: got %+v, want %+v", p89Corpus.Pipes[PipeLDG], p89Base.Pipes[PipeLDG])
	}

	if _, err := ArchProfileFromCorpus(nil, "sm_120"); !errors.Is(err, ErrNilCorpus) {
		t.Fatalf("expected ErrNilCorpus, got %v", err)
	}
	if _, err := ArchProfileFromCorpus(corpus, "sm_50"); !errors.Is(err, ErrUnsupportedArch) {
		t.Fatalf("expected ErrUnsupportedArch, got %v", err)
	}
}

func TestArchProfileFromCorpusSyntheticOverride(t *testing.T) {
	synthetic := &sasscorpus.Corpus{
		Microarch: []sasscorpus.MicroarchRecord{
			{
				ID:            "test:measured:sfu",
				RecordType:    "sm_pipe_envelope",
				ArchOrScope:   "sm_100",
				ProvenanceTag: "measured",
				StringFields:  map[string]string{"pipe": "XU_SFU"},
				NumericFields: map[string]float64{
					"latency_cycles":      19,
					"initiation_interval": 6,
				},
			},
			{
				ID:            "test:derived:sfu_ignored",
				RecordType:    "sm_pipe_envelope",
				ArchOrScope:   "sm_100",
				ProvenanceTag: "derived",
				StringFields:  map[string]string{"pipe": "XU_SFU"},
				NumericFields: map[string]float64{
					"latency_cycles":      99,
					"initiation_interval": 99,
				},
			},
			{
				ID:            "test:measured:bw",
				RecordType:    "sm_pipe_envelope",
				ArchOrScope:   "sm_100",
				ProvenanceTag: "measured",
				StringFields:  map[string]string{"pipe": "LSU_DRAM"},
				NumericFields: map[string]float64{
					"load_width_32_gbps":  2100,
					"load_width_64_gbps":  4400,
					"load_width_128_gbps": 7600,
				},
			},
		},
	}

	p, err := ArchProfileFromCorpus(synthetic, "sm_100")
	if err != nil {
		t.Fatalf("ArchProfileFromCorpus(synthetic): %v", err)
	}
	if got := p.Pipes[PipeSFU]; got.Latency != 19 || got.InitiationInterval != 6 {
		t.Fatalf("PipeSFU = %+v, want {19 6}", got)
	}
	if p.LoadWidthBWGBps[32] != 2100 || p.LoadWidthBWGBps[64] != 4400 || p.LoadWidthBWGBps[128] != 7600 {
		t.Fatalf("LoadWidthBWGBps = %+v, want 2100/4400/7600", p.LoadWidthBWGBps)
	}
}

func TestInstructionMixFromCorpusKernel(t *testing.T) {
	corpus, err := sasscorpus.LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded: %v", err)
	}

	byID := make(map[string]sasscorpus.KernelRecord, len(corpus.Kernels))
	for _, k := range corpus.Kernels {
		byID[k.ID] = k
	}

	mmq02 := byID["cuda:ptxas:02:ink2d::k_ink2d_mmq"]
	mix02 := InstructionMixFromCorpusKernel(mmq02)
	if mix02.TotalInsns != 1592 {
		t.Fatalf("mix02.TotalInsns = %d, want 1592", mix02.TotalInsns)
	}
	if mix02.WarpsPerSM != 16 {
		t.Fatalf("mix02.WarpsPerSM = %d, want 16 for 128 regs/thread", mix02.WarpsPerSM)
	}
	if mix02.CtrlDecodedCount != 1592 || mix02.TotalStallCycles <= 0 {
		t.Fatalf("mix02 ctrl/stalls = %d/%d, want 1592/>0", mix02.CtrlDecodedCount, mix02.TotalStallCycles)
	}
	if mix02.FP32 <= 0 || mix02.I2FU32 <= 0 || mix02.LDS <= 0 || mix02.HMMA <= 0 {
		t.Fatalf("mix02 missing expected opcode buckets: %+v", mix02)
	}

	mmq03 := byID["cuda:ptxas:03:ink2d::k_ink2d_mmq"]
	mix03 := InstructionMixFromCorpusKernel(mmq03)
	if mix03.LDL <= 0 || mix03.STL <= 0 {
		t.Fatalf("mix03 expected non-zero spill LDL/STL from stack_bytes=48, got %d/%d", mix03.LDL, mix03.STL)
	}

	mmq15 := byID["cuda:ptxas:15:fak_q56k_mmq::mul_mat_q"]
	mix15 := InstructionMixFromCorpusKernel(mmq15)
	if mix15.WarpsPerSM != 8 {
		t.Fatalf("mix15.WarpsPerSM = %d, want 8 for 255 regs/thread", mix15.WarpsPerSM)
	}

	iq35 := byID["cuda:ptxas:35:k_ink2_expert_iq"]
	mix35 := InstructionMixFromCorpusKernel(iq35)
	if mix35.FP64 <= 0 {
		t.Fatalf("mix35 expected FP64 > 0 from DFMA/DMUL, got %+v", mix35)
	}
}

func TestPredictFromCorpusKernelEmbedded(t *testing.T) {
	corpus, err := sasscorpus.LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded: %v", err)
	}

	predMMQ, err := PredictFromCorpusKernel(corpus, "cuda:ptxas:08:ink2d::k_ink2d_mmq", "")
	if err != nil {
		t.Fatalf("PredictFromCorpusKernel(mmq08): %v", err)
	}
	if predMMQ.Arch != "sm_120" || predMMQ.KernelName != "ink2d::k_ink2d_mmq" {
		t.Fatalf("unexpected header: arch=%q kernel=%q", predMMQ.Arch, predMMQ.KernelName)
	}
	if predMMQ.TotalCycles <= 0 || predMMQ.TotalNS <= 0 || len(predMMQ.RankedBounds) != 4 {
		t.Fatalf("invalid prediction totals: %+v", predMMQ)
	}
	if predMMQ.THBM <= 0 || predMMQ.TCompute <= 0 || predMMQ.TPipe <= 0 || predMMQ.TDep <= 0 {
		t.Fatalf("expected all 4 terms > 0 for mmq08, got HBM=%.1f COMP=%.1f PIPE=%.1f DEP=%.1f",
			predMMQ.THBM, predMMQ.TCompute, predMMQ.TPipe, predMMQ.TDep)
	}

	predMangled, err := PredictFromCorpusKernel(corpus, "_ZN5ink2d11k_ink2d_mmqILi0ELi64EEEvPKhPKfPKaPK6float2Pfiii", "sm_120f")
	if err != nil {
		t.Fatalf("PredictFromCorpusKernel(mangled): %v", err)
	}
	if math.Abs(predMangled.TotalCycles-predMMQ.TotalCycles) > 1e-6 {
		t.Fatalf("mangled lookup mismatch: %.2f vs %.2f", predMangled.TotalCycles, predMMQ.TotalCycles)
	}

	predIQ, err := PredictFromCorpusKernel(corpus, "k_ink2_expert_iq", "sm_120")
	if err != nil {
		t.Fatalf("PredictFromCorpusKernel(k_ink2_expert_iq): %v", err)
	}
	if predIQ.Dominant != BottleneckPipe || predIQ.DominantPipe != PipeFP64 {
		t.Fatalf("k_ink2_expert_iq expected PIPE/FP64 on consumer sm_120, got %s/%s (HBM=%.1f COMP=%.1f PIPE=%.1f DEP=%.1f)",
			predIQ.Dominant, predIQ.DominantPipe, predIQ.THBM, predIQ.TCompute, predIQ.TPipe, predIQ.TDep)
	}

	predSpill, err := PredictFromCorpusKernel(corpus, "cuda:ptxas:03:ink2d::k_ink2d_mmq", "sm_120")
	if err != nil {
		t.Fatalf("PredictFromCorpusKernel(mmq03): %v", err)
	}
	if predSpill.SpillInsns <= 0 {
		t.Fatalf("mmq03 expected SpillInsns > 0, got %d", predSpill.SpillInsns)
	}

	if _, err := PredictFromCorpusKernel(nil, "k_ink2_expert_iq", "sm_120"); !errors.Is(err, ErrNilCorpus) {
		t.Fatalf("expected ErrNilCorpus, got %v", err)
	}
	if _, err := PredictFromCorpusKernel(corpus, "nonexistent_kernel_xyz", "sm_120"); !errors.Is(err, ErrKernelNotFound) {
		t.Fatalf("expected ErrKernelNotFound, got %v", err)
	}
	if _, err := PredictFromCorpusKernel(corpus, "cuda:ptxas:08:ink2d::k_ink2d_mmq", "sm_50"); !errors.Is(err, ErrUnsupportedArch) {
		t.Fatalf("expected ErrUnsupportedArch, got %v", err)
	}
}
