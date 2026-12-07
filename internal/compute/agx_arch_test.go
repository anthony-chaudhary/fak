package compute

import (
	"math"
	"testing"
)

func TestAGXArchLookupAndNormalization(t *testing.T) {
	cases := []struct {
		query  string
		target string
		family AGXFamily
		cores  int
		dyn    bool
	}{
		{"M1", "g13g", AGXG13, 8, false},
		{"m1 pro", "g13s", AGXG13, 16, false},
		{"Apple M2 Max", "g14c", AGXG14, 38, false},
		{"g15s", "g15s", AGXG15, 18, true},
		{"M3 Pro", "g15s", AGXG15, 18, true},
		{"m3pro", "g15s", AGXG15, 18, true},
		{"AGX-G16C", "g16c", AGXG16, 40, true},
		{"M4 Max", "g16c", AGXG16, 40, true},
		{"M5", "g17g", AGXG17, 20, true},
	}
	for _, tc := range cases {
		arch, ok := LookupAGXArch(tc.query)
		if !ok {
			t.Fatalf("LookupAGXArch(%q) returned ok=false", tc.query)
		}
		if arch.Target != tc.target || arch.Family != tc.family || arch.GPUCores != tc.cores || arch.DynamicCaching != tc.dyn {
			t.Fatalf("LookupAGXArch(%q) = %+v, want target=%s family=%s cores=%d dyn=%v",
				tc.query, arch, tc.target, tc.family, tc.cores, tc.dyn)
		}
	}
	if _, ok := LookupAGXArch("unknown-chip"); ok {
		t.Fatal("LookupAGXArch(unknown-chip) unexpectedly succeeded")
	}
	if _, ok := LookupAGXArch(""); ok {
		t.Fatal("LookupAGXArch(empty) unexpectedly succeeded")
	}
}

func TestAGXKnownArchesInvariants(t *testing.T) {
	arches := KnownAGXArches()
	if len(arches) != len(agxArches) {
		t.Fatalf("len(KnownAGXArches()) = %d, want %d (every table entry)", len(arches), len(agxArches))
	}
	for _, a := range arches {
		if a.SIMDWidth != 32 {
			t.Fatalf("%s SIMDWidth = %d, want 32", a.Target, a.SIMDWidth)
		}
		if a.MaxThreadsPerTG != 1024 {
			t.Fatalf("%s MaxThreadsPerTG = %d, want 1024", a.Target, a.MaxThreadsPerTG)
		}
		if a.MaxGPR32PerThread != 128 {
			t.Fatalf("%s MaxGPR32PerThread = %d, want 128", a.Target, a.MaxGPR32PerThread)
		}
		if a.MaxUniform32 != 256 {
			t.Fatalf("%s MaxUniform32 = %d, want 256", a.Target, a.MaxUniform32)
		}
		if a.TGMemBytes != 32768 {
			t.Fatalf("%s TGMemBytes = %d, want 32768", a.Target, a.TGMemBytes)
		}
		if a.AsyncScoreboardSlots != 2 {
			t.Fatalf("%s AsyncScoreboardSlots = %d, want 2", a.Target, a.AsyncScoreboardSlots)
		}
		if a.DynamicCaching != a.Family.HasDynamicCaching() {
			t.Fatalf("%s DynamicCaching=%v disagrees with Family.HasDynamicCaching=%v",
				a.Target, a.DynamicCaching, a.Family.HasDynamicCaching())
		}
	}
	if !AGXG17.HasNAX() || AGXG16.HasNAX() {
		t.Fatal("HasNAX family boundary mismatch")
	}
}

func TestAGXEffectiveGPR32HalfDensity(t *testing.T) {
	if got := EffectiveGPR32(32, 0); got != 32 {
		t.Fatalf("EffectiveGPR32(32, 0) = %d, want 32", got)
	}
	if got := EffectiveGPR32(16, 32); got != 32 {
		t.Fatalf("EffectiveGPR32(16, 32) = %d, want 32", got)
	}
	if got := EffectiveGPR32(16, 33); got != 33 {
		t.Fatalf("EffectiveGPR32(16, 33) = %d, want 33", got)
	}
	if got := EffectiveGPR32(-1, -5); got != 0 {
		t.Fatalf("EffectiveGPR32(-1, -5) = %d, want 0", got)
	}
}

func TestAGXOccupancyLimitersAndHalfRelief(t *testing.T) {
	m3Pro, ok := LookupAGXArch("M3 Pro")
	if !ok {
		t.Fatal("M3 Pro arch missing")
	}

	occRegHigh, err := m3Pro.Occupancy(AGXLaunch{
		Kernel: "high_gpr_gemv", ThreadsPerTG: 128, GPR32PerThread: 96, GridTGs: 1024,
	})
	if err != nil {
		t.Fatalf("Occupancy(high_gpr) error: %v", err)
	}
	if occRegHigh.BindingLimiter != "register" {
		t.Fatalf("BindingLimiter = %q, want register", occRegHigh.BindingLimiter)
	}

	occHalfPacked, err := m3Pro.Occupancy(AGXLaunch{
		Kernel: "half_packed_gemv", ThreadsPerTG: 128, GPR32PerThread: EffectiveGPR32(32, 64), GridTGs: 1024,
	})
	if err != nil {
		t.Fatalf("Occupancy(half_packed) error: %v", err)
	}
	if occHalfPacked.TGsPerCore <= occRegHigh.TGsPerCore {
		t.Fatalf("half-packed TGsPerCore=%d did not improve over high-gpr=%d",
			occHalfPacked.TGsPerCore, occRegHigh.TGsPerCore)
	}

	occTGMem, err := m3Pro.Occupancy(AGXLaunch{
		Kernel: "tiled_mma", ThreadsPerTG: 128, GPR32PerThread: 32, TGMemBytes: 24576, GridTGs: 256,
	})
	if err != nil {
		t.Fatalf("Occupancy(tgmem) error: %v", err)
	}
	if occTGMem.BindingLimiter != "tgmem" || occTGMem.TGsPerCore != 1 {
		t.Fatalf("tgmem limiter = (%q, %d), want (tgmem, 1)", occTGMem.BindingLimiter, occTGMem.TGsPerCore)
	}

	occUnderfill, err := m3Pro.Occupancy(AGXLaunch{
		Kernel: "decode_attn", ThreadsPerTG: 32, GPR32PerThread: 32, GridTGs: 8,
	})
	if err != nil {
		t.Fatalf("Occupancy(underfill) error: %v", err)
	}
	if occUnderfill.IdleCores != 10 {
		t.Fatalf("IdleCores = %d, want 10 (18 cores - 8 TGs)", occUnderfill.IdleCores)
	}
	if occUnderfill.DeviceOcc >= occUnderfill.TheoreticalOcc {
		t.Fatalf("expected DeviceOcc (%f) < TheoreticalOcc (%f) on underfilled grid",
			occUnderfill.DeviceOcc, occUnderfill.TheoreticalOcc)
	}
	if occUnderfill.Waves != 1 {
		t.Fatalf("Waves = %d, want 1", occUnderfill.Waves)
	}

	occSpill, err := m3Pro.Occupancy(AGXLaunch{
		Kernel: "spill_kernel", ThreadsPerTG: 32, GPR32PerThread: 160, Uniform32: 300, GridTGs: 64,
	})
	if err != nil {
		t.Fatalf("Occupancy(spill) error: %v", err)
	}
	if !occSpill.GPRSpill || !occSpill.UniformSpill {
		t.Fatalf("expected GPRSpill=true and UniformSpill=true, got (%v, %v)", occSpill.GPRSpill, occSpill.UniformSpill)
	}
	if math.IsNaN(occSpill.WaveQuantWaste) || occSpill.WaveQuantWaste < 0 || occSpill.WaveQuantWaste > 1 {
		t.Fatalf("invalid WaveQuantWaste: %f", occSpill.WaveQuantWaste)
	}
}

func TestAGXOccupancyValidationErrors(t *testing.T) {
	m3Pro, _ := LookupAGXArch("M3 Pro")
	if _, err := m3Pro.Occupancy(AGXLaunch{ThreadsPerTG: 0, GridTGs: 1}); err == nil {
		t.Fatal("expected error for ThreadsPerTG=0")
	}
	if _, err := m3Pro.Occupancy(AGXLaunch{ThreadsPerTG: 2048, GridTGs: 1}); err == nil {
		t.Fatal("expected error for ThreadsPerTG>1024")
	}
	if _, err := m3Pro.Occupancy(AGXLaunch{ThreadsPerTG: 32, TGMemBytes: 40000, GridTGs: 1}); err == nil {
		t.Fatal("expected error for TGMemBytes>32768")
	}
	if _, err := m3Pro.Occupancy(AGXLaunch{ThreadsPerTG: 32, GridTGs: 0}); err == nil {
		t.Fatal("expected error for GridTGs=0")
	}
}
