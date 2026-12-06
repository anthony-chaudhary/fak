package sassprobe

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
)

func TestSML2DistanceMatrixAndGPCTopology(t *testing.T) {
	t.Run("sm_100_dual_die_separates_two_l2_clusters", func(t *testing.T) {
		m, err := BuildSyntheticSML2Matrix("sm_100", 16, 8)
		if err != nil {
			t.Fatalf("BuildSyntheticSML2Matrix(sm_100) failed: %v", err)
		}
		if m.NumL2Partitions != 2 {
			t.Fatalf("NumL2Partitions = %d, want 2", m.NumL2Partitions)
		}
		if len(m.Clusters) != 2 {
			t.Fatalf("discovered %d clusters, want 2: %+v", len(m.Clusters), m.Clusters)
		}
		if m.CrossDiePenaltyRatio <= 1.4 {
			t.Errorf("CrossDiePenaltyRatio = %.3f, want > 1.4", m.CrossDiePenaltyRatio)
		}
		if m.RemoteL2MedianCycles <= m.LocalL2MedianCycles {
			t.Errorf("RemoteL2MedianCycles %.2f must exceed LocalL2MedianCycles %.2f",
				m.RemoteL2MedianCycles, m.LocalL2MedianCycles)
		}
	})

	t.Run("sm_120_single_die_forms_one_l2_cluster", func(t *testing.T) {
		m, err := BuildSyntheticSML2Matrix("sm_120", 16, 4)
		if err != nil {
			t.Fatalf("BuildSyntheticSML2Matrix(sm_120) failed: %v", err)
		}
		if m.NumL2Partitions != 1 {
			t.Fatalf("NumL2Partitions = %d, want 1", m.NumL2Partitions)
		}
		if len(m.Clusters) != 1 {
			t.Fatalf("discovered %d clusters, want 1", len(m.Clusters))
		}
		if m.CrossDiePenaltyRatio != 1.0 {
			t.Errorf("CrossDiePenaltyRatio = %.3f, want 1.0", m.CrossDiePenaltyRatio)
		}
	})

	t.Run("rejects_malformed_matrix", func(t *testing.T) {
		if _, err := DiscoverGPCTopology(nil, 1.25); err == nil {
			t.Error("expected error for nil matrix")
		}
		if _, err := DiscoverGPCTopology([][]float64{{100, 200}, {100}}, 1.25); err == nil {
			t.Error("expected error for non-square matrix")
		}
		if _, err := DiscoverGPCTopology([][]float64{{100, -1}, {100, 100}}, 1.25); err == nil {
			t.Error("expected error for negative latency")
		}
	})
}

func TestL2ReadFlushPlanner(t *testing.T) {
	l2Size := int64(96 * 1024 * 1024)
	plan, err := PlanL2ReadFlush(l2Size)
	if err != nil {
		t.Fatalf("PlanL2ReadFlush failed: %v", err)
	}
	if plan.FlushBufferBytes != 32*l2Size {
		t.Errorf("FlushBufferBytes = %d, want %d", plan.FlushBufferBytes, 32*l2Size)
	}
	if err := ValidateL2FlushPlan(plan); err != nil {
		t.Fatalf("ValidateL2FlushPlan(valid) failed: %v", err)
	}

	t.Run("rejects_under_32x_buffer", func(t *testing.T) {
		bad := plan
		bad.FlushBufferBytes = 4 * l2Size
		if err := ValidateL2FlushPlan(bad); !errors.Is(err, ErrInvalidL2FlushPlan) {
			t.Errorf("got %v, want ErrInvalidL2FlushPlan", err)
		}
	})

	t.Run("rejects_zero_fill_pattern", func(t *testing.T) {
		bad := plan
		bad.NonZeroFillPattern = 0
		if err := ValidateL2FlushPlan(bad); !errors.Is(err, ErrInvalidL2FlushPlan) {
			t.Errorf("got %v, want ErrInvalidL2FlushPlan", err)
		}
	})

	t.Run("rejects_missing_read_reduction_or_host_fence", func(t *testing.T) {
		bad := plan
		bad.RequiresReadReduction = false
		if err := ValidateL2FlushPlan(bad); !errors.Is(err, ErrInvalidL2FlushPlan) {
			t.Errorf("got %v, want ErrInvalidL2FlushPlan", err)
		}
		bad2 := plan
		bad2.RequiresHostReadbackFence = false
		if err := ValidateL2FlushPlan(bad2); !errors.Is(err, ErrInvalidL2FlushPlan) {
			t.Errorf("got %v, want ErrInvalidL2FlushPlan", err)
		}
	})

	t.Run("rejects_non_cg_load_instruction", func(t *testing.T) {
		bad := plan
		bad.LoadInstruction = "ld.global.ca"
		if err := ValidateL2FlushPlan(bad); !errors.Is(err, ErrInvalidL2FlushPlan) {
			t.Errorf("got %v, want ErrInvalidL2FlushPlan", err)
		}
	})
}

func TestVerifySASSFoldGuard(t *testing.T) {
	makeDump := func(n int) string {
		var b strings.Builder
		b.WriteString("Fatbin elf code:\n")
		b.WriteString("code for sm_120\n")
		b.WriteString("Function : _Z11s32_add_latPi\n")
		for i := 0; i < n; i++ {
			fmt.Fprintf(&b, "/*%04x*/ FFMA R4, R4, R5, R6 ;\n", i*16)
		}
		return b.String()
	}

	t.Run("passes_at_or_above_50_instructions", func(t *testing.T) {
		res, err := VerifySASS("ffma_lat", makeDump(50))
		if err != nil {
			t.Fatalf("VerifySASS(50) failed: %v", err)
		}
		if res.Folded || res.InstructionCount != 50 {
			t.Errorf("unexpected result: %+v", res)
		}
	})

	t.Run("fails_closed_below_50_instructions", func(t *testing.T) {
		res, err := VerifySASS("s32_add_lat", makeDump(12))
		if !errors.Is(err, ErrSASSFolded) {
			t.Fatalf("got %v, want ErrSASSFolded", err)
		}
		if !res.Folded || res.InstructionCount != 12 {
			t.Errorf("unexpected result: %+v", res)
		}
	})
}

func TestCtrlWordCodecAndTextPatching(t *testing.T) {
	want := SASSCtrlWord{
		Delay:        11,
		Yield:        true,
		WriteBarrier: 4,
		ReadBarrier:  5,
		WaitMask:     0x2a,
		ReuseMask:    0x9,
	}
	baseHi := uint64(0x00000123456789ab)
	encoded := EncodeCtrlWord(baseHi, want)
	got := DecodeCtrlWord(encoded)
	if got != want {
		t.Fatalf("DecodeCtrlWord = %+v, want %+v", got, want)
	}
	if encoded&((uint64(1)<<41)-1) != baseHi&((uint64(1)<<41)-1) {
		t.Error("EncodeCtrlWord clobbered lower 41 bits of hi word")
	}

	buf := make([]byte, 2*SASSInsnWidthBytes)
	binary.LittleEndian.PutUint64(buf[0:8], 0xdeadbeefcafebabe)
	binary.LittleEndian.PutUint64(buf[8:16], baseHi)
	binary.LittleEndian.PutUint64(buf[16:24], 0x1122334455667788)
	binary.LittleEndian.PutUint64(buf[24:32], baseHi)

	patched, err := PatchControlWord(buf, 1, want)
	if err != nil {
		t.Fatalf("PatchControlWord failed: %v", err)
	}
	if binary.LittleEndian.Uint64(buf[24:32]) != baseHi {
		t.Error("PatchControlWord mutated caller slice")
	}
	gotPatched := DecodeCtrlWord(binary.LittleEndian.Uint64(patched[24:32]))
	if gotPatched != want {
		t.Errorf("patched ctrl = %+v, want %+v", gotPatched, want)
	}
	if _, err := PatchControlWord(buf, 2, want); err == nil {
		t.Error("expected out-of-range error")
	}
}

func TestMicroarchProfileSigningAndFailClosedBoundary(t *testing.T) {
	for _, arch := range []string{"sm_100", "sm_120"} {
		t.Run("simulated_"+arch, func(t *testing.T) {
			prof, err := BuildSimulatedProfile(arch)
			if err != nil {
				t.Fatalf("BuildSimulatedProfile(%s) failed: %v", arch, err)
			}
			if !prof.Simulated {
				t.Error("expected Simulated=true")
			}
			if err := prof.Verify(); err != nil {
				t.Fatalf("Verify() failed: %v", err)
			}
			if arch == "sm_100" && (!prof.Capabilities.HasTMEM || !prof.Capabilities.HasTCGen05) {
				t.Error("sm_100 must report HasTMEM=true and HasTCGen05=true")
			}
			if arch == "sm_120" && (prof.Capabilities.HasTMEM || prof.Capabilities.HasTCGen05) {
				t.Error("sm_120 must report HasTMEM=false and HasTCGen05=false")
			}
			if prof.Capabilities.ParamCBankBase != ParamCBankBlackwell {
				t.Errorf("ParamCBankBase = 0x%x, want 0x380", prof.Capabilities.ParamCBankBase)
			}

			raw, err := prof.JSON()
			if err != nil {
				t.Fatalf("JSON() failed: %v", err)
			}
			var decoded MicroarchProfile
			if err := json.Unmarshal(raw, &decoded); err != nil {
				t.Fatalf("Unmarshal failed: %v", err)
			}
			if err := decoded.Verify(); err != nil {
				t.Fatalf("roundtrip Verify() failed: %v", err)
			}
		})
	}

	t.Run("physical_without_witness_fails_closed", func(t *testing.T) {
		prof, err := BuildSimulatedProfile("sm_120")
		if err != nil {
			t.Fatalf("BuildSimulatedProfile failed: %v", err)
		}
		unwitnessed := *prof
		unwitnessed.Simulated = false
		unwitnessed.ExecutionWitness = ""
		if err := unwitnessed.Sign(nil); err != nil {
			t.Fatalf("Sign failed: %v", err)
		}
		if err := unwitnessed.Verify(); err == nil {
			t.Fatal("expected error for Simulated=false without ExecutionWitness")
		}

		witnessed := *prof
		witnessed.Simulated = false
		witnessed.ExecutionWitness = "cuda:sm_120:nvdisasm:0xfeedface"
		if err := witnessed.Sign(nil); err != nil {
			t.Fatalf("Sign failed: %v", err)
		}
		if err := witnessed.Verify(); err != nil {
			t.Fatalf("expected valid witnessed profile, got: %v", err)
		}
	})

	t.Run("tampered_digest_fails_verify", func(t *testing.T) {
		prof, err := BuildSimulatedProfile("sm_100")
		if err != nil {
			t.Fatalf("BuildSimulatedProfile failed: %v", err)
		}
		tampered := *prof
		tampered.TargetArch = "sm_120"
		if err := tampered.Verify(); err == nil {
			t.Fatal("expected error on tampered profile")
		}
	})

	t.Run("run_physical_probe_fails_closed", func(t *testing.T) {
		prof, err := RunPhysicalProbe(context.Background(), "sm_120")
		if prof != nil {
			t.Fatalf("expected nil profile, got %+v", prof)
		}
		if !errors.Is(err, ErrPhysicalExecutionUnwitnessed) {
			t.Fatalf("got %v, want ErrPhysicalExecutionUnwitnessed", err)
		}
	})
}
