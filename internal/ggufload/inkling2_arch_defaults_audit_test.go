package ggufload

import (
	"os"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// Audit of default-OFF / non-table FAK_INKLING2_* flags against
// compute.archDefaultTables (internal/compute/arch_defaults.go):
//
// Only FAK_INKLING2_RESIDENT and FAK_INKLING2_GRAPH are registered in
// archDefaultTables (sm_120, backed by sm120InklingKLReceipt). Each of the five
// flags below was audited and intentionally kept out of archDefaultTables:
//
//   - FAK_INKLING2_VERIFY_GROUPED: speculative verify chunks are narrow (2..9
//     tokens); grouped expert GEMM is not KL/perf-receipted over decode GEMV at
//     verify widths, so it stays opt-in (=1).
//   - FAK_INKLING2_VERIFY_MMA: Metal-specific simdgroup_matrix verify path;
//     width-1 MMA verify is slower than GEMV on M3 Pro (43.8 ms vs 40.4 ms),
//     so it stays opt-in (=1).
//   - FAK_INKLING2_KEEP_PREFILL_ARENAS: keeping transient prefill arenas pinned
//     across pure decode trades VRAM capacity for avoiding reallocation on the
//     next prefill cohort; releasing them on decode entry is the safe default.
//   - FAK_INKLING2_RAM_MLOCK: pins host RAM-tier expert pages with mlock(),
//     requiring RLIMIT_MEMLOCK / CAP_IPC_LOCK and risking host memory pressure;
//     must remain explicit operator opt-in (=1).
//   - FAK_INKLING2_LOCAL_SWA_KV: local sliding-window rings default to f32
//     (Inkling2KVF32); f16/fp8 are lossy compression opt-ins.
//
// fak-test:runtime fast est=10ms lane=default
func TestInkling2ArchDefaultsAuditFlagsStayOptIn(t *testing.T) {
	none := func(string) (string, bool) { return "", false }
	for _, env := range []string{
		"FAK_INKLING2_VERIFY_GROUPED",
		"FAK_INKLING2_VERIFY_MMA",
		"FAK_INKLING2_KEEP_PREFILL_ARENAS",
		"FAK_INKLING2_RAM_MLOCK",
		"FAK_INKLING2_LOCAL_SWA_KV",
	} {
		if r := compute.ResolveArchDefault(120, env, none); r.Source != compute.ArchDefaultFromNone || r.Value != "" {
			t.Fatalf("ResolveArchDefault(120, %s) = (%q, %q), want (none, \"\")", env, r.Source, r.Value)
		}
	}

	// 1. FAK_INKLING2_VERIFY_GROUPED: default OFF, opt-in =1, opt-out =0.
	t.Run("FAK_INKLING2_VERIFY_GROUPED", func(t *testing.T) {
		setOrUnset(t, "FAK_INKLING2_VERIFY_GROUPED", "")
		if inkling2VerifyGrouped() {
			t.Fatal("inkling2VerifyGrouped() = true when unset, want false")
		}
		t.Setenv("FAK_INKLING2_VERIFY_GROUPED", "0")
		if inkling2VerifyGrouped() {
			t.Fatal("inkling2VerifyGrouped() = true with =0, want false")
		}
		t.Setenv("FAK_INKLING2_VERIFY_GROUPED", "1")
		if !inkling2VerifyGrouped() {
			t.Fatal("inkling2VerifyGrouped() = false with =1, want true")
		}
	})

	// 2. FAK_INKLING2_VERIFY_MMA: default GEMV cost table, opt-in =1 -> MMA table, opt-out =0 -> GEMV.
	t.Run("FAK_INKLING2_VERIFY_MMA", func(t *testing.T) {
		setOrUnset(t, "FAK_INKLING2_VERIFY_MMA", "")
		if got := inkling2DFlash2CostTable(); got != inkling2DFlash2CostGEMV {
			t.Fatalf("inkling2DFlash2CostTable() when unset = %+v, want GEMV", got)
		}
		t.Setenv("FAK_INKLING2_VERIFY_MMA", "0")
		if got := inkling2DFlash2CostTable(); got != inkling2DFlash2CostGEMV {
			t.Fatalf("inkling2DFlash2CostTable() with =0 = %+v, want GEMV", got)
		}
		t.Setenv("FAK_INKLING2_VERIFY_MMA", "1")
		if got := inkling2DFlash2CostTable(); got != inkling2DFlash2CostMMA {
			t.Fatalf("inkling2DFlash2CostTable() with =1 = %+v, want MMA", got)
		}
	})

	// 3. FAK_INKLING2_KEEP_PREFILL_ARENAS: default OFF, opt-in =1, opt-out =0.
	t.Run("FAK_INKLING2_KEEP_PREFILL_ARENAS", func(t *testing.T) {
		if inkling2KeepPrefillArenas(none) {
			t.Fatal("inkling2KeepPrefillArenas(none) = true, want false")
		}
		if inkling2KeepPrefillArenas(func(string) (string, bool) { return "0", true }) {
			t.Fatal("inkling2KeepPrefillArenas(0) = true, want false")
		}
		if !inkling2KeepPrefillArenas(func(string) (string, bool) { return "1", true }) {
			t.Fatal("inkling2KeepPrefillArenas(1) = false, want true")
		}
	})

	// 4. FAK_INKLING2_RAM_MLOCK: constant wired, default OFF when unset or =0.
	t.Run("FAK_INKLING2_RAM_MLOCK", func(t *testing.T) {
		setOrUnset(t, inkling2RAMMlockEnv, "")
		if v, ok := os.LookupEnv(inkling2RAMMlockEnv); ok || v == "1" {
			t.Fatalf("%s unexpectedly set when unset: (%q, %v)", inkling2RAMMlockEnv, v, ok)
		}
		t.Setenv(inkling2RAMMlockEnv, "0")
		if v := os.Getenv(inkling2RAMMlockEnv); v == "1" {
			t.Fatalf("%s=0 should not enable mlock", inkling2RAMMlockEnv)
		}
	})

	// 5. FAK_INKLING2_LOCAL_SWA_KV: default Inkling2KVF32, explicit f16/fp8 opt-in, f32 opt-out.
	t.Run("FAK_INKLING2_LOCAL_SWA_KV", func(t *testing.T) {
		if got, err := inkling2LocalSWAKVDTypeFrom(none); err != nil || got != Inkling2KVF32 {
			t.Fatalf("inkling2LocalSWAKVDTypeFrom(none) = (%v, %v), want (%v, nil)", got, err, Inkling2KVF32)
		}
		if got, err := inkling2LocalSWAKVDTypeFrom(func(string) (string, bool) { return "f32", true }); err != nil || got != Inkling2KVF32 {
			t.Fatalf("inkling2LocalSWAKVDTypeFrom(f32) = (%v, %v), want (%v, nil)", got, err, Inkling2KVF32)
		}
		if got, err := inkling2LocalSWAKVDTypeFrom(func(string) (string, bool) { return "fp8", true }); err != nil || got != Inkling2KVFP8 {
			t.Fatalf("inkling2LocalSWAKVDTypeFrom(fp8) = (%v, %v), want (%v, nil)", got, err, Inkling2KVFP8)
		}
	})
}
