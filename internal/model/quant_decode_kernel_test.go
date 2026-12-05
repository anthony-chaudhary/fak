package model

import (
	"runtime"
	"testing"
)

func TestQ8DecodeKernelWitness(t *testing.T) {
	kernel, fused := Q8DecodeKernel()
	if kernel == "" {
		t.Fatal("Q8DecodeKernel returned an empty tier name")
	}

	if fused && kernel != "avx512" {
		t.Fatalf("fused decode path reported for tier %q; only avx512 fires qMatRowsRangeFast", kernel)
	}

	known := map[string]bool{"avx512": true, "avx2": true, "scalar": true, "neon": true, "neon-amort": true}
	if !known[kernel] {
		t.Fatalf("Q8DecodeKernel returned unknown tier %q", kernel)
	}

	switch runtime.GOARCH {
	case "amd64":
		switch kernel {
		case "avx512", "avx2", "scalar":
		default:
			t.Fatalf("amd64 host reported non-amd64 tier %q", kernel)
		}
		if kernel == "avx512" && !fused {
			t.Fatalf("amd64 avx512 host must report the fused decode path engaged, got fused=false")
		}
		if kernel != "avx512" && fused {
			t.Fatalf("amd64 tier %q must not report fused=true", kernel)
		}
	case "arm64":
		switch kernel {
		case "neon", "neon-amort", "scalar":
		default:
			t.Fatalf("arm64 host reported non-arm64 tier %q", kernel)
		}
		if fused {
			t.Fatal("arm64 never fires the fused decode path (qMatRowsRangeFast declines)")
		}
	}

	if k2, f2 := Q8DecodeKernel(); k2 != kernel || f2 != fused {
		t.Fatalf("Q8DecodeKernel not stable: (%q,%v) then (%q,%v)", kernel, fused, k2, f2)
	}
}
