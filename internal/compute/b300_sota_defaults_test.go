package compute

import "testing"

func mapLookup(m map[string]string) func(string) (string, bool) {
	return func(k string) (string, bool) {
		v, ok := m[k]
		return v, ok
	}
}

// fak-test:runtime fast est=1ms
func TestResolveCUDASOTADefaultsAcrossArches(t *testing.T) {
	cases := []struct {
		name           string
		major          int
		minor          int
		cublas         int
		wantArch       string
		wantCov        CUDACoverage
		wantBlackwell  bool
		wantQ4K        CUDAQ4KPrefillArm
		wantPaged      CUDAPagedPrefillPath
		wantPrefill    CUDAAttentionKernel
		wantDecode     CUDAAttentionKernel
		wantFP8KV      bool
		wantNVFP4      bool
		wantSkipAlgo66 bool
		wantOcc        bool
		wantRoofline   bool
		wantArchSrc    ArchDefaultSource
	}{
		{
			name:         "sm_80_a100",
			major:        8,
			minor:        0,
			cublas:       120900,
			wantArch:     "sm_80",
			wantCov:      CUDANative,
			wantQ4K:      CUDAQ4KPrefillMMQ,
			wantPaged:    CUDAPagedPrefillGeneric,
			wantPrefill:  CUDAAttentionFlashPrefillPanel,
			wantDecode:   CUDAAttentionFlashDecode,
			wantOcc:      true,
			wantRoofline: true,
			wantArchSrc:  ArchDefaultFromNone,
		},
		{
			name:         "sm_89_ada",
			major:        8,
			minor:        9,
			cublas:       120900,
			wantArch:     "sm_89",
			wantCov:      CUDANative,
			wantQ4K:      CUDAQ4KPrefillMMQ,
			wantPaged:    CUDAPagedPrefillGeneric,
			wantPrefill:  CUDAAttentionFlashPrefillPanel,
			wantDecode:   CUDAAttentionFlashDecode,
			wantFP8KV:    true,
			wantOcc:      true,
			wantRoofline: true,
			wantArchSrc:  ArchDefaultFromNone,
		},
		{
			name:         "sm_90_hopper",
			major:        9,
			minor:        0,
			cublas:       120900,
			wantArch:     "sm_90",
			wantCov:      CUDANative,
			wantQ4K:      CUDAQ4KPrefillMMQ,
			wantPaged:    CUDAPagedPrefillGeneric,
			wantPrefill:  CUDAAttentionFlashPrefillPanel,
			wantDecode:   CUDAAttentionFlashDecode,
			wantFP8KV:    true,
			wantOcc:      true,
			wantRoofline: true,
			wantArchSrc:  ArchDefaultFromNone,
		},
		{
			name:          "sm_100_b200",
			major:         10,
			minor:         0,
			cublas:        120900,
			wantArch:      "sm_100",
			wantCov:       CUDANative,
			wantBlackwell: true,
			wantQ4K:       CUDAQ4KPrefillMMQ,
			wantPaged:     CUDAPagedPrefillFP8,
			wantPrefill:   CUDAAttentionPagedFP8Prefill,
			wantDecode:    CUDAAttentionFlashDecode,
			wantFP8KV:     true,
			wantNVFP4:     true,
			wantOcc:       true,
			wantArchSrc:   ArchDefaultFromNone,
		},
		{
			name:          "sm_103_b300_clean_cublas",
			major:         10,
			minor:         3,
			cublas:        120900,
			wantArch:      "sm_103",
			wantCov:       CUDANative,
			wantBlackwell: true,
			wantQ4K:       CUDAQ4KPrefillMMQ,
			wantPaged:     CUDAPagedPrefillFP8,
			wantPrefill:   CUDAAttentionPagedFP8Prefill,
			wantDecode:    CUDAAttentionFlashDecode,
			wantFP8KV:     true,
			wantNVFP4:     true,
			wantOcc:       true,
			wantArchSrc:   ArchDefaultFromNone,
		},
		{
			name:           "sm_103_b300_algo66_skip_window",
			major:          10,
			minor:          3,
			cublas:         130700,
			wantArch:       "sm_103",
			wantCov:        CUDANative,
			wantBlackwell:  true,
			wantQ4K:        CUDAQ4KPrefillMMQ,
			wantPaged:      CUDAPagedPrefillFP8,
			wantPrefill:    CUDAAttentionPagedFP8Prefill,
			wantDecode:     CUDAAttentionFlashDecode,
			wantFP8KV:      true,
			wantNVFP4:      true,
			wantSkipAlgo66: true,
			wantOcc:        true,
			wantArchSrc:    ArchDefaultFromNone,
		},
		{
			name:          "sm_120_blackwell_geforce",
			major:         12,
			minor:         0,
			cublas:        120900,
			wantArch:      "sm_120",
			wantCov:       CUDANative,
			wantBlackwell: true,
			wantQ4K:       CUDAQ4KPrefillMMQ,
			wantPaged:     CUDAPagedPrefillFP8,
			wantPrefill:   CUDAAttentionPagedFP8Prefill,
			wantDecode:    CUDAAttentionFlashDecode,
			wantFP8KV:     true,
			wantNVFP4:     true,
			wantOcc:       true,
			wantArchSrc:   ArchDefaultFromTable,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ResolveCUDASOTADefaults(tc.major, tc.minor, tc.cublas, nil)
			if got.Arch != tc.wantArch || got.Coverage != tc.wantCov || got.Blackwell != tc.wantBlackwell {
				t.Fatalf("arch/cov/blackwell = (%q, %s, %v), want (%q, %s, %v)", got.Arch, got.Coverage, got.Blackwell, tc.wantArch, tc.wantCov, tc.wantBlackwell)
			}
			if got.Q4KPrefillArm != tc.wantQ4K || got.PagedPrefillPath != tc.wantPaged {
				t.Fatalf("q4k/paged = (%q, %q), want (%q, %q)", got.Q4KPrefillArm, got.PagedPrefillPath, tc.wantQ4K, tc.wantPaged)
			}
			if got.PrefillAttention != tc.wantPrefill || got.DecodeAttention != tc.wantDecode {
				t.Fatalf("attn = (%s, %s), want (%s, %s)", got.PrefillAttention, got.DecodeAttention, tc.wantPrefill, tc.wantDecode)
			}
			if got.SupportsFP8KV != tc.wantFP8KV || got.NVFP4Eligible != tc.wantNVFP4 || got.SkipAlgo66 != tc.wantSkipAlgo66 {
				t.Fatalf("fp8kv/nvfp4/skip66 = (%v, %v, %v), want (%v, %v, %v)", got.SupportsFP8KV, got.NVFP4Eligible, got.SkipAlgo66, tc.wantFP8KV, tc.wantNVFP4, tc.wantSkipAlgo66)
			}
			if got.HasOccupancyProfile != tc.wantOcc || got.HasRooflineProfile != tc.wantRoofline {
				t.Fatalf("occ/roofline = (%v, %v), want (%v, %v)", got.HasOccupancyProfile, got.HasRooflineProfile, tc.wantOcc, tc.wantRoofline)
			}
			if len(got.ArchEvidenceDefaults) == 0 || got.ArchEvidenceDefaults[0].Source != tc.wantArchSrc {
				t.Fatalf("arch evidence = %+v, want source %q", got.ArchEvidenceDefaults, tc.wantArchSrc)
			}
		})
	}
}

// fak-test:runtime fast est=1ms
func TestResolveCUDASOTADefaultsKillSwitchAndOverrides(t *testing.T) {
	killed := ResolveCUDASOTADefaults(10, 3, 130700, mapLookup(map[string]string{
		CUDASOTADefaultsKillSwitch: "0",
	}))
	if !killed.KillSwitched {
		t.Fatal("expected KillSwitched=true")
	}
	if killed.Q4KPrefillArm != CUDAQ4KPrefillCompensated || killed.PagedPrefillPath != CUDAPagedPrefillGeneric {
		t.Fatalf("kill-switch did not reset q4k/paged: %+v", killed)
	}
	if killed.PrefillAttention != CUDAAttentionScalarGeneric || killed.DecodeAttention != CUDAAttentionFlashDecode {
		t.Fatalf("kill-switch attn = (%s, %s)", killed.PrefillAttention, killed.DecodeAttention)
	}
	if killed.SupportsFP8KV || killed.NVFP4Eligible || killed.SkipAlgo66 {
		t.Fatalf("kill-switch left fp8kv/nvfp4/skip66 enabled: %+v", killed)
	}
	if killed.ArchEvidenceDefaults[0].Source != ArchDefaultFromKilled {
		t.Fatalf("kill-switch arch evidence source = %q", killed.ArchEvidenceDefaults[0].Source)
	}

	overridden := ResolveCUDASOTADefaults(10, 3, 120900, mapLookup(map[string]string{
		CUDAQ4KPrefillEnv:             "compensated",
		"FAK_CUDA_PAGED_PREFILL_PATH": "generic",
		"FAK_CUDA_FP8_KV":             "0",
		"FAK_CUDA_NVFP4_SKIP_ALGO66":  "1",
		"FAK_INKLING2_RESIDENT":       "1",
	}))
	if overridden.Q4KPrefillArm != CUDAQ4KPrefillCompensated {
		t.Fatalf("override Q4KPrefillArm = %q", overridden.Q4KPrefillArm)
	}
	if overridden.PagedPrefillPath != CUDAPagedPrefillGeneric {
		t.Fatalf("override PagedPrefillPath = %q", overridden.PagedPrefillPath)
	}
	if overridden.SupportsFP8KV || !overridden.SkipAlgo66 {
		t.Fatalf("override fp8kv/skip66 = (%v, %v)", overridden.SupportsFP8KV, overridden.SkipAlgo66)
	}
	if overridden.ArchEvidenceDefaults[0].Source != ArchDefaultFromUser || overridden.ArchEvidenceDefaults[0].Value != "1" {
		t.Fatalf("override arch evidence = %+v", overridden.ArchEvidenceDefaults[0])
	}
}
