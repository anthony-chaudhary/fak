package ggufload

import "testing"

func TestGGMLRecheckWave2LookupFAVecTuning(t *testing.T) {
	t.Parallel()
	table := map[FAVecTuningKey]FAVecTuningConfig{
		{Family: GPUFamilyApple9, KVLen: 4096, QueryRows: 1}: {NSG: 4, NWG: 1, Name: "apple9-4k-1"},
		{Family: GPUFamilyApple9}:                            {NSG: 2, NWG: 1, Name: "apple9-default"},
	}

	if got := LookupFAVecTuning(table, GPUFamilyApple9, 512, 1); got.Name != "baseline" {
		t.Fatalf("short KV got %+v, want baseline", got)
	}
	if got := LookupFAVecTuning(table, GPUFamilyApple9, 4096, 1); got.Name != "apple9-4k-1" {
		t.Fatalf("exact bucket got %+v, want apple9-4k-1", got)
	}
	if got := LookupFAVecTuning(table, GPUFamilyApple9, 8192, 4); got.Name != "apple9-default" {
		t.Fatalf("family fallback got %+v, want apple9-default", got)
	}
	if got := LookupFAVecTuning(table, GPUFamilyOther, 4096, 1); got.Name != "baseline" {
		t.Fatalf("unknown family got %+v, want baseline", got)
	}
}
