package compute

import (
	"testing"
)

// rocm_arch_test.go — host-tractable witnesses for the ROCm device-arch taxonomy (#266).
// Every assertion here is hardware-independent: it checks the gfx→family mapping, the
// CDNA/RDNA split, and the offload-arch normalization that a HIP build keys on, none of
// which needs an AMD GPU. The device run (a HIP kernel actually executing on AMD silicon)
// is the deferred half — see ROCM-C002-NOTES.md.

func TestROCmArchLookupKnown(t *testing.T) {
	cases := []struct {
		gfx        string
		family     ROCmFamily
		wavefront  int
		datacenter bool
	}{
		{"gfx906", ROCmGCN5, 64, true},
		{"gfx908", ROCmCDNA1, 64, true},
		{"gfx90a", ROCmCDNA2, 64, true},
		{"gfx942", ROCmCDNA3, 64, true},
		{"gfx1010", ROCmRDNA1, 32, false},
		{"gfx1030", ROCmRDNA2, 32, false},
		{"gfx1032", ROCmRDNA2, 32, false},
		{"gfx1100", ROCmRDNA3, 32, false},
		{"gfx1102", ROCmRDNA3, 32, false},
		{"gfx1151", ROCmRDNA3_5, 32, false},
	}
	for _, c := range cases {
		a, ok := LookupROCmArch(c.gfx)
		if !ok {
			t.Fatalf("LookupROCmArch(%q): not found, want supported", c.gfx)
		}
		if a.Family != c.family {
			t.Errorf("%s: family = %v, want %v", c.gfx, a.Family, c.family)
		}
		if a.Wavefront != c.wavefront {
			t.Errorf("%s: wavefront = %d, want %d", c.gfx, a.Wavefront, c.wavefront)
		}
		if a.Family.Datacenter() != c.datacenter {
			t.Errorf("%s: Datacenter() = %v, want %v", c.gfx, a.Family.Datacenter(), c.datacenter)
		}
	}
}

// TestROCmCDNARDNAInvariant pins the load-bearing split: every supported target is exactly
// one of CDNA, RDNA, or the GCN5 datacenter part — never both, never neither — and the
// wavefront width is the one its family mandates (64 for GCN/CDNA, 32 for RDNA). A new row
// added to the table with a mistyped family or wavefront fails here.
func TestROCmCDNARDNAInvariant(t *testing.T) {
	for _, a := range KnownROCmArches() {
		if a.Family.IsCDNA() && a.Family.IsRDNA() {
			t.Errorf("%s: family %v claims both CDNA and RDNA", a.GFX, a.Family)
		}
		isGCN5 := a.Family == ROCmGCN5
		if !a.Family.IsCDNA() && !a.Family.IsRDNA() && !isGCN5 {
			t.Errorf("%s: family %v is neither CDNA, RDNA, nor GCN5", a.GFX, a.Family)
		}
		if a.Family.IsRDNA() {
			if a.Wavefront != 32 {
				t.Errorf("%s: RDNA wavefront = %d, want 32", a.GFX, a.Wavefront)
			}
			if a.Family.Datacenter() {
				t.Errorf("%s: RDNA classified as datacenter", a.GFX)
			}
		} else { // GCN5 or CDNA — the 64-lane Instinct datacenter line
			if a.Wavefront != 64 {
				t.Errorf("%s: %v wavefront = %d, want 64", a.GFX, a.Family, a.Wavefront)
			}
			if !a.Family.Datacenter() {
				t.Errorf("%s: %v not classified as datacenter", a.GFX, a.Family)
			}
		}
	}
}

// TestROCmOffloadArchNormalization checks that the offload-arch selector accepts the noisy
// forms ROCm actually reports (case, whitespace, a target-feature suffix) and canonicalizes
// them to the bare gfx token hipcc wants — while still rejecting an unsupported part.
func TestROCmOffloadArchNormalization(t *testing.T) {
	for _, in := range []string{"gfx90a", "GFX90A", "  gfx90a ", "gfx90a:sramecc+:xnack-"} {
		got, ok := ROCmOffloadArch(in)
		if !ok || got != "gfx90a" {
			t.Errorf("ROCmOffloadArch(%q) = (%q,%v), want (gfx90a,true)", in, got, ok)
		}
	}
	for _, in := range []string{"gfx700", "sm_90", "", "gfx", "rdna3"} {
		if got, ok := ROCmOffloadArch(in); ok {
			t.Errorf("ROCmOffloadArch(%q) = (%q,true), want unsupported", in, got)
		}
	}
}

// TestROCmRX7600IsRDNA3 ties the taxonomy to a real, already-witnessed AMD card: the RX 7600
// (gfx1102) that the Vulkan backend runs on with numerical parity (VULKAN-AMD-RESULTS.md) is
// the consumer-RDNA3 target the ROCm backend will compile for via --offload-arch=gfx1102.
func TestROCmRX7600IsRDNA3(t *testing.T) {
	a, ok := LookupROCmArch("gfx1102")
	if !ok {
		t.Fatal("gfx1102 (RX 7600) must be a supported target")
	}
	if a.Family != ROCmRDNA3 || a.Family.Datacenter() || a.Wavefront != 32 {
		t.Errorf("gfx1102 = %+v, want RDNA3 consumer wave32", a)
	}
	if off, ok := ROCmOffloadArch("gfx1102"); !ok || off != "gfx1102" {
		t.Errorf("ROCmOffloadArch(gfx1102) = (%q,%v), want (gfx1102,true)", off, ok)
	}
}

// TestROCmGfx1151CompilerFlagsAndLDS verifies compiler flags and LDS tuning for 4-token speculative tree masks.
func TestROCmGfx1151CompilerFlagsAndLDS(t *testing.T) {
	a, ok := LookupROCmArch("gfx1151")
	if !ok {
		t.Fatal("gfx1151 not found")
	}
	flags := a.CompilerFlags()
	hasWave32 := false
	hasOffload := false
	for _, f := range flags {
		if f == "-mwavefrontsize32" {
			hasWave32 = true
		}
		if f == "--offload-arch=gfx1151" {
			hasOffload = true
		}
	}
	if !hasWave32 {
		t.Errorf("flags %+v missing -mwavefrontsize32", flags)
	}
	if !hasOffload {
		t.Errorf("flags %+v missing --offload-arch=gfx1151", flags)
	}

	lds := a.TuneMTPTreeMaskLDS(4, 128)
	if lds.DraftDepth != 4 {
		t.Errorf("lds.DraftDepth = %d, want 4", lds.DraftDepth)
	}
	if lds.TotalLDSBytes <= 0 || lds.TotalLDSBytes > 65536 {
		t.Errorf("lds.TotalLDSBytes = %d, must fit in 64KB CU LDS", lds.TotalLDSBytes)
	}
	if lds.MaxWavesPerCU != 32 {
		t.Errorf("lds.MaxWavesPerCU = %d, want 32", lds.MaxWavesPerCU)
	}
}

// TestTuneQSASparseGather verifies QSA sparse row gather tuning on AMD Strix Halo (gfx1151).
func TestTuneQSASparseGather(t *testing.T) {
	if !HasQSASparseRowGather() {
		t.Fatal("HasQSASparseRowGather must be true")
	}

	a, ok := LookupROCmArch("gfx1151")
	if !ok {
		t.Fatal("gfx1151 not found")
	}

	cfg := a.TuneQSASparseGather(256, 2, 2)
	if cfg.Arch != "gfx1151" {
		t.Errorf("cfg.Arch = %q, want gfx1151", cfg.Arch)
	}
	if cfg.TopKTokens != 2048 {
		t.Errorf("cfg.TopKTokens = %d, want 2048", cfg.TopKTokens)
	}
	if cfg.LocalTailTokens != 256 {
		t.Errorf("cfg.LocalTailTokens = %d, want 256", cfg.LocalTailTokens)
	}
	if cfg.TotalGatherTokens != 2304 {
		t.Errorf("cfg.TotalGatherTokens = %d, want 2304", cfg.TotalGatherTokens)
	}
	if cfg.NumTiles != 9 {
		t.Errorf("cfg.NumTiles = %d, want 9 (2304 / 256)", cfg.NumTiles)
	}
	if cfg.RadixLDSBytes != 1024 {
		t.Errorf("cfg.RadixLDSBytes = %d, want 1024", cfg.RadixLDSBytes)
	}
	if !cfg.FitsInInfinityCache {
		t.Errorf("cfg.FitsInInfinityCache = false, gathered scratch (%d bytes) must fit in 32MB MALL", cfg.GatherScratchBytes)
	}
	if cfg.MaxWavesPerCU != 32 {
		t.Errorf("cfg.MaxWavesPerCU = %d, want 32", cfg.MaxWavesPerCU)
	}
	if cfg.BandwidthSavingEst <= 0.50 {
		t.Errorf("cfg.BandwidthSavingEst = %f, want > 0.50", cfg.BandwidthSavingEst)
	}
}

// TestRadixTopKBlockSelect_DynamicGating verifies that below 16k tokens, dense attention is preserved.
func TestRadixTopKBlockSelect_DynamicGating(t *testing.T) {
	totalBlocks := 200 // 200 * 64 = 12,800 tokens (< 16,384)
	scores := make([]float32, totalBlocks)
	for i := range scores {
		scores[i] = float32(i) * 0.1
	}

	selected, receipt, err := RadixTopKBlockSelect(scores, totalBlocks, 32, 4)
	if err != nil {
		t.Fatalf("RadixTopKBlockSelect: %v", err)
	}
	if !receipt.DynamicGatingBypassed {
		t.Error("receipt.DynamicGatingBypassed must be true for < 16,384 tokens")
	}
	if len(selected) != totalBlocks {
		t.Errorf("len(selected) = %d, want all %d blocks", len(selected), totalBlocks)
	}
	for i, b := range selected {
		if b != int32(i) {
			t.Fatalf("selected[%d] = %d, want %d", i, b, i)
		}
	}
}

// TestRadixTopKBlockSelect_LongContext verifies top-k (2048 tok) + tail (256 tok) selection at long context.
func TestRadixTopKBlockSelect_LongContext(t *testing.T) {
	// 78k context: 78,000 / 64 = 1219 blocks
	totalBlocks := 1219
	scores := make([]float32, totalBlocks)
	for i := range scores {
		scores[i] = 1.0 // default baseline score
	}

	// Elevate 32 specific candidate blocks to high score
	highBlocks := []int{10, 25, 42, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000}
	for _, hb := range highBlocks {
		scores[hb] = 99.0
	}

	topKBlocks := 32
	tailBlocks := 4
	selected, receipt, err := RadixTopKBlockSelect(scores, totalBlocks, topKBlocks, tailBlocks)
	if err != nil {
		t.Fatalf("RadixTopKBlockSelect: %v", err)
	}
	if receipt.DynamicGatingBypassed {
		t.Error("DynamicGatingBypassed must be false at 78k context")
	}

	// Check tail blocks are present: totalBlocks-4 .. totalBlocks-1
	for b := totalBlocks - 4; b < totalBlocks; b++ {
		found := false
		for _, s := range selected {
			if s == int32(b) {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("tail block %d missing from selection", b)
		}
	}

	// Check high score candidate blocks are present
	for _, hb := range highBlocks {
		found := false
		for _, s := range selected {
			if s == int32(hb) {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("high score block %d missing from selection", hb)
		}
	}

	// Verify ascending ordering
	for i := 1; i < len(selected); i++ {
		if selected[i] <= selected[i-1] {
			t.Errorf("selected not strictly ascending: selected[%d]=%d <= selected[%d]=%d", i, selected[i], i-1, selected[i-1])
		}
	}

	if receipt.BandwidthSavingsRatio <= 0.50 {
		t.Errorf("BandwidthSavingsRatio = %f, want > 0.50 (>50%% savings)", receipt.BandwidthSavingsRatio)
	}
	if receipt.DRAMBytesEliminated <= 0 {
		t.Errorf("DRAMBytesEliminated = %d, want > 0", receipt.DRAMBytesEliminated)
	}
}

// TestSparseRowGatherKV_ContiguousReconstruction tests extracting selected rows into contiguous scratch.
func TestSparseRowGatherKV_ContiguousReconstruction(t *testing.T) {
	totalTokens := 1024
	blockSize := 64
	numKVHeads := 2
	headDim := 128
	rowWidth := numKVHeads * headDim

	srcK := make([]float32, totalTokens*rowWidth)
	srcV := make([]float32, totalTokens*rowWidth)
	for i := range srcK {
		srcK[i] = float32(i) * 0.01
		srcV[i] = float32(i) * 0.02
	}

	selectedBlocks := []int32{0, 3, 7, 15}
	gK, gV, err := SparseRowGatherKV(srcK, srcV, selectedBlocks, blockSize, numKVHeads, headDim, totalTokens)
	if err != nil {
		t.Fatalf("SparseRowGatherKV: %v", err)
	}

	expectedTokens := len(selectedBlocks) * blockSize
	if len(gK) != expectedTokens*rowWidth || len(gV) != expectedTokens*rowWidth {
		t.Fatalf("gathered len K=%d, V=%d, want %d", len(gK), len(gV), expectedTokens*rowWidth)
	}

	// Verify exact row contents
	dstTok := 0
	for _, b := range selectedBlocks {
		srcStartTok := int(b) * blockSize
		for row := 0; row < blockSize; row++ {
			srcRowOffset := (srcStartTok + row) * rowWidth
			dstRowOffset := (dstTok + row) * rowWidth
			for c := 0; c < rowWidth; c++ {
				if gK[dstRowOffset+c] != srcK[srcRowOffset+c] {
					t.Fatalf("K mismatch at block %d row %d c %d: got %f, want %f", b, row, c, gK[dstRowOffset+c], srcK[srcRowOffset+c])
				}
				if gV[dstRowOffset+c] != srcV[srcRowOffset+c] {
					t.Fatalf("V mismatch at block %d row %d c %d: got %f, want %f", b, row, c, gV[dstRowOffset+c], srcV[srcRowOffset+c])
				}
			}
		}
		dstTok += blockSize
	}
}
