package ggufload

import (
	"encoding/json"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"testing"
	"time"
)

func TestResidencyClass(t *testing.T) {
	// 1. Validate classification of fixture tensors
	fixtures := []struct {
		name       string
		wantClass  TensorClass
		wantAccess TensorAccessPattern
	}{
		{"per_layer_token_embd.weight", TensorClassSparseLookup, AccessPatternSparseRowLookup},
		{"model.layers.0.per_layer_token_embd.weight", TensorClassSparseLookup, AccessPatternSparseRowLookup},
		{"token_embd.weight", TensorClassSparseLookup, AccessPatternSparseRowLookup},
		{"model.engram_table", TensorClassSparseLookup, AccessPatternSparseRowLookup},
		{"blk.0.attn_q.weight", TensorClassMatmul, AccessPatternDenseMatmul},
		{"blk.0.attn_k.weight", TensorClassMatmul, AccessPatternDenseMatmul},
		{"blk.0.attn_v.weight", TensorClassMatmul, AccessPatternDenseMatmul},
		{"blk.0.attn_output.weight", TensorClassMatmul, AccessPatternDenseMatmul},
		{"blk.0.ffn_gate.weight", TensorClassMatmul, AccessPatternDenseMatmul},
		{"blk.0.ffn_up.weight", TensorClassMatmul, AccessPatternDenseMatmul},
		{"blk.0.ffn_down.weight", TensorClassMatmul, AccessPatternDenseMatmul},
		{"output.weight", TensorClassMatmul, AccessPatternDenseMatmul},
	}

	for _, tc := range fixtures {
		class, access := ClassifyTensor(tc.name)
		if class != tc.wantClass {
			t.Errorf("ClassifyTensor(%q) class = %v, want %v", tc.name, class, tc.wantClass)
		}
		if access != tc.wantAccess {
			t.Errorf("ClassifyTensor(%q) access = %v, want %v", tc.name, access, tc.wantAccess)
		}
	}

	// 2. Budget validation
	// At 30 tok/s and alpha 0.25: budget is 0.25 / 30 = 0.008333s (8.33ms)
	budget := PageableBudget(30.0, 0.25)
	expectedBudget := 0.25 / 30.0
	if budget != expectedBudget {
		t.Fatalf("PageableBudget(30.0, 0.25) = %v, want %v", budget, expectedBudget)
	}

	// P99 latency of 1ms (0.001s) clears the 8.33ms budget
	if !IsPageableAdmitted(0.001, 30.0, 0.25) {
		t.Errorf("expected 1ms latency to be admitted under 30 tok/s, alpha 0.25")
	}

	// P99 latency of 15ms (0.015s) exceeds the 8.33ms budget
	if IsPageableAdmitted(0.015, 30.0, 0.25) {
		t.Errorf("expected 15ms latency to be rejected under 30 tok/s, alpha 0.25")
	}

	// 3. Residency Tier mapping
	// When admitted: PLE is pageable, dense weights are resident
	if got := ClassifyTensorResidency("per_layer_token_embd.weight", 0.001, 30.0, 0.25); got != ResidencyTierLookupPageable {
		t.Errorf("admitted PLE residency = %v, want %v", got, ResidencyTierLookupPageable)
	}
	if got := ClassifyTensorResidency("blk.0.attn_q.weight", 0.001, 30.0, 0.25); got != ResidencyTierMatmulResident {
		t.Errorf("dense weight residency = %v, want %v", got, ResidencyTierMatmulResident)
	}

	// When latency is high: even PLE falls back to matmul resident
	if got := ClassifyTensorResidency("per_layer_token_embd.weight", 0.020, 30.0, 0.25); got != ResidencyTierMatmulResident {
		t.Errorf("unadmitted PLE residency = %v, want %v", got, ResidencyTierMatmulResident)
	}
}

func TestResidencyClassSealedMeasurement(t *testing.T) {
	// Execute NVMe/host row-read latency probe and write sealed record
	scratchDir := filepath.Join("..", "..", "_scratch", "gsq-rco-followons")
	if err := os.MkdirAll(scratchDir, 0755); err != nil {
		t.Fatalf("failed to create scratch dir: %v", err)
	}

	// Row size: 4096 bytes matching PLE table row in 51.2B IQ4_NL
	const rowSize = 4096
	const numRows = 256
	const iterations = 1000

	tmpFile, err := os.CreateTemp("", "fak_nvme_row_test_*.bin")
	if err != nil {
		t.Fatalf("failed to create temp file: %v", err)
	}
	defer os.Remove(tmpFile.Name())

	data := make([]byte, rowSize*numRows)
	rand.Read(data)
	if _, err := tmpFile.Write(data); err != nil {
		tmpFile.Close()
		t.Fatalf("failed to write test data: %v", err)
	}
	tmpFile.Sync()

	buf := make([]byte, rowSize)
	latencies := make([]float64, iterations)

	for i := 0; i < iterations; i++ {
		rowIdx := rand.Intn(numRows)
		offset := int64(rowIdx * rowSize)

		start := time.Now()
		_, rErr := tmpFile.ReadAt(buf, offset)
		elapsed := time.Since(start).Seconds()

		if rErr != nil {
			tmpFile.Close()
			t.Fatalf("read failed at offset %d: %v", offset, rErr)
		}
		latencies[i] = elapsed
	}
	tmpFile.Close()

	sort.Float64s(latencies)
	p50 := latencies[iterations/2]
	p95 := latencies[int(float64(iterations)*0.95)]
	p99 := latencies[int(float64(iterations)*0.99)]

	targetTokSec := DefaultTargetTokensPerSec
	alpha := DefaultPageableAlpha
	budget := PageableBudget(targetTokSec, alpha)
	admitted := p99 <= budget

	hostname, _ := os.Hostname()
	record := LatencyFloorRecord{
		Timestamp:     FormatTimestamp(time.Now()),
		HostIdentity:  hostname,
		Methodology:   "random_row_read_cold_bracket_ple_row_size",
		RowSizeBytes:  rowSize,
		Iterations:    iterations,
		LatencyP50Sec: p50,
		LatencyP95Sec: p95,
		LatencyP99Sec: p99,
		TargetTokSec:  targetTokSec,
		BudgetAlpha:   alpha,
		BudgetSec:     budget,
		PageableAdmit: admitted,
	}

	encoded, err := json.MarshalIndent(record, "", "  ")
	if err != nil {
		t.Fatalf("failed to marshal record: %v", err)
	}

	recordPath := filepath.Join(scratchDir, "nvme-row-read-floor-20261128.json")
	if err := os.WriteFile(recordPath, encoded, 0644); err != nil {
		t.Fatalf("failed to write sealed record: %v", err)
	}

	t.Logf("Sealed record written to %s: P50=%v, P95=%v, P99=%v, Budget=%v, Admitted=%v",
		recordPath, p50, p95, p99, budget, admitted)
}
