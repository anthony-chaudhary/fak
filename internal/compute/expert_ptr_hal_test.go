package compute

import (
	"math"
	"testing"
)

func TestExpertPtrHALCapsMatrix(t *testing.T) {
	cases := []struct {
		kind     ExpertPtrBackendKind
		wantAddr ExpertPtrAddressingMode
		wantFall ExpertPtrAddressingMode
		wantDMA  bool
	}{
		{ExpertPtrBackendCUDA, ExpertAddrDevicePtr, "", true},
		{ExpertPtrBackendROCm, ExpertAddrDevicePtr, "", true},
		{ExpertPtrBackendVulkan, ExpertAddrVulkanBDA, ExpertAddrVulkanDescTable, true},
		{ExpertPtrBackendMetal, ExpertAddrMetalArgBuffer, "", true},
		{ExpertPtrBackendCPU, ExpertAddrHostSlice, "", false},
	}
	for _, tc := range cases {
		caps := ExpertPtrCapsForBackend(tc.kind)
		if !caps.Supported {
			t.Fatalf("%s: expected Supported=true", tc.kind)
		}
		if caps.AddressingMode != tc.wantAddr {
			t.Fatalf("%s: AddressingMode=%q, want %q", tc.kind, caps.AddressingMode, tc.wantAddr)
		}
		if caps.FallbackAddressingMode != tc.wantFall {
			t.Fatalf("%s: FallbackAddressingMode=%q, want %q", tc.kind, caps.FallbackAddressingMode, tc.wantFall)
		}
		if caps.AsyncBulkDMA != tc.wantDMA {
			t.Fatalf("%s: AsyncBulkDMA=%v, want %v", tc.kind, caps.AsyncBulkDMA, tc.wantDMA)
		}
		if !caps.MappedHostFallback || !caps.GraphReplaySafe {
			t.Fatalf("%s: expected MappedHostFallback=true and GraphReplaySafe=true, got %+v", tc.kind, caps)
		}
	}

	cpuCaps := DefaultExpertPtrCaps(&cpuBackend{})
	if cpuCaps.Backend != ExpertPtrBackendCPU || cpuCaps.AddressingMode != ExpertAddrHostSlice {
		t.Fatalf("DefaultExpertPtrCaps(cpu-ref) = %+v", cpuCaps)
	}
}

func TestExpertPtrHALOracleMatchesContiguousF32(t *testing.T) {
	oracle := NewCPUExpertPtrOracle()
	be := oracle.be

	const (
		nExperts   = 6
		expertRows = 4
		inCols     = 8
		k          = 3
	)

	// Build contiguous stacked weights [nExperts*expertRows, inCols].
	stackData := make([]float32, nExperts*expertRows*inCols)
	for i := range stackData {
		stackData[i] = float32((i%19)-9) * 0.125
	}
	stackTensor := NewF32(be, []int{nExperts * expertRows, inCols}, stackData)

	// Separate VRAM slot pool holding 2 experts; remaining experts stay in mapped-host backing.
	slotData := make([]float32, 2*expertRows*inCols)
	slotTensor := NewF32(be, []int{2 * expertRows, inCols}, slotData)

	expertBytes := expertRows * inCols * 4
	tbl, err := oracle.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatalf("AllocPtrTable: %v", err)
	}
	defer oracle.FreePtrTable(tbl)

	entries := make([]ExpertSlotAddr, nExperts)
	for e := 0; e < nExperts; e++ {
		entries[e] = ExpertSlotAddr{
			Addr:        uint64(0x10000 + e*expertBytes),
			Backing:     stackTensor,
			OffsetBytes: e * expertBytes,
			Resident:    false,
		}
	}

	// Copy experts 1 and 4 into VRAM slots 0 and 1.
	for slot, eid := range []int{1, 4} {
		dst := ExpertSlotAddr{Addr: uint64(0x80000 + slot*expertBytes), Backing: slotTensor, OffsetBytes: slot * expertBytes, Resident: true}
		if err := oracle.CopyExpertSlotAsync(dst, entries[eid], expertBytes); err != nil {
			t.Fatalf("CopyExpertSlotAsync: %v", err)
		}
		entries[eid] = dst
	}
	if err := oracle.SyncExpertStream(); err != nil {
		t.Fatalf("SyncExpertStream: %v", err)
	}
	if err := oracle.WritePtrTable(tbl, entries); err != nil {
		t.Fatalf("WritePtrTable: %v", err)
	}

	ids := []int32{4, 2, 1} // mix of VRAM-resident (4, 1) and mapped-host (2)
	scale := []float32{0.5, 1.25, 0.75, 1.0, 2.0, 0.25}
	x := make([]float32, k*inCols)
	for i := range x {
		x[i] = float32((i%11)-5) * 0.25
	}

	gotY := make([]float32, k*expertRows)
	if err := oracle.ExpertMatVecIndirect(tbl, expertRows, inCols, F32, ids, x, inCols, gotY, k, scale, nil); err != nil {
		t.Fatalf("ExpertMatVecIndirect: %v", err)
	}

	// Compare bit-for-bit against contiguous MatMul per expert.
	for s, id := range ids {
		eid := int(id)
		wOff := eid * expertRows * inCols
		wContig := NewF32(be, []int{expertRows, inCols}, stackData[wOff:wOff+expertRows*inCols])
		xSlot := NewF32(be, []int{inCols}, x[s*inCols:(s+1)*inCols])
		want := be.Read(be.MatMul(wContig, xSlot))
		for r := 0; r < expertRows; r++ {
			wantVal := want[r] * scale[eid]
			gotVal := gotY[s*expertRows+r]
			if math.Float32bits(gotVal) != math.Float32bits(wantVal) {
				t.Fatalf("slot %d expert %d row %d: got %v (%08x), want %v (%08x)", s, eid, r, gotVal, math.Float32bits(gotVal), wantVal, math.Float32bits(wantVal))
			}
		}
	}

	// Also verify SITU activation path matches manual SITU + contiguous MatMul.
	situ := &Ink2Situ{Width: inCols, Beta: 1.5, LinearBeta: 6.0}
	xSitu := make([]float32, k*2*inCols)
	for i := range xSitu {
		xSitu[i] = float32((i%13)-6) * 0.2
	}
	gotSituY := make([]float32, k*expertRows)
	if err := oracle.ExpertMatVecIndirect(tbl, expertRows, inCols, F32, ids, xSitu, 2*inCols, gotSituY, k, nil, situ); err != nil {
		t.Fatalf("ExpertMatVecIndirect(situ): %v", err)
	}
	for s, id := range ids {
		eid := int(id)
		act := make([]float32, inCols)
		for j := 0; j < inCols; j++ {
			g := float64(xSitu[s*2*inCols+j])
			u := float64(xSitu[s*2*inCols+inCols+j])
			a := situ.Beta * math.Tanh(g/situ.Beta) * (1.0 / (1.0 + math.Exp(-g)))
			u = situ.LinearBeta * math.Tanh(u/situ.LinearBeta)
			act[j] = float32(a * u)
		}
		wOff := eid * expertRows * inCols
		wContig := NewF32(be, []int{expertRows, inCols}, stackData[wOff:wOff+expertRows*inCols])
		want := be.Read(be.MatMul(wContig, NewF32(be, []int{inCols}, act)))
		for r := 0; r < expertRows; r++ {
			if math.Float32bits(gotSituY[s*expertRows+r]) != math.Float32bits(want[r]) {
				t.Fatalf("situ slot %d row %d: got %v, want %v", s, r, gotSituY[s*expertRows+r], want[r])
			}
		}
	}
}

func TestExpertPtrHALSlotRefillAndEvictionQ8(t *testing.T) {
	oracle := NewCPUExpertPtrOracle()
	be := oracle.be

	const (
		nExperts   = 5
		expertRows = 4
		inCols     = 32 // 1 Q8_0 block per row
		block      = 32
		nSlots     = 2
		k          = 2
	)

	// Create deterministic Q8_0 contiguous stack.
	totalElems := nExperts * expertRows * inCols
	codes := make([]int8, totalElems)
	scales := make([]float32, totalElems/block)
	for i := range codes {
		codes[i] = int8(((i * 7) % 120) - 60)
	}
	for i := range scales {
		scales[i] = 0.01 * float32(1+(i%9))
	}
	stackTensor := NewQ8(be, []int{nExperts * expertRows, inCols}, codes, scales, block)

	// Allocate 2-slot Q8_0 VRAM pool.
	slotElems := nSlots * expertRows * inCols
	slotTensor := NewQ8(be, []int{nSlots * expertRows, inCols}, make([]int8, slotElems), make([]float32, slotElems/block), block)

	expertBytes := expertRows * inCols
	tbl, err := oracle.AllocPtrTable(nExperts)
	if err != nil {
		t.Fatalf("AllocPtrTable: %v", err)
	}
	defer oracle.FreePtrTable(tbl)

	hostAddrs := make([]ExpertSlotAddr, nExperts)
	entries := make([]ExpertSlotAddr, nExperts)
	for e := 0; e < nExperts; e++ {
		hostAddrs[e] = ExpertSlotAddr{
			Addr:        uint64(0x20000 + e*expertBytes),
			Backing:     stackTensor,
			OffsetBytes: e * expertBytes,
			Resident:    false,
		}
		entries[e] = hostAddrs[e]
	}

	// Round 1: refill experts 0 -> slot 0, 2 -> slot 1.
	slotOwner := [nSlots]int{0, 2}
	for slot, eid := range slotOwner {
		dst := ExpertSlotAddr{Addr: uint64(0x90000 + slot*expertBytes), Backing: slotTensor, OffsetBytes: slot * expertBytes, Resident: true}
		if err := oracle.CopyExpertSlotAsync(dst, hostAddrs[eid], expertBytes); err != nil {
			t.Fatalf("round1 CopyExpertSlotAsync: %v", err)
		}
		entries[eid] = dst
	}
	if err := oracle.WritePtrTable(tbl, entries); err != nil {
		t.Fatalf("round1 WritePtrTable: %v", err)
	}

	// Round 2: evict slot 0 (expert 0 -> host fallback) and refill with expert 3; keep expert 2 in slot 1.
	evicted := slotOwner[0]
	entries[evicted] = hostAddrs[evicted]
	slot0 := ExpertSlotAddr{Addr: uint64(0x90000), Backing: slotTensor, OffsetBytes: 0, Resident: true}
	if err := oracle.CopyExpertSlotAsync(slot0, hostAddrs[3], expertBytes); err != nil {
		t.Fatalf("round2 CopyExpertSlotAsync: %v", err)
	}
	entries[3] = slot0
	if err := oracle.SyncExpertStream(); err != nil {
		t.Fatalf("round2 SyncExpertStream: %v", err)
	}
	if err := oracle.WritePtrTable(tbl, entries); err != nil {
		t.Fatalf("round2 WritePtrTable: %v", err)
	}

	// Query evicted expert 0 (host fallback) and newly refilled expert 3 (VRAM slot 0).
	ids := []int32{0, 3}
	x := make([]float32, k*inCols)
	for i := range x {
		x[i] = float32((i%17)-8) * 0.1
	}
	gotY := make([]float32, k*expertRows)
	if err := oracle.ExpertMatVecIndirect(tbl, expertRows, inCols, Q8_0, ids, x, inCols, gotY, k, nil, nil); err != nil {
		t.Fatalf("ExpertMatVecIndirect(Q8_0): %v", err)
	}

	for s, id := range ids {
		eid := int(id)
		cOff := eid * expertRows * inCols
		sOff := cOff / block
		wContig := NewQ8(be, []int{expertRows, inCols}, codes[cOff:cOff+expertRows*inCols], scales[sOff:sOff+(expertRows*inCols)/block], block)
		want := be.Read(be.MatMul(wContig, NewF32(be, []int{inCols}, x[s*inCols:(s+1)*inCols])))
		for r := 0; r < expertRows; r++ {
			if math.Float32bits(gotY[s*expertRows+r]) != math.Float32bits(want[r]) {
				t.Fatalf("q8 slot %d expert %d row %d: got %v, want %v", s, eid, r, gotY[s*expertRows+r], want[r])
			}
		}
	}
}

func TestExpertPtrHALValidationErrors(t *testing.T) {
	oracle := NewCPUExpertPtrOracle()
	if _, err := oracle.AllocPtrTable(0); err == nil {
		t.Fatalf("expected error for nExperts=0")
	}
	tbl, err := oracle.AllocPtrTable(2)
	if err != nil {
		t.Fatalf("AllocPtrTable: %v", err)
	}
	if err := oracle.WritePtrTable(tbl, make([]ExpertSlotAddr, 1)); err == nil {
		t.Fatalf("expected error for mismatched entry count")
	}
	oracle.FreePtrTable(tbl)
	if err := oracle.WritePtrTable(tbl, make([]ExpertSlotAddr, 2)); err == nil {
		t.Fatalf("expected error writing freed table")
	}
	if err := oracle.ExpertMatVecIndirect(tbl, 2, 4, F32, []int32{0}, make([]float32, 4), 4, make([]float32, 2), 1, nil, nil); err == nil {
		t.Fatalf("expected error executing on freed table")
	}
	if err := oracle.CopyExpertSlotAsync(ExpertSlotAddr{}, ExpertSlotAddr{}, 0); err == nil {
		t.Fatalf("expected error for nbytes=0")
	}
}
