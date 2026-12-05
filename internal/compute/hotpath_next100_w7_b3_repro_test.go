package compute

import (
	"testing"
)

func TestHotPathNext100Bug68_NVMeVRAMQueuePollAdvancesSQHead(t *testing.T) {
	q, err := NewNVMeVRAMQueue(1, 0, 0x8000000000, 4, 0xD0000000)
	if err != nil {
		t.Fatalf("NewNVMeVRAMQueue failed: %v", err)
	}

	for i := 0; i < 16; i++ {
		cmd := &NVMeP2PCommand{
			CommandID:      uint16(i + 1),
			Opcode:         NVMeOpcodeRead,
			NamespaceID:    1,
			StartingLBA:    uint64(i * 8),
			BlockCount:     8,
			TargetVRAMAddr: 0x8000001000,
			ByteLength:     4096,
		}
		if err := q.SubmitBatch([]*NVMeP2PCommand{cmd}); err != nil {
			t.Fatalf("cycle %d SubmitBatch failed: %v", i, err)
		}
		if resolved := q.PollCompletions(1); resolved != 1 {
			t.Fatalf("cycle %d PollCompletions(1) = %d, want 1", i, resolved)
		}
		if !cmd.Completed {
			t.Fatalf("cycle %d command was not marked completed", i)
		}
		if q.sqHead.Load() != q.sqTail.Load() {
			t.Fatalf("cycle %d sqHead = %d, want sqTail = %d", i, q.sqHead.Load(), q.sqTail.Load())
		}
		if len(q.completions) > int(q.Capacity) {
			t.Fatalf("cycle %d completions len = %d exceeds capacity %d", i, len(q.completions), q.Capacity)
		}
	}

	if cap(q.completions) > int(q.Capacity) {
		t.Fatalf("completions cap = %d exceeds capacity %d", cap(q.completions), q.Capacity)
	}

	batch := []*NVMeP2PCommand{
		{CommandID: 101, Opcode: NVMeOpcodeRead, BlockCount: 1},
		{CommandID: 102, Opcode: NVMeOpcodeRead, BlockCount: 1},
		{CommandID: 103, Opcode: NVMeOpcodeRead, BlockCount: 1},
	}
	if err := q.SubmitBatch(batch); err != nil {
		t.Fatalf("full-capacity SubmitBatch failed: %v", err)
	}
	if err := q.SubmitBatch([]*NVMeP2PCommand{{CommandID: 104, Opcode: NVMeOpcodeRead, BlockCount: 1}}); err == nil {
		t.Fatalf("expected queue full error when 3 of 4 slots are pending")
	}
	if resolved := q.PollCompletions(1); resolved != 1 {
		t.Fatalf("partial PollCompletions(1) = %d, want 1", resolved)
	}
	if err := q.SubmitBatch([]*NVMeP2PCommand{{CommandID: 105, Opcode: NVMeOpcodeRead, BlockCount: 1}}); err != nil {
		t.Fatalf("SubmitBatch after partial poll failed: %v", err)
	}
	if resolved := q.PollCompletions(10); resolved != 3 {
		t.Fatalf("PollCompletions(10) = %d, want 3", resolved)
	}
	if q.sqHead.Load() != q.sqTail.Load() {
		t.Fatalf("final sqHead = %d, want sqTail = %d", q.sqHead.Load(), q.sqTail.Load())
	}
}

func TestHotPathNext100Bug69_DirectStorageSlabDoubleFree(t *testing.T) {
	t.Run("DoubleFreeAliasing", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})
		slab, err := NewDirectStorageMemorySlab(hal, 0, 4096, 2, 0x8000000000)
		if err != nil {
			t.Fatalf("NewDirectStorageMemorySlab failed: %v", err)
		}

		blk, err := slab.AllocBlock(1)
		if err != nil {
			t.Fatalf("AllocBlock(1) failed: %v", err)
		}

		if err := slab.FreeBlock(blk.BlockID); err != nil {
			t.Fatalf("first FreeBlock(%d) failed: %v", blk.BlockID, err)
		}
		if err := slab.FreeBlock(blk.BlockID); err == nil {
			t.Fatalf("second FreeBlock(%d) succeeded, want double-free error", blk.BlockID)
		}

		b2, err := slab.AllocBlock(2)
		if err != nil {
			t.Fatalf("AllocBlock(2) failed: %v", err)
		}
		b3, err := slab.AllocBlock(3)
		if err != nil {
			t.Fatalf("AllocBlock(3) failed: %v", err)
		}

		if b2.BlockID == b3.BlockID || b2.VRAMAddress == b3.VRAMAddress {
			t.Fatalf("double-free aliased LBA 2 and LBA 3 to same block: b2=(%d, %#x) b3=(%d, %#x)",
				b2.BlockID, b2.VRAMAddress, b3.BlockID, b3.VRAMAddress)
		}

		stats := slab.Stats()
		if stats.Free != 0 || stats.Allocated != 2 {
			t.Fatalf("unexpected stats after full allocation: %+v", stats)
		}
	})

	t.Run("DoubleFreeDoesNotClobberLBA0", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})
		slab, err := NewDirectStorageMemorySlab(hal, 0, 4096, 2, 0x8000000000)
		if err != nil {
			t.Fatalf("NewDirectStorageMemorySlab failed: %v", err)
		}

		b0, err := slab.AllocBlock(0)
		if err != nil {
			t.Fatalf("AllocBlock(0) failed: %v", err)
		}
		b1, err := slab.AllocBlock(1)
		if err != nil {
			t.Fatalf("AllocBlock(1) failed: %v", err)
		}
		if err := slab.FreeBlock(b1.BlockID); err != nil {
			t.Fatalf("first FreeBlock(%d) failed: %v", b1.BlockID, err)
		}
		if err := slab.FreeBlock(b1.BlockID); err == nil {
			t.Fatalf("second FreeBlock(%d) succeeded, want error", b1.BlockID)
		}

		hit0, err := slab.AllocBlock(0)
		if err != nil {
			t.Fatalf("AllocBlock(0) cache hit failed: %v", err)
		}
		if hit0.BlockID != b0.BlockID {
			t.Fatalf("AllocBlock(0) returned block %d, want %d", hit0.BlockID, b0.BlockID)
		}
	})

	t.Run("FreeUnallocatedBlock", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})
		slab, err := NewDirectStorageMemorySlab(hal, 0, 4096, 2, 0x8000000000)
		if err != nil {
			t.Fatalf("NewDirectStorageMemorySlab failed: %v", err)
		}

		if err := slab.FreeBlock(1); err == nil {
			t.Fatalf("FreeBlock(1) on unallocated block succeeded, want error")
		}
		stats := slab.Stats()
		if stats.Free != 2 || stats.Allocated != 0 {
			t.Fatalf("unexpected stats after freeing unallocated block: %+v", stats)
		}
	})
}

func TestHotPathNext100Bug70_CUDABaMVRAMQueuePollAdvancesSQHead(t *testing.T) {
	q, err := NewCUDABaMVRAMQueue(1, 0, 0x8000000000, 4, 0xD0000000)
	if err != nil {
		t.Fatalf("NewCUDABaMVRAMQueue failed: %v", err)
	}

	for i := 0; i < 16; i++ {
		cmd := &CUDANVMeP2PCommand{
			CommandID:      uint16(i + 1),
			Opcode:         CUDANVMeOpcodeRead,
			NamespaceID:    1,
			StartingLBA:    uint64(i * 8),
			BlockCount:     8,
			TargetVRAMAddr: 0x8000001000,
			ByteLength:     4096,
		}
		if err := q.SubmitBatch([]*CUDANVMeP2PCommand{cmd}); err != nil {
			t.Fatalf("cycle %d SubmitBatch failed: %v", i, err)
		}
		if resolved := q.PollCompletions(1); resolved != 1 {
			t.Fatalf("cycle %d PollCompletions(1) = %d, want 1", i, resolved)
		}
		if q.PendingCount() != 0 {
			t.Fatalf("cycle %d PendingCount() = %d, want 0", i, q.PendingCount())
		}
		if !cmd.Completed {
			t.Fatalf("cycle %d command was not marked completed", i)
		}
		if q.SQHead() != q.SQTail() {
			t.Fatalf("cycle %d SQHead() = %d, want SQTail() = %d", i, q.SQHead(), q.SQTail())
		}
		if len(q.completions) > int(q.Capacity) {
			t.Fatalf("cycle %d completions len = %d exceeds capacity %d", i, len(q.completions), q.Capacity)
		}
	}

	if cap(q.completions) > int(q.Capacity) {
		t.Fatalf("completions cap = %d exceeds capacity %d", cap(q.completions), q.Capacity)
	}

	batch := []*CUDANVMeP2PCommand{
		{CommandID: 101, Opcode: CUDANVMeOpcodeRead, BlockCount: 1},
		{CommandID: 102, Opcode: CUDANVMeOpcodeRead, BlockCount: 1},
		{CommandID: 103, Opcode: CUDANVMeOpcodeRead, BlockCount: 1},
	}
	if err := q.SubmitBatch(batch); err != nil {
		t.Fatalf("full-capacity SubmitBatch failed: %v", err)
	}
	if err := q.SubmitBatch([]*CUDANVMeP2PCommand{{CommandID: 104, Opcode: CUDANVMeOpcodeRead, BlockCount: 1}}); err == nil {
		t.Fatalf("expected queue full error when 3 of 4 slots are pending")
	}
	if resolved := q.PollCompletions(1); resolved != 1 {
		t.Fatalf("partial PollCompletions(1) = %d, want 1", resolved)
	}
	if err := q.SubmitBatch([]*CUDANVMeP2PCommand{{CommandID: 105, Opcode: CUDANVMeOpcodeRead, BlockCount: 1}}); err != nil {
		t.Fatalf("SubmitBatch after partial poll failed: %v", err)
	}
	if resolved := q.PollCompletions(10); resolved != 3 {
		t.Fatalf("PollCompletions(10) = %d, want 3", resolved)
	}
	if q.PendingCount() != 0 || q.SQHead() != q.SQTail() {
		t.Fatalf("final PendingCount=%d SQHead=%d SQTail=%d", q.PendingCount(), q.SQHead(), q.SQTail())
	}

	slab, err := NewCUDADirectStorageMemorySlab(CUDADirectStorageConfig{
		BlockSize:     4096,
		TotalBlocks:   2,
		BaseAddress:   0x8000000000,
		QueueCapacity: 4,
	})
	if err != nil {
		t.Fatalf("NewCUDADirectStorageMemorySlab failed: %v", err)
	}
	blk, err := slab.AllocBlock(10)
	if err != nil {
		t.Fatalf("AllocBlock failed: %v", err)
	}
	for i := 0; i < 8; i++ {
		if err := slab.DirectNVMeSwapIn(blk, 8); err != nil {
			t.Fatalf("iteration %d DirectNVMeSwapIn failed: %v", i, err)
		}
	}
}
