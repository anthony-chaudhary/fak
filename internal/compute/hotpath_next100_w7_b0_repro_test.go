package compute

import (
	"testing"
)

func TestHotPathNext100Bug61_ReleaseLeaseDestroysQPsAndGuardsTransferring(t *testing.T) {
	prefillHAL, decodeHAL := setupTestNodes(t)
	coord, err := NewPrefillDecodeKVTransferCoordinator(prefillHAL, decodeHAL, PrefillDecodeTransferConfig{})
	if err != nil {
		t.Fatalf("NewPrefillDecodeKVTransferCoordinator: %v", err)
	}

	lease, err := coord.NegotiateLease(LeaseNegotiationRequest{
		TransferID:      "bug61-sep-hal",
		PrefillNodeID:   0,
		DecodeNodeID:    1,
		PrefillVRAMAddr: 0x10000000,
		DecodeVRAMAddr:  0x20000000,
		ByteLength:      64 * 1024,
	})
	if err != nil {
		t.Fatalf("NegotiateLease: %v", err)
	}

	if got := prefillHAL.Audit().ActiveQueuePairs; got != 1 {
		t.Fatalf("prefill ActiveQueuePairs before release = %d, want 1", got)
	}
	if got := decodeHAL.Audit().ActiveQueuePairs; got != 1 {
		t.Fatalf("decode ActiveQueuePairs before release = %d, want 1", got)
	}

	lease.mu.Lock()
	lease.State = LeaseStateTransferring
	lease.mu.Unlock()

	if err := coord.ReleaseLease(lease.LeaseID); err == nil {
		t.Fatal("ReleaseLease succeeded while lease state was TRANSFERRING")
	}
	if lease.GetState() != LeaseStateTransferring {
		t.Fatalf("lease state after refused release = %s, want TRANSFERRING", lease.GetState())
	}
	if got := prefillHAL.Audit().ActiveQueuePairs; got != 1 {
		t.Fatalf("prefill ActiveQueuePairs after refused release = %d, want 1", got)
	}
	if got := decodeHAL.Audit().ActiveQueuePairs; got != 1 {
		t.Fatalf("decode ActiveQueuePairs after refused release = %d, want 1", got)
	}

	lease.mu.Lock()
	lease.State = LeaseStateReady
	lease.mu.Unlock()

	if err := coord.ReleaseLease(lease.LeaseID); err != nil {
		t.Fatalf("ReleaseLease after ready: %v", err)
	}
	if rep := prefillHAL.Audit(); rep.ActiveQueuePairs != 0 || rep.ActiveDMABUFCount != 0 || rep.ActiveRDMARegions != 0 {
		t.Fatalf("prefill HAL leaked resources after ReleaseLease: %+v", rep)
	}
	if rep := decodeHAL.Audit(); rep.ActiveQueuePairs != 0 || rep.ActiveDMABUFCount != 0 || rep.ActiveRDMARegions != 0 {
		t.Fatalf("decode HAL leaked resources after ReleaseLease: %+v", rep)
	}

	sharedHAL := NewAMDGPUDirectHAL(AMDGPUDirectConfig{
		EnableLargeBARCheck:    true,
		EnforceACSZeroRedirect: true,
		PreferXGMI:             true,
	})
	for id := 0; id < 2; id++ {
		if err := sharedHAL.RegisterNode(AMDDeviceNode{
			NodeID:         id,
			DeviceName:     "MI300X",
			Architecture:   "gfx942",
			TotalVRAMBytes: 192 * 1024 * 1024 * 1024,
			BAR1SizeBytes:  192 * 1024 * 1024 * 1024,
			DMABUFCapable:  true,
		}); err != nil {
			t.Fatalf("RegisterNode(%d): %v", id, err)
		}
	}
	sharedCoord, err := NewPrefillDecodeKVTransferCoordinator(sharedHAL, nil, PrefillDecodeTransferConfig{})
	if err != nil {
		t.Fatalf("NewPrefillDecodeKVTransferCoordinator shared: %v", err)
	}
	sharedLease, err := sharedCoord.NegotiateLease(LeaseNegotiationRequest{
		TransferID:      "bug61-shared-hal",
		PrefillNodeID:   0,
		DecodeNodeID:    1,
		PrefillVRAMAddr: 0x30000000,
		DecodeVRAMAddr:  0x40000000,
		ByteLength:      64 * 1024,
	})
	if err != nil {
		t.Fatalf("NegotiateLease shared: %v", err)
	}
	if got := sharedHAL.Audit().ActiveQueuePairs; got != 2 {
		t.Fatalf("shared ActiveQueuePairs before release = %d, want 2", got)
	}
	if err := sharedCoord.ReleaseLease(sharedLease.LeaseID); err != nil {
		t.Fatalf("ReleaseLease shared: %v", err)
	}
	if rep := sharedHAL.Audit(); rep.ActiveQueuePairs != 0 || rep.ActiveDMABUFCount != 0 || rep.ActiveRDMARegions != 0 {
		t.Fatalf("shared HAL leaked resources after ReleaseLease: %+v", rep)
	}
	if err := sharedCoord.ReleaseLease(sharedLease.LeaseID); err != nil {
		t.Fatalf("idempotent ReleaseLease shared: %v", err)
	}

	if _, err := coord.NegotiateLease(LeaseNegotiationRequest{
		TransferID:      "bug61-decode-fail",
		PrefillNodeID:   0,
		DecodeNodeID:    999,
		PrefillVRAMAddr: 0x50000000,
		DecodeVRAMAddr:  0x60000000,
		ByteLength:      64 * 1024,
	}); err == nil {
		t.Fatal("NegotiateLease succeeded with unknown decode node")
	}
	if rep := prefillHAL.Audit(); rep.ActiveQueuePairs != 0 || rep.ActiveDMABUFCount != 0 || rep.ActiveRDMARegions != 0 {
		t.Fatalf("prefill HAL leaked resources on failed NegotiateLease: %+v", rep)
	}
}

func TestHotPathNext100Bug62_AllocateBlockChecksumPadding(t *testing.T) {
	hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})
	coord, err := NewBaMKVPagingCoordinator(hal, BaMKVPagingConfig{
		TotalModelLayers:  4,
		TokensPerBlock:    16,
		BytesPerBlock:     4096,
		MaxResidentFrames: 2,
		TotalNVMeLBAs:     1024,
		SectorSizeBytes:   4096,
	})
	if err != nil {
		t.Fatalf("NewBaMKVPagingCoordinator: %v", err)
	}

	bid1, err := coord.AllocateBlock(0, 16, []byte{1, 2, 3, 4})
	if err != nil {
		t.Fatalf("AllocateBlock short: %v", err)
	}
	ok, err := coord.VerifyDataIntegrity(bid1)
	if err != nil {
		t.Fatalf("VerifyDataIntegrity(bid1): %v", err)
	}
	if !ok {
		t.Fatalf("VerifyDataIntegrity(bid1) = false, want true for zero-padded block")
	}

	bid2, err := coord.AllocateBlock(1, 16, nil)
	if err != nil {
		t.Fatalf("AllocateBlock empty: %v", err)
	}
	ok, err = coord.VerifyDataIntegrity(bid2)
	if err != nil || !ok {
		t.Fatalf("VerifyDataIntegrity(bid2) = (%v, %v), want (true, nil)", ok, err)
	}

	bid3, err := coord.AllocateBlock(2, 16, []byte{9, 8, 7, 6})
	if err != nil {
		t.Fatalf("AllocateBlock trigger offload: %v", err)
	}
	for _, bid := range []uint64{bid1, bid2, bid3} {
		ok, err := coord.VerifyDataIntegrity(bid)
		if err != nil || !ok {
			t.Fatalf("VerifyDataIntegrity(%d) after offload = (%v, %v), want (true, nil)", bid, ok, err)
		}
	}

	entry, err := coord.GetPageDirectoryEntry(bid3)
	if err != nil {
		t.Fatalf("GetPageDirectoryEntry(bid3): %v", err)
	}
	if !entry.Resident || entry.FrameID < 0 {
		t.Fatalf("expected bid3 to be resident, got %+v", entry)
	}
	coord.frames[entry.FrameID].Data[128] ^= 0xff
	ok, err = coord.VerifyDataIntegrity(bid3)
	if err != nil {
		t.Fatalf("VerifyDataIntegrity(bid3) mutated: %v", err)
	}
	if ok {
		t.Fatal("VerifyDataIntegrity(bid3) = true after mutating padded tail, want false")
	}
}
