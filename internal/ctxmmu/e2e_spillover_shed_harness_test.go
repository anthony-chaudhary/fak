// fak-test:runtime medium est=6s lane=default
// fak-test:justify Single-node e2e ctxmmu harness using isolated t.TempDir() blobfs stores verifying prefix preservation, middle-out shedding, GPU->host RAM->NVMe spillover/demand page-in, KVTransferChecksum & SHA-256 restart recovery with fail-closed corruption detection, and pageOutBackendID preservation.
package ctxmmu_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/blobfs"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

type recordingPageOutBackend struct {
	mu           sync.Mutex
	blobs        map[string][]byte
	pageOutCalls int
	pageInCalls  int
	corruptErr   error
}

func newRecordingPageOutBackend() *recordingPageOutBackend {
	return &recordingPageOutBackend{
		blobs: make(map[string][]byte),
	}
}

func (b *recordingPageOutBackend) PageOut(_ context.Context, r abi.Ref) (abi.Ref, error) {
	body := append([]byte(nil), r.Inline...)
	sum := sha256.Sum256(body)
	digest := hex.EncodeToString(sum[:])

	b.mu.Lock()
	b.pageOutCalls++
	b.blobs[digest] = body
	b.mu.Unlock()

	return abi.Ref{
		Kind:   abi.RefBlob,
		Digest: digest,
		Len:    int64(len(body)),
	}, nil
}

func (b *recordingPageOutBackend) PageIn(_ context.Context, handle abi.Ref) (abi.Ref, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.pageInCalls++
	if b.corruptErr != nil {
		return abi.Ref{}, b.corruptErr
	}
	clean := strings.TrimPrefix(handle.Digest, "sha256:")
	body, ok := b.blobs[clean]
	if !ok {
		return abi.Ref{}, fmt.Errorf("recordingPageOutBackend: missing %s", clean)
	}
	return abi.Ref{
		Kind:   abi.RefInline,
		Digest: clean,
		Inline: append([]byte(nil), body...),
		Len:    int64(len(body)),
	}, nil
}

func findBlobFileOnDisk(t *testing.T, blobDir, digestHex string) string {
	t.Helper()
	clean := strings.TrimPrefix(digestHex, "sha256:")
	var found string
	err := filepath.WalkDir(blobDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if !d.IsDir() && d.Name() == clean {
			found = path
			return filepath.SkipAll
		}
		return nil
	})
	if err != nil {
		t.Fatalf("WalkDir(%q) failed: %v", blobDir, err)
	}
	if found == "" {
		t.Fatalf("expected blob %s on disk under %q, not found", clean, blobDir)
	}
	return found
}

func corruptBlobFileOnDisk(t *testing.T, blobDir, digestHex string) {
	t.Helper()
	path := findBlobFileOnDisk(t, blobDir, digestHex)
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile(%q): %v", path, err)
	}
	if len(raw) == 0 {
		t.Fatalf("blob %q unexpectedly empty", path)
	}
	raw[len(raw)/2] ^= 0xff
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatalf("WriteFile(%q): %v", path, err)
	}
}

func TestE2EPageOutBackendIDPreserved(t *testing.T) {
	const customBackendID = "e2e-custom-nvme-backend"
	backend := newRecordingPageOutBackend()
	abi.RegisterPageOutBackend(customBackendID, backend)
	t.Setenv("FAK_PAGEOUT_BACKEND", customBackendID)

	if got := ctxmmu.PageOutBackendID(); got != customBackendID {
		t.Fatalf("PageOutBackendID() = %q, want %q", got, customBackendID)
	}

	verboseBody := bytes.Repeat([]byte("line-from-grep-tool-output\n"), 80) // > DefaultVerboseThresholdBytes

	for _, tc := range []struct {
		name string
		mmu  *ctxmmu.MMU
	}{
		{name: "with_mmu", mmu: ctxmmu.New()},
		{name: "without_mmu", mmu: nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			beforeOut := backend.pageOutCalls
			beforeIn := backend.pageInCalls

			cfg := ctxmmu.CompactorConfig{
				WindowSizeK:            1,
				VerboseThresholdBytes:  256,
				VerboseThresholdTokens: 64,
				GenerateSummary:        true,
				CASPageOut:             true,
			}
			var comp *ctxmmu.Compactor
			if tc.mmu != nil {
				comp = ctxmmu.NewCompactorWithMMU(cfg, tc.mmu)
			} else {
				comp = ctxmmu.NewCompactor(cfg)
			}
			if got := comp.PageOutBackendID(); got != customBackendID {
				t.Fatalf("Compactor.PageOutBackendID() = %q, want %q", got, customBackendID)
			}

			pages := []ctxmmu.TokenPage{
				{ID: 1, TurnIndex: 0, Kind: ctxmmu.PageKindPrefixSystem, Content: []byte("SYS_PREFIX_ANCHOR"), Pinned: true},
				{ID: 2, TurnIndex: 1, Kind: ctxmmu.PageKindToolResult, ToolName: "grep", Content: append([]byte(nil), verboseBody...)},
				{ID: 3, TurnIndex: 2, Kind: ctxmmu.PageKindUser, Content: []byte("active turn prompt")},
			}
			var report ctxmmu.CompactionReport
			out, err := comp.CompactInPlace(pages, &report)
			if err != nil {
				t.Fatalf("CompactInPlace: %v", err)
			}
			if backend.pageOutCalls != beforeOut+1 {
				t.Fatalf("expected custom backend %q PageOut to be called (+1), got delta=%d",
					customBackendID, backend.pageOutCalls-beforeOut)
			}
			if !out[1].Tombstone.Active {
				t.Fatalf("expected middle verbose page to be tombstoned")
			}

			gotBytes, err := comp.ReFault(context.Background(), &out[1])
			if err != nil {
				t.Fatalf("ReFault via custom backend: %v", err)
			}
			if backend.pageInCalls != beforeIn+1 {
				t.Fatalf("expected custom backend %q PageIn to be called (+1), got delta=%d",
					customBackendID, backend.pageInCalls-beforeIn)
			}
			if !bytes.Equal(gotBytes, verboseBody) {
				t.Fatalf("ReFault returned mismatched bytes (len %d vs %d)", len(gotBytes), len(verboseBody))
			}

			// Fail closed when custom backend reports corruption (must not silently fall back).
			backend.mu.Lock()
			backend.corruptErr = fmt.Errorf("corrupt blob payload on %s", customBackendID)
			backend.mu.Unlock()
			_, err = comp.ReFault(context.Background(), &out[1])
			backend.mu.Lock()
			backend.corruptErr = nil
			backend.mu.Unlock()
			if err == nil {
				t.Fatalf("expected ReFault to fail closed when %s reports corruption", customBackendID)
			}
		})
	}

	t.Run("compactor_override_and_late_env_override_mmu", func(t *testing.T) {
		const overrideID = "e2e-compactor-override-backend"
		overrideBackend := newRecordingPageOutBackend()
		abi.RegisterPageOutBackend(overrideID, overrideBackend)

		const lateEnvID = "e2e-late-env-backend"
		lateEnvBackend := newRecordingPageOutBackend()
		abi.RegisterPageOutBackend(lateEnvID, lateEnvBackend)

		// Construct MMU while FAK_PAGEOUT_BACKEND is temporarily reset to default ("blob").
		t.Setenv("FAK_PAGEOUT_BACKEND", "")
		mmu := ctxmmu.New()
		if got := mmu.PageOutBackendID(); got != "blob" {
			t.Fatalf("initial MMU.PageOutBackendID() = %q, want \"blob\"", got)
		}

		// Case A: CompactorConfig.PageOutBackendID overrides MMU default in both pageOutToCAS & ReFault.
		compOverride := ctxmmu.NewCompactorWithMMU(ctxmmu.CompactorConfig{
			WindowSizeK:            1,
			VerboseThresholdBytes:  256,
			VerboseThresholdTokens: 64,
			CASPageOut:             true,
			PageOutBackendID:       overrideID,
		}, mmu)
		if got := compOverride.PageOutBackendID(); got != overrideID {
			t.Fatalf("compOverride.PageOutBackendID() = %q, want %q", got, overrideID)
		}
		pagesA := []ctxmmu.TokenPage{
			{ID: 1, TurnIndex: 0, Kind: ctxmmu.PageKindPrefixSystem, Content: []byte("SYS_PREFIX"), Pinned: true},
			{ID: 2, TurnIndex: 1, Kind: ctxmmu.PageKindToolResult, ToolName: "grep", Content: append([]byte(nil), verboseBody...)},
			{ID: 3, TurnIndex: 2, Kind: ctxmmu.PageKindUser, Content: []byte("active")},
		}
		var repA ctxmmu.CompactionReport
		outA, err := compOverride.CompactInPlace(pagesA, &repA)
		if err != nil {
			t.Fatalf("CompactInPlace(override): %v", err)
		}
		if overrideBackend.pageOutCalls != 1 {
			t.Fatalf("expected overrideBackend PageOut=1, got %d", overrideBackend.pageOutCalls)
		}
		gotA, err := compOverride.ReFault(context.Background(), &outA[1])
		if err != nil || !bytes.Equal(gotA, verboseBody) || overrideBackend.pageInCalls != 1 {
			t.Fatalf("ReFault(override) mismatch: err=%v pageIn=%d", err, overrideBackend.pageInCalls)
		}

		// Case B: FAK_PAGEOUT_BACKEND changed after MMU creation also overrides MMU default symmetrically.
		t.Setenv("FAK_PAGEOUT_BACKEND", lateEnvID)
		compLateEnv := ctxmmu.NewCompactorWithMMU(ctxmmu.CompactorConfig{
			WindowSizeK:            1,
			VerboseThresholdBytes:  256,
			VerboseThresholdTokens: 64,
			CASPageOut:             true,
		}, mmu)
		if got := compLateEnv.PageOutBackendID(); got != lateEnvID {
			t.Fatalf("compLateEnv.PageOutBackendID() = %q, want %q", got, lateEnvID)
		}
		pagesB := []ctxmmu.TokenPage{
			{ID: 1, TurnIndex: 0, Kind: ctxmmu.PageKindPrefixSystem, Content: []byte("SYS_PREFIX"), Pinned: true},
			{ID: 2, TurnIndex: 1, Kind: ctxmmu.PageKindToolResult, ToolName: "grep", Content: append([]byte(nil), verboseBody...)},
			{ID: 3, TurnIndex: 2, Kind: ctxmmu.PageKindUser, Content: []byte("active")},
		}
		var repB ctxmmu.CompactionReport
		outB, err := compLateEnv.CompactInPlace(pagesB, &repB)
		if err != nil {
			t.Fatalf("CompactInPlace(lateEnv): %v", err)
		}
		if lateEnvBackend.pageOutCalls != 1 {
			t.Fatalf("expected lateEnvBackend PageOut=1, got %d", lateEnvBackend.pageOutCalls)
		}
		gotB, err := compLateEnv.ReFault(context.Background(), &outB[1])
		if err != nil || !bytes.Equal(gotB, verboseBody) || lateEnvBackend.pageInCalls != 1 {
			t.Fatalf("ReFault(lateEnv) mismatch: err=%v pageIn=%d", err, lateEnvBackend.pageInCalls)
		}
	})
}

func TestE2EPrefixPreservationAndMiddleOutShedding(t *testing.T) {
	ctx := context.Background()
	blobDir := t.TempDir()
	store, err := blobfs.New(blobDir)
	if err != nil {
		t.Fatalf("blobfs.New: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })

	t.Run("sliding_window_enforce_headroom_with_blobfs_refault", func(t *testing.T) {
		comp := ctxmmu.NewCompactor(ctxmmu.CompactorConfig{
			WindowSizeK:            2,
			VerboseThresholdBytes:  256,
			VerboseThresholdTokens: 64,
			GenerateSummary:        true,
			CASPageOut:             true,
			DiskStore:              store,
		})
		if got := comp.PageOutBackendID(); got != "blobfs" {
			t.Fatalf("PageOutBackendID() with DiskStore = %q, want \"blobfs\"", got)
		}

		sw := ctxmmu.NewSlidingWindow(comp)
		sysPrefix := []byte("SYSTEM_ANCHOR: deterministic prefix instructions v1")
		toolSchema := []byte(`{"name":"read_file","parameters":{"path":"string"}}`)
		midTool1 := bytes.Repeat([]byte("MIDDLE_TURN_1_SCAN_LINE: symbol=ctxmmu\n"), 45)
		midTool2 := bytes.Repeat([]byte("MIDDLE_TURN_2_BUILD_LOG: ok unit pass\n"), 45)
		activeTurn := []byte("ACTIVE_RECENT_TOOL_OUTPUT: critical live diff")

		sw.AddPrefixSystem(sysPrefix)
		sw.AddPrefixTools(toolSchema)
		sw.AddUserTurn(1, []byte("scan tree"))
		sw.AddToolResult(1, "grep", midTool1)
		sw.AddAssistantTurn(2, []byte("running tests"))
		sw.AddToolResult(2, "go_test", midTool2)
		sw.AddAssistantTurn(3, []byte("analyzing failure"))
		sw.AddToolResult(4, "read_file", activeTurn)

		beforePages := sw.Pages()
		beforeTokens := sw.TotalTokens()
		maxCap := beforeTokens - 100 // triggers >= 85% Tier 2 compaction pressure
		if maxCap < 100 {
			maxCap = beforeTokens / 2
		}

		assess, report, err := sw.EnforceHeadroom(maxCap, ctxmmu.DefaultHeadroomPolicy())
		if err != nil {
			t.Fatalf("EnforceHeadroom: %v", err)
		}
		if assess.RecommendedAction != ctxmmu.ActionTier2Compaction {
			t.Fatalf("RecommendedAction = %q, want %q", assess.RecommendedAction, ctxmmu.ActionTier2Compaction)
		}
		if !report.PrefixWarm {
			t.Fatalf("expected VerifyPrefixWarmth=true after EnforceHeadroom")
		}
		if report.TombstonesCreated < 2 || report.TokensReclaimed <= 0 {
			t.Fatalf("expected middle tool tombstones & token reclamation, got report=%+v", report)
		}

		afterPages := sw.Pages()
		if !ctxmmu.VerifyPrefixWarmth(beforePages, afterPages) {
			t.Fatalf("prefix anchor mutated during EnforceHeadroom")
		}
		if !bytes.Equal(afterPages[0].Content, sysPrefix) || !bytes.Equal(afterPages[1].Content, toolSchema) {
			t.Fatalf("prefix bytes diverged from exact originals")
		}
		if len(afterPages) == 0 || !bytes.Equal(afterPages[len(afterPages)-1].Content, activeTurn) {
			t.Fatalf("active window latest turn was shed or altered")
		}

		blobCount, diskBytes, _ := store.Resident()
		if blobCount < 2 || diskBytes == 0 {
			t.Fatalf("expected paged-out payloads persisted on blobfs disk, got count=%d bytes=%d", blobCount, diskBytes)
		}

		var midRef string
		for i := range afterPages {
			if afterPages[i].Tombstone.Active {
				got, refErr := comp.ReFault(ctx, &afterPages[i])
				if refErr != nil {
					t.Fatalf("ReFault page %d: %v", i, refErr)
				}
				if afterPages[i].TurnIndex == 1 {
					midRef = afterPages[i].Tombstone.RefString()
					if !bytes.Equal(got, midTool1) {
						t.Fatalf("ReFault turn 1 payload mismatch")
					}
				} else if afterPages[i].TurnIndex == 2 {
					if !bytes.Equal(got, midTool2) {
						t.Fatalf("ReFault turn 2 payload mismatch")
					}
				}
			}
		}
		if midRef == "" {
			t.Fatalf("expected turn 1 tombstone CAS ref")
		}

		// Corrupt on-disk blob and ensure ReFault fails closed (ignores any in-memory fixture fallback).
		corruptBlobFileOnDisk(t, blobDir, midRef)
		for i := range afterPages {
			if afterPages[i].Tombstone.Active && afterPages[i].TurnIndex == 1 {
				_, corruptErr := comp.ReFault(ctx, &afterPages[i])
				if !errors.Is(corruptErr, ctxmmu.ErrCorruptSpillover) {
					t.Fatalf("ReFault after disk corruption err = %v, want ErrCorruptSpillover", corruptErr)
				}
			}
		}
	})

	t.Run("virtual_context_middle_out_shedding_and_nvme_pagein", func(t *testing.T) {
		vcDir := t.TempDir()
		vcStore, err := blobfs.New(vcDir)
		if err != nil {
			t.Fatalf("blobfs.New(vcDir): %v", err)
		}
		t.Cleanup(func() { _ = vcStore.Close() })

		vc, err := ctxmmu.NewVirtualContextWithOptions(ctxmmu.VirtualContextConfig{
			RecentTurns: 2,
			HiCache: ctxmmu.HiCacheTierOptions{
				Mode:        ctxmmu.HiCacheHostModeCache,
				FixedBytes:  1536, // force host RAM CAS eviction to blobfs once total CAS > 1.5KiB
				WritePolicy: ctxmmu.HiCacheWriteThrough,
			},
			DiskStore:              vcStore,
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("NewVirtualContextWithOptions: %v", err)
		}

		vc.AddSystemInstructions([]byte("IMMUTABLE_SYSTEM_PROMPT_V1: stay truthful"))
		vc.AddUserConstraint([]byte("NEVER_MODIFY_PUBLIC_ABI"), true)

		initialProj := vc.ProjectView(0)
		frozenPrefix := append([]byte(nil), initialProj.PrefixBytes...)

		vc.AddNegativeFinding(1, "grep DeprecatedSymbol", []byte("ABSENT: zero occurrences in internal/ctxmmu"))

		toolPayloads := make(map[string][]byte)
		var coldDigest string
		for turn := 1; turn <= 6; turn++ {
			payload := bytes.Repeat([]byte(fmt.Sprintf("turn-%d-verbose-diagnostic-payload-row\n", turn)), 30)
			id := vc.AddToolOutput(turn, fmt.Sprintf("tool_%d", turn), payload)
			if id == 0 {
				t.Fatalf("AddToolOutput returned 0 id")
			}
			sum := sha256.Sum256(payload)
			d := hex.EncodeToString(sum[:])
			toolPayloads[d] = payload
			if turn == 2 {
				coldDigest = d
			}
		}
		if err := vc.LastSpillError(); err != nil {
			t.Fatalf("unexpected inline spill error: %v", err)
		}
		if vc.HostRAMBytes() > vc.HostMaxRAMBytes() {
			t.Fatalf("HostRAMBytes() = %d exceeded HostMaxRAMBytes() = %d", vc.HostRAMBytes(), vc.HostMaxRAMBytes())
		}

		// Project under tight token budget: middle tool outputs shed to digest cards,
		// immutable prefix stays byte-identical, negative finding and recent turns stay resident.
		unconstrained := vc.ProjectView(0)
		tightBudget := unconstrained.TotalTokens / 2
		proj, err := vc.SpillMiddleOutUnderBudget(tightBudget)
		if err != nil {
			t.Fatalf("SpillMiddleOutUnderBudget: %v", err)
		}
		if !bytes.Equal(frozenPrefix, proj.PrefixBytes) {
			t.Fatalf("prefix bytes drifted under middle-out budget pressure")
		}
		if proj.PagedOutCount == 0 {
			t.Fatalf("expected middle tool outputs to page out under budget %d", tightBudget)
		}
		if len(proj.NegativeFindings) != 1 || len(proj.PinnedConstraints) != 1 {
			t.Fatalf("zero-loss cells dropped: neg=%d pinned=%d", len(proj.NegativeFindings), len(proj.PinnedConstraints))
		}
		if !bytes.Contains(proj.RenderedBytes, []byte("ABSENT: zero occurrences in internal/ctxmmu")) {
			t.Fatalf("negative finding missing from projected context")
		}
		if !bytes.Contains(proj.RenderedBytes, []byte("turn-6-verbose-diagnostic-payload-row")) {
			t.Fatalf("most recent turn payload must remain resident in projection")
		}
		if vc.NVMeSpilledCount() < 6 {
			t.Fatalf("NVMeSpilledCount() = %d, want >= 6", vc.NVMeSpilledCount())
		}

		// Cold digest was evicted from RAM CAS -> PageIn faults it back from blobfs on demand.
		gotCold, err := vc.PageIn(coldDigest)
		if err != nil {
			t.Fatalf("PageIn cold middle tool output: %v", err)
		}
		if !bytes.Equal(gotCold, toolPayloads[coldDigest]) {
			t.Fatalf("demand PageIn payload mismatch")
		}
	})
}

func TestE2ESingleNodeGPUHostRAMToNVMeSpilloverAndPolicies(t *testing.T) {
	ctx := context.Background()

	t.Run("gpu_to_host_ram_to_nvme_write_through_demand_swapin", func(t *testing.T) {
		nvmeDir := t.TempDir()
		store, err := blobfs.New(nvmeDir)
		if err != nil {
			t.Fatalf("blobfs.New: %v", err)
		}
		t.Cleanup(func() { _ = store.Close() })

		// Build a pool with 4 GPU physical blocks, fixed host RAM budget = 1 page bytes,
		// forcing spilled pages beyond 1 page to cascade Host RAM -> blobfs NVMe.
		probeCfg := ctxmmu.KVPoolConfig{
			TokensPerPage:          4,
			NumLayers:              2,
			NumKVHeads:             2,
			HeadDim:                8,
			DType:                  ctxmmu.KVDTypeFP16,
			Topology:               ctxmmu.KVTopologyGQA,
			TotalPages:             4,
			HiCache:                ctxmmu.HiCacheTierOptions{Mode: ctxmmu.HiCacheHostModeCache, WritePolicy: ctxmmu.HiCacheWriteThrough},
			DiskStore:              store,
			EnableTransferChecksum: true,
		}
		pageBytes := int64(probeCfg.PageBytes())
		probeCfg.HiCache.FixedBytes = pageBytes // host RAM fits only 1 KV page!

		pool, err := ctxmmu.NewKVPool(probeCfg)
		if err != nil {
			t.Fatalf("NewKVPool: %v", err)
		}
		if pool.HostMaxBytes() != pageBytes {
			t.Fatalf("HostMaxBytes() = %d, want %d", pool.HostMaxBytes(), pageBytes)
		}

		if _, err := pool.CreateSequence("seq-cold"); err != nil {
			t.Fatalf("CreateSequence(seq-cold): %v", err)
		}
		if err := pool.AppendTokens("seq-cold", 12); err != nil { // 3 GPU blocks of 4 tokens each
			t.Fatalf("AppendTokens: %v", err)
		}
		wantK := make([][]byte, 3)
		wantV := make([][]byte, 3)
		for pageIdx := 0; pageIdx < 3; pageIdx++ {
			tokPos := pageIdx*4 + 1
			k := bytes.Repeat([]byte{byte(0x10 + pageIdx)}, 32)
			v := bytes.Repeat([]byte{byte(0xa0 + pageIdx)}, 32)
			wantK[pageIdx] = k
			wantV[pageIdx] = v
			if err := pool.WriteTokenKV("seq-cold", tokPos, 0, k, v); err != nil {
				t.Fatalf("WriteTokenKV(page=%d): %v", pageIdx, err)
			}
		}
		if pool.PhysicalBlocksAllocated() != 3 {
			t.Fatalf("PhysicalBlocksAllocated() = %d, want 3", pool.PhysicalBlocksAllocated())
		}

		// Spill all 3 pages from GPU -> host RAM -> blobfs NVMe, reclaiming GPU VRAM.
		for pageIdx := 0; pageIdx < 3; pageIdx++ {
			if err := pool.SpillBlock("seq-cold", pageIdx); err != nil {
				t.Fatalf("SpillBlock(page=%d): %v", pageIdx, err)
			}
		}
		if pool.PhysicalBlocksAllocated() != 0 {
			t.Fatalf("expected 0 GPU blocks after SpillBlock x3, got %d", pool.PhysicalBlocksAllocated())
		}
		if pool.SwapRAMBytes() > pool.HostMaxBytes() {
			t.Fatalf("SwapRAMBytes() = %d exceeds HostMaxBytes() = %d", pool.SwapRAMBytes(), pool.HostMaxBytes())
		}
		if pool.SwapNVMeCount() != 3 {
			t.Fatalf("SwapNVMeCount() = %d, want 3", pool.SwapNVMeCount())
		}

		// Reading/writing spilled page fails cleanly with ErrBlockSwapped.
		if _, _, err := pool.ReadTokenKV("seq-cold", 1, 0); !errors.Is(err, ctxmmu.ErrBlockSwapped) {
			t.Fatalf("ReadTokenKV on spilled page = %v, want ErrBlockSwapped", err)
		}
		if err := pool.WriteTokenKV("seq-cold", 1, 0, wantK[0], wantV[0]); !errors.Is(err, ctxmmu.ErrBlockSwapped) {
			t.Fatalf("WriteTokenKV on spilled page = %v, want ErrBlockSwapped", err)
		}

		// Prove freed GPU capacity is usable for a hot concurrent sequence using all 4 GPU pages.
		if _, err := pool.CreateSequence("seq-hot"); err != nil {
			t.Fatalf("CreateSequence(seq-hot): %v", err)
		}
		if err := pool.AppendTokens("seq-hot", 16); err != nil {
			t.Fatalf("AppendTokens(seq-hot) using freed GPU blocks: %v", err)
		}
		if pool.PhysicalBlocksAllocated() != 4 {
			t.Fatalf("PhysicalBlocksAllocated() = %d, want 4", pool.PhysicalBlocksAllocated())
		}
		if err := pool.ReleaseSequence("seq-hot"); err != nil {
			t.Fatalf("ReleaseSequence(seq-hot): %v", err)
		}

		// Demand SwapInBlock of evicted-to-NVMe page 0 restores exact GPU K/V bytes.
		if err := pool.SwapInBlock("seq-cold", 0); err != nil {
			t.Fatalf("SwapInBlock(page=0): %v", err)
		}
		gotK, gotV, err := pool.ReadTokenKV("seq-cold", 1, 0)
		if err != nil {
			t.Fatalf("ReadTokenKV after SwapInBlock: %v", err)
		}
		if !bytes.Equal(gotK, wantK[0]) || !bytes.Equal(gotV, wantV[0]) {
			t.Fatalf("demand SwapInBlock K/V mismatch")
		}
	})

	t.Run("hicache_write_back_and_buffer_only_policies", func(t *testing.T) {
		wbDir := t.TempDir()
		wbStore, err := blobfs.New(wbDir)
		if err != nil {
			t.Fatalf("blobfs.New(wbDir): %v", err)
		}
		t.Cleanup(func() { _ = wbStore.Close() })

		wbPool, err := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
			TokensPerPage:          4,
			NumLayers:              1,
			NumKVHeads:             1,
			HeadDim:                8,
			DType:                  ctxmmu.KVDTypeFP16,
			TotalPages:             4,
			HiCache:                ctxmmu.HiCacheTierOptions{Mode: ctxmmu.HiCacheHostModeCache, WritePolicy: ctxmmu.HiCacheWriteBack},
			DiskStore:              wbStore,
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("NewKVPool(write_back): %v", err)
		}
		_, _ = wbPool.CreateSequence("seq-wb")
		_ = wbPool.AppendTokens("seq-wb", 4)
		_ = wbPool.SpillBlock("seq-wb", 0)
		if wbPool.SwapNVMeCount() != 0 || wbPool.SwapRAMBytes() == 0 {
			t.Fatalf("write_back must stage in host RAM first (nvme=%d ram=%d)", wbPool.SwapNVMeCount(), wbPool.SwapRAMBytes())
		}
		flushed, err := wbPool.FlushSwapToNVMe(ctx)
		if err != nil || flushed != 1 || wbPool.SwapNVMeCount() != 1 {
			t.Fatalf("FlushSwapToNVMe got (%d, %v, nvme=%d), want (1, nil, 1)", flushed, err, wbPool.SwapNVMeCount())
		}

		// buffer_only + write_back resolves to write_through and releases transient host RAM after NVMe persist.
		boDir := t.TempDir()
		boStore, err := blobfs.New(boDir)
		if err != nil {
			t.Fatalf("blobfs.New(boDir): %v", err)
		}
		t.Cleanup(func() { _ = boStore.Close() })

		boPool, err := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
			TokensPerPage:          4,
			NumLayers:              1,
			NumKVHeads:             1,
			HeadDim:                8,
			DType:                  ctxmmu.KVDTypeFP16,
			TotalPages:             4,
			HiCache:                ctxmmu.HiCacheTierOptions{Mode: ctxmmu.HiCacheHostModeBufferOnly, WritePolicy: ctxmmu.HiCacheWriteBack},
			DiskStore:              boStore,
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("NewKVPool(buffer_only): %v", err)
		}
		if boPool.Tier().WritePolicy != ctxmmu.HiCacheWriteThrough || boPool.Tier().Ratio != ctxmmu.DefaultBufferOnlyHiCacheRatio {
			t.Fatalf("buffer_only resolved unexpectedly: %+v", boPool.Tier())
		}
		_, _ = boPool.CreateSequence("seq-bo")
		_ = boPool.AppendTokens("seq-bo", 4)
		wantBO := bytes.Repeat([]byte{0x5a}, 16)
		_ = boPool.WriteTokenKV("seq-bo", 2, 0, wantBO, wantBO)
		if err := boPool.SpillBlock("seq-bo", 0); err != nil {
			t.Fatalf("SpillBlock(buffer_only): %v", err)
		}
		if boPool.SwapRAMBytes() != 0 || boPool.SwapNVMeCount() != 1 {
			t.Fatalf("buffer_only must release host RAM after NVMe spill (ram=%d nvme=%d)", boPool.SwapRAMBytes(), boPool.SwapNVMeCount())
		}
		if err := boPool.SwapInBlock("seq-bo", 0); err != nil {
			t.Fatalf("SwapInBlock(buffer_only): %v", err)
		}
		gotK, gotV, err := boPool.ReadTokenKV("seq-bo", 2, 0)
		if err != nil || !bytes.Equal(gotK, wantBO) || !bytes.Equal(gotV, wantBO) {
			t.Fatalf("buffer_only demand SwapInBlock mismatch: err=%v", err)
		}
	})

	t.Run("tiered_prompt_cache_eviction_spillover_and_demand_restore", func(t *testing.T) {
		tcDir := t.TempDir()
		tcStore, err := blobfs.New(tcDir)
		if err != nil {
			t.Fatalf("blobfs.New(tcDir): %v", err)
		}
		t.Cleanup(func() { _ = tcStore.Close() })

		cache, err := ctxmmu.NewTieredPromptCacheWithOptions(ctxmmu.TieredCacheConfig{
			MaxEntries:             2,
			BytesPerTok:            4,
			DiskStore:              tcStore,
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("NewTieredPromptCacheWithOptions: %v", err)
		}

		sysBuf := ctxmmu.NewCacheBuffer(4, 4, 4)
		copy(sysBuf.Data, bytes.Repeat([]byte("S"), len(sysBuf.Data)))
		asst1Buf := ctxmmu.NewCacheBuffer(5, 5, 4)
		copy(asst1Buf.Data, bytes.Repeat([]byte("A"), len(asst1Buf.Data)))
		asst2Buf := ctxmmu.NewCacheBuffer(5, 5, 4)
		copy(asst2Buf.Data, bytes.Repeat([]byte("B"), len(asst2Buf.Data)))

		if _, err := cache.PutWithID("sys-1", ctxmmu.RoleSystem, []int{1, 2, 3, 4}, sysBuf); err != nil {
			t.Fatalf("Put sys-1: %v", err)
		}
		if _, err := cache.PutWithID("asst-1", ctxmmu.RoleAssistant, []int{10, 11, 12, 13, 14}, asst1Buf); err != nil {
			t.Fatalf("Put asst-1: %v", err)
		}
		if _, err := cache.PutWithID("asst-2", ctxmmu.RoleAssistant, []int{20, 21, 22, 23, 24}, asst2Buf); err != nil {
			t.Fatalf("Put asst-2: %v", err)
		}

		// RoleAssistant LRU ("asst-1") was evicted from RAM to blobfs while RoleSystem remained resident.
		if !cache.ContainsID("sys-1") || cache.ContainsID("asst-1") {
			t.Fatalf("expected sys-1 resident and asst-1 spilled out of RAM")
		}
		sp := cache.SpillStats()
		if sp.SpilledEntries == 0 || sp.SpilledTotal < 3 {
			t.Fatalf("expected spilled prompt entries in blobfs, got %+v", sp)
		}

		// Demand Get transparently restores evicted assistant entry from blobfs with intact buffer bytes.
		restored, ok := cache.Get([]int{10, 11, 12, 13, 14})
		if !ok || restored == nil || restored.Buffer == nil {
			t.Fatalf("expected demand Get of spilled assistant entry to succeed")
		}
		if !bytes.Equal(restored.Buffer.Data, bytes.Repeat([]byte("A"), len(restored.Buffer.Data))) {
			t.Fatalf("restored CacheBuffer bytes mismatch")
		}
		if sp := cache.SpillStats(); sp.DiskRecoveries != 1 {
			t.Fatalf("DiskRecoveries = %d, want 1", sp.DiskRecoveries)
		}
	})
}

func TestE2EBlobfsRestartRecoveryChecksumAndFailClosedCorruption(t *testing.T) {
	ctx := context.Background()

	t.Run("kv_pool_restart_recovery_and_fail_closed_corruption", func(t *testing.T) {
		dir := t.TempDir()
		store1, err := blobfs.New(dir)
		if err != nil {
			t.Fatalf("blobfs.New(1): %v", err)
		}

		pool1, err := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
			TokensPerPage:          4,
			NumLayers:              2,
			NumKVHeads:             2,
			HeadDim:                8,
			DType:                  ctxmmu.KVDTypeFP16,
			TotalPages:             6,
			DiskStore:              store1,
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("NewKVPool(1): %v", err)
		}
		if _, err := pool1.CreateSequence("seq-persist"); err != nil {
			t.Fatalf("CreateSequence: %v", err)
		}
		if err := pool1.AppendTokens("seq-persist", 8); err != nil {
			t.Fatalf("AppendTokens: %v", err)
		}
		k0 := bytes.Repeat([]byte{0x11}, 32)
		v0 := bytes.Repeat([]byte{0x22}, 32)
		k1 := bytes.Repeat([]byte{0x33}, 32)
		v1 := bytes.Repeat([]byte{0x44}, 32)
		if err := pool1.WriteTokenKV("seq-persist", 0, 0, k0, v0); err != nil {
			t.Fatalf("WriteTokenKV(0): %v", err)
		}
		if err := pool1.WriteTokenKV("seq-persist", 4, 1, k1, v1); err != nil {
			t.Fatalf("WriteTokenKV(1): %v", err)
		}
		if err := pool1.SpillBlock("seq-persist", 0); err != nil {
			t.Fatalf("SpillBlock(0): %v", err)
		}
		manifestDigest, err := pool1.SaveSequenceCheckpoint(ctx, "seq-persist")
		if err != nil {
			t.Fatalf("SaveSequenceCheckpoint: %v", err)
		}
		page1Digest := pool1.SwappedNVMeDigest("seq-persist", 0)
		_ = store1.Close()

		// Simulate process restart with fresh blobfs.Store and KVPool.
		store2, err := blobfs.New(dir)
		if err != nil {
			t.Fatalf("blobfs.New(2): %v", err)
		}
		t.Cleanup(func() { _ = store2.Close() })

		pool2, err := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
			TokensPerPage:          4,
			NumLayers:              2,
			NumKVHeads:             2,
			HeadDim:                8,
			DType:                  ctxmmu.KVDTypeFP16,
			TotalPages:             6,
			DiskStore:              store2,
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("NewKVPool(2): %v", err)
		}
		seq2, err := pool2.RecoverSequenceFromNVMe(ctx, store2, manifestDigest, true)
		if err != nil {
			t.Fatalf("RecoverSequenceFromNVMe: %v", err)
		}
		if len(seq2.PageTable) != 2 {
			t.Fatalf("recovered PageTable len = %d, want 2", len(seq2.PageTable))
		}
		if page1Digest == "" {
			page1Digest = pool2.SwappedNVMeDigest("seq-persist", 0)
		}

		// Demand page-in page 1 cleanly from disk.
		if err := pool2.SwapInBlock("seq-persist", 1); err != nil {
			t.Fatalf("SwapInBlock(1) after restart: %v", err)
		}
		gotK1, gotV1, err := pool2.ReadTokenKV("seq-persist", 4, 1)
		if err != nil || !bytes.Equal(gotK1, k1) || !bytes.Equal(gotV1, v1) {
			t.Fatalf("recovered page 1 K/V mismatch: err=%v", err)
		}

		// Fail-closed 1: checksum mismatch on demand SwapInBlock.
		if !pool2.CorruptSwapChecksumForTest("seq-persist", 0) {
			t.Fatalf("expected CorruptSwapChecksumForTest to locate page 0")
		}
		if err := pool2.SwapInBlock("seq-persist", 0); !errors.Is(err, ctxmmu.ErrKVTransferChecksumMismatch) {
			t.Fatalf("SwapInBlock after checksum tamper = %v, want ErrKVTransferChecksumMismatch", err)
		}

		// Fail-closed 2: on-disk blob byte corruption on restart recovery.
		pool3, err := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
			TokensPerPage:          4,
			NumLayers:              2,
			NumKVHeads:             2,
			HeadDim:                8,
			DType:                  ctxmmu.KVDTypeFP16,
			TotalPages:             6,
			DiskStore:              store2,
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("NewKVPool(3): %v", err)
		}
		corruptBlobFileOnDisk(t, dir, page1Digest)
		if _, err := pool3.RecoverSequenceFromNVMe(ctx, store2, manifestDigest, true); err != nil {
			t.Fatalf("cold manifest load should still succeed before corrupted page demand fault: %v", err)
		}
		if err := pool3.SwapInBlock("seq-persist", 0); !errors.Is(err, ctxmmu.ErrCorruptSpillover) {
			t.Fatalf("SwapInBlock after on-disk corruption = %v, want ErrCorruptSpillover", err)
		}

		// Fail-closed 3: tampered KVTransferChecksum in manifest fails RecoverSequenceFromNVMe immediately.
		pool4, _ := ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
			TokensPerPage: 4, NumLayers: 1, NumKVHeads: 1, HeadDim: 8, TotalPages: 4,
			DiskStore: store2, EnableTransferChecksum: true,
		})
		var rawManifest map[string]any
		mPath := findBlobFileOnDisk(t, dir, manifestDigest)
		mBytes, _ := os.ReadFile(mPath)
		if err := json.Unmarshal(mBytes, &rawManifest); err != nil {
			t.Fatalf("Unmarshal manifest: %v", err)
		}
		rawManifest["transfer_checksum"] = map[string]any{"adler32": uint32(123456), "pages": 6}
		tamperedBytes, _ := json.Marshal(rawManifest)
		tamperedRef, err := store2.PageOut(ctx, abi.Ref{Kind: abi.RefInline, Inline: tamperedBytes, Len: int64(len(tamperedBytes))})
		if err != nil {
			t.Fatalf("PageOut tampered manifest: %v", err)
		}
		if _, err := pool4.RecoverSequenceFromNVMe(ctx, store2, tamperedRef.Digest, true); !errors.Is(err, ctxmmu.ErrKVTransferChecksumMismatch) {
			t.Fatalf("RecoverSequenceFromNVMe with tampered manifest checksum = %v, want ErrKVTransferChecksumMismatch", err)
		}
	})

	t.Run("virtual_context_restart_and_fail_closed_corruption", func(t *testing.T) {
		dir := t.TempDir()
		store1, err := blobfs.New(dir)
		if err != nil {
			t.Fatalf("blobfs.New: %v", err)
		}

		vc1, err := ctxmmu.NewVirtualContextWithOptions(ctxmmu.VirtualContextConfig{
			RecentTurns:            1,
			DiskStore:              store1,
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("NewVirtualContextWithOptions: %v", err)
		}
		vc1.AddSystemInstructions([]byte("SYS_PROMPT_PERSISTED"))
		vc1.AddNegativeFinding(1, "check secret", []byte("NOT_FOUND"))
		toolBody := bytes.Repeat([]byte("persisted tool output line\n"), 20)
		vc1.AddToolOutput(1, "read_file", toolBody)
		toolSum := sha256.Sum256(toolBody)
		toolDigest := hex.EncodeToString(toolSum[:])

		snapDigest, err := vc1.SaveSnapshotToDisk(ctx)
		if err != nil {
			t.Fatalf("SaveSnapshotToDisk: %v", err)
		}
		_ = store1.Close()

		store2, err := blobfs.New(dir)
		if err != nil {
			t.Fatalf("blobfs.New(2): %v", err)
		}
		t.Cleanup(func() { _ = store2.Close() })

		vc2, err := ctxmmu.RecoverVirtualContextFromDisk(ctx, store2, snapDigest, ctxmmu.VirtualContextConfig{
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("RecoverVirtualContextFromDisk: %v", err)
		}
		got, err := vc2.PageIn(toolDigest)
		if err != nil {
			t.Fatalf("vc2.PageIn after restart: %v", err)
		}
		if !bytes.Equal(got, toolBody) {
			t.Fatalf("vc2.PageIn content mismatch")
		}

		// Reopen cleanly, corrupt on-disk tool blob, ensure PageIn fails closed.
		corruptBlobFileOnDisk(t, dir, toolDigest)
		vc3, err := ctxmmu.RecoverVirtualContextFromDisk(ctx, store2, snapDigest, ctxmmu.VirtualContextConfig{
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("RecoverVirtualContextFromDisk(vc3): %v", err)
		}
		if _, err := vc3.PageIn(toolDigest); !errors.Is(err, ctxmmu.ErrCorruptSpillover) {
			t.Fatalf("vc3.PageIn after on-disk corruption = %v, want ErrCorruptSpillover", err)
		}
	})

	t.Run("virtual_context_middle_out_shed_then_restart_recovery", func(t *testing.T) {
		dir := t.TempDir()
		store1, err := blobfs.New(dir)
		if err != nil {
			t.Fatalf("blobfs.New(1): %v", err)
		}

		vc1, err := ctxmmu.NewVirtualContextWithOptions(ctxmmu.VirtualContextConfig{
			RecentTurns:            1,
			DiskStore:              store1,
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("NewVirtualContextWithOptions: %v", err)
		}
		vc1.AddSystemInstructions([]byte("SYS_PROMPT_SHED_RESTART_V1"))
		vc1.AddNegativeFinding(1, "verify no leak", []byte("CLEAN: zero secrets"))
		midToolBody := bytes.Repeat([]byte("middle-turn-shed-before-snapshot-payload\n"), 25)
		vc1.AddToolOutput(1, "read_file", midToolBody)
		vc1.AddToolOutput(2, "grep", []byte("recent active turn snippet"))
		midSum := sha256.Sum256(midToolBody)
		midDigest := hex.EncodeToString(midSum[:])

		unconstrained := vc1.ProjectView(0)
		proj1, err := vc1.SpillMiddleOutUnderBudget(unconstrained.TotalTokens / 2)
		if err != nil {
			t.Fatalf("SpillMiddleOutUnderBudget: %v", err)
		}
		if proj1.PagedOutCount == 0 {
			t.Fatalf("expected middle cell paged out before snapshot")
		}
		snapDigest, err := vc1.SaveSnapshotToDisk(ctx)
		if err != nil {
			t.Fatalf("SaveSnapshotToDisk after SpillMiddleOutUnderBudget: %v", err)
		}
		_ = store1.Close()

		store2, err := blobfs.New(dir)
		if err != nil {
			t.Fatalf("blobfs.New(2): %v", err)
		}
		t.Cleanup(func() { _ = store2.Close() })

		vc2, err := ctxmmu.RecoverVirtualContextFromDisk(ctx, store2, snapDigest, ctxmmu.VirtualContextConfig{
			EnableTransferChecksum: true,
		})
		if err != nil {
			t.Fatalf("RecoverVirtualContextFromDisk after middle-out shed: %v", err)
		}
		// Recovered PageIn must fault original tool output from blobfs, NOT digest card or ErrCorruptSpillover.
		got, err := vc2.PageIn(midDigest)
		if err != nil {
			t.Fatalf("vc2.PageIn(midDigest) after restart: %v", err)
		}
		if !bytes.Equal(got, midToolBody) {
			t.Fatalf("vc2.PageIn(midDigest) returned wrong bytes (len=%d want=%d)", len(got), len(midToolBody))
		}
		// Recovered projection still preserves prefix and digest card without bloating context.
		proj2 := vc2.ProjectView(unconstrained.TotalTokens / 2)
		if !bytes.Equal(proj2.PrefixBytes, proj1.PrefixBytes) {
			t.Fatalf("prefix bytes diverged across middle-out shed restart recovery")
		}
		if !bytes.Contains(proj2.RenderedBytes, []byte("digest=sha256:"+midDigest)) {
			t.Fatalf("expected digest card to remain preserved in restarted projection")
		}
	})

	t.Run("tiered_cache_restart_and_fail_closed_corruption", func(t *testing.T) {
		dir := t.TempDir()
		store1, err := blobfs.New(dir)
		if err != nil {
			t.Fatalf("blobfs.New: %v", err)
		}
		cfg := ctxmmu.TieredCacheConfig{
			MaxEntries:             4,
			BytesPerTok:            4,
			DiskStore:              store1,
			EnableTransferChecksum: true,
		}
		c1, err := ctxmmu.NewTieredPromptCacheWithOptions(cfg)
		if err != nil {
			t.Fatalf("NewTieredPromptCacheWithOptions: %v", err)
		}
		buf := ctxmmu.NewCacheBuffer(4, 4, 4)
		copy(buf.Data, []byte("0123456789abcdef"))
		if _, err := c1.PutWithID("prompt-restart", ctxmmu.RoleUser, []int{101, 102, 103, 104}, buf); err != nil {
			t.Fatalf("PutWithID: %v", err)
		}
		manifestDigest, err := c1.SaveManifestToDisk(ctx)
		if err != nil {
			t.Fatalf("SaveManifestToDisk: %v", err)
		}
		_ = store1.Close()

		store2, err := blobfs.New(dir)
		if err != nil {
			t.Fatalf("blobfs.New(2): %v", err)
		}
		t.Cleanup(func() { _ = store2.Close() })

		c2, err := ctxmmu.RecoverTieredPromptCacheFromDisk(ctx, store2, cfg, manifestDigest)
		if err != nil {
			t.Fatalf("RecoverTieredPromptCacheFromDisk: %v", err)
		}
		restored, err := c2.RestoreByID("prompt-restart")
		if err != nil || restored == nil || !bytes.Equal(restored.Buffer.Data, []byte("0123456789abcdef")) {
			t.Fatalf("RestoreByID after restart: restored=%+v err=%v", restored, err)
		}

		// Corrupt persisted prompt entry blob (found via manifest) and verify RestoreByID fails closed.
		c3, err := ctxmmu.RecoverTieredPromptCacheFromDisk(ctx, store2, cfg, manifestDigest)
		if err != nil {
			t.Fatalf("RecoverTieredPromptCacheFromDisk(c3): %v", err)
		}
		mPath := findBlobFileOnDisk(t, dir, manifestDigest)
		mBytes, _ := os.ReadFile(mPath)
		var parsedManifest struct {
			Spilled []struct {
				Digest string `json:"digest"`
			} `json:"spilled"`
		}
		if err := json.Unmarshal(mBytes, &parsedManifest); err != nil || len(parsedManifest.Spilled) == 0 {
			t.Fatalf("decode manifest for corruption setup: err=%v len=%d", err, len(parsedManifest.Spilled))
		}
		corruptBlobFileOnDisk(t, dir, parsedManifest.Spilled[0].Digest)
		if _, err := c3.RestoreByID("prompt-restart"); !errors.Is(err, ctxmmu.ErrCorruptSpillover) {
			t.Fatalf("RestoreByID after on-disk corruption = %v, want ErrCorruptSpillover", err)
		}
		if c3.SpillStats().CorruptionFailures == 0 {
			t.Fatalf("expected CorruptionFailures counter increment on corrupt recovery")
		}
	})
}
