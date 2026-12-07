package compute

import (
	"math"
	"sync"
	"testing"
)

func TestHotPathNext100Bug59_APUKVCacheRegionReleaseAndRace(t *testing.T) {
	mgr, err := NewAPUUnifiedMemoryManager(APUTopologyInfo{
		IsUnifiedTopology: true,
		UnifiedDRAMBytes:  4096,
	})
	if err != nil {
		t.Fatalf("NewAPUUnifiedMemoryManager: %v", err)
	}

	cfg := APUKVCacheConfig{
		NumLayers:    1,
		NumHeads:     1,
		HeadDim:      4,
		MaxTokens:    4,
		BytesPerElem: 2,
		BatchSize:    1,
	}

	kv, err := AllocateUnifiedKVCache(mgr, cfg)
	if err != nil {
		t.Fatalf("AllocateUnifiedKVCache: %v", err)
	}
	if err := kv.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}

	if err := kv.WritePromptTokenKV(0, false, 0, make([]byte, 8)); err == nil {
		t.Fatal("WritePromptTokenKV succeeded after Release")
	}
	if err := kv.GPUReadTokenKV(0, false, 0, make([]byte, 8)); err == nil {
		t.Fatal("GPUReadTokenKV succeeded after Release")
	}
	if err := kv.WritePromptSequenceKV(0, false, 0, [][]byte{make([]byte, 8)}); err == nil {
		t.Fatal("WritePromptSequenceKV succeeded after Release")
	}
	if _, err := kv.GPUReadSequenceKV(0, false, 0, 1); err == nil {
		t.Fatal("GPUReadSequenceKV succeeded after Release")
	}

	for iter := 0; iter < 8; iter++ {
		concurrentKV, err := AllocateUnifiedKVCache(mgr, cfg)
		if err != nil {
			t.Fatalf("AllocateUnifiedKVCache iter %d: %v", iter, err)
		}

		start := make(chan struct{})
		var wg sync.WaitGroup
		for w := 0; w < 4; w++ {
			wg.Add(1)
			go func(worker int) {
				defer wg.Done()
				<-start
				payload := make([]byte, 8)
				switch worker % 4 {
				case 0:
					_ = concurrentKV.WritePromptTokenKV(0, false, 0, payload)
				case 1:
					_ = concurrentKV.GPUReadTokenKV(0, false, 0, payload)
				case 2:
					_ = concurrentKV.WritePromptSequenceKV(0, false, 1, [][]byte{payload})
				case 3:
					_, _ = concurrentKV.GPUReadSequenceKV(0, false, 1, 1)
				}
			}(w)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			if releaseErr := concurrentKV.Release(); releaseErr != nil {
				t.Errorf("concurrent Release: %v", releaseErr)
			}
		}()

		close(start)
		wg.Wait()
	}
}

func TestHotPathNext100Bug60_APUUnifiedBufferSliceOverflow(t *testing.T) {
	mgr, err := NewAPUUnifiedMemoryManager(APUTopologyInfo{
		IsUnifiedTopology: true,
		UnifiedDRAMBytes:  4096,
	})
	if err != nil {
		t.Fatalf("NewAPUUnifiedMemoryManager: %v", err)
	}

	buf, err := mgr.Allocate(64, APUDefaultAllocFlags)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	defer func() {
		if freeErr := mgr.Free(buf); freeErr != nil {
			t.Errorf("Free: %v", freeErr)
		}
	}()

	if _, err := buf.Slice(math.MaxUint64-4, 10); err == nil {
		t.Fatal("Slice accepted uint64-wrapping offset+length")
	}
	if _, err := buf.Slice(32, math.MaxUint64-16); err == nil {
		t.Fatal("Slice accepted uint64-wrapping length")
	}
	if _, err := buf.Slice(0, math.MaxUint64); err == nil {
		t.Fatal("Slice accepted max uint64 length")
	}
	if _, err := buf.Slice(65, 0); err == nil {
		t.Fatal("Slice accepted offset past buffer size")
	}
	if _, err := buf.Slice(64, 1); err == nil {
		t.Fatal("Slice accepted length past buffer end")
	}

	emptyEnd, err := buf.Slice(64, 0)
	if err != nil || len(emptyEnd) != 0 {
		t.Fatalf("Slice(64, 0) = (%d bytes, %v), want (0 bytes, nil)", len(emptyEnd), err)
	}
	const validLen = 48
	valid, err := buf.Slice(16, validLen)
	if err != nil || len(valid) != validLen {
		t.Fatalf("Slice(16, 48) = (%d bytes, %v), want (48 bytes, nil)", len(valid), err)
	}
}
