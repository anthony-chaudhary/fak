package model

import "testing"

type scanBlockStore struct{}

func (scanBlockStore) Prefetch(layer int, blockIDs []int) error { return nil }

func (scanBlockStore) GetBlock(layer, blockID int) ([]byte, error) {
	return []byte{byte(blockID)}, nil
}

func (scanBlockStore) EvictHot(layer, blockID int) {}

func (scanBlockStore) Close() error { return nil }

func TestMiniMaxM4AsyncMFlashKVScanResistantKeepsHotSet(t *testing.T) {
	const capacity, hot, scan = 16, 8, 400
	for _, tc := range []struct {
		name    string
		newKV   func() (*AsyncMFlashKV, error)
		wantHot int
	}{
		{name: "lru", newKV: func() (*AsyncMFlashKV, error) { return NewAsyncKVPrefetcher(scanBlockStore{}, capacity) }, wantHot: 0},
		{name: "s3fifo", newKV: func() (*AsyncMFlashKV, error) { return NewScanResistantAsyncKVPrefetcher(scanBlockStore{}, capacity) }, wantHot: hot - 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, err := tc.newKV()
			if err != nil {
				t.Fatalf("constructor: %v", err)
			}
			defer a.Close()
			for round := 0; round < 5; round++ {
				for b := 0; b < hot; b++ {
					if _, err := a.WaitAndGetBlock(0, b); err != nil {
						t.Fatalf("hot block %d: %v", b, err)
					}
				}
			}
			for b := hot; b < hot+scan; b++ {
				if _, err := a.WaitAndGetBlock(0, b); err != nil {
					t.Fatalf("scan block %d: %v", b, err)
				}
			}
			resident := 0
			a.mu.Lock()
			for b := 0; b < hot; b++ {
				if _, ok := a.hot[mflashKey(0, b)]; ok {
					resident++
				}
			}
			a.mu.Unlock()
			if resident < tc.wantHot || (tc.name == "lru" && resident != tc.wantHot) {
				t.Fatalf("after one-shot scan: %d of %d hot blocks resident, want %d", resident, hot, tc.wantHot)
			}
			if n := a.HotLen(); n > capacity {
				t.Fatalf("HotLen %d exceeds capacity %d", n, capacity)
			}
		})
	}
}
