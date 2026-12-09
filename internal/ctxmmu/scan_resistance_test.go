package ctxmmu

import (
	"fmt"
	"testing"
)

type scanResidencyBacking struct{}

func (scanResidencyBacking) Load(layer, expert int) (ExpertDescriptor, bool) {
	return ExpertDescriptor{Layer: layer, Expert: expert, Bytes: 1}, true
}

func TestScanResistantExpertResidencyKeepsHotSet(t *testing.T) {
	cases := []struct {
		name    string
		scan    bool
		wantHot int
	}{
		{name: "lru", scan: false, wantHot: 0},
		{name: "s3fifo", scan: true, wantHot: 7},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, err := NewExpertResidencyPolicy(ExpertResidencyOptions{
				HotBytes:       16,
				TransientBytes: 16,
				ScanResistant:  tc.scan,
			}, scanResidencyBacking{})
			if err != nil {
				t.Fatalf("NewExpertResidencyPolicy: %v", err)
			}
			for round := 0; round < 5; round++ {
				for e := 0; e < 8; e++ {
					if _, ok := p.Decode(0, e); !ok {
						t.Fatalf("hot decode layer 0 expert %d refused", e)
					}
				}
			}
			for e := 100; e < 500; e++ {
				p.Decode(1, e)
			}
			hot := 0
			for e := 0; e < 8; e++ {
				if p.Tier(0, e) == TierResident {
					hot++
				}
			}
			if tc.scan && hot < tc.wantHot || !tc.scan && hot != tc.wantHot {
				t.Fatalf("after one-shot scan: %d of 8 hot experts resident, want %d", hot, tc.wantHot)
			}
			if got := p.Stats().ResidentBytes; got > 16 {
				t.Fatalf("resident bytes %d exceed the 16-byte hot budget", got)
			}
		})
	}
}

func TestScanResistantPagedStoreKeepsHotSet(t *testing.T) {
	const maxBytes, maxEntries, bodyLen = 160, 16, 10
	body := make([]byte, bodyLen)
	cases := []struct {
		name    string
		store   *PagedStore
		wantHot int
	}{
		{name: "lru", store: NewPagedStore(maxBytes, maxEntries), wantHot: 0},
		{name: "s3fifo", store: NewScanResistantPagedStore(maxBytes, maxEntries), wantHot: 5},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := tc.store
			for i := 0; i < 5; i++ {
				s.Stage(fmt.Sprintf("hot-%d", i), body)
			}
			for round := 0; round < 5; round++ {
				for i := 0; i < 5; i++ {
					if _, ok := s.Get(fmt.Sprintf("hot-%d", i)); !ok {
						t.Fatalf("hot-%d missing before scan", i)
					}
				}
			}
			for i := 0; i < 400; i++ {
				s.Stage(fmt.Sprintf("scan-%d", i), body)
			}
			hot := 0
			for i := 0; i < 5; i++ {
				if _, ok := s.entries[fmt.Sprintf("hot-%d", i)]; ok {
					hot++
				}
			}
			if hot != tc.wantHot {
				t.Fatalf("after one-shot scan: %d of 5 hot bodies resident, want %d", hot, tc.wantHot)
			}
			if s.Len() > maxEntries || s.Bytes() > maxBytes {
				t.Fatalf("store holds %d entries / %d bytes, over the %d / %d bound", s.Len(), s.Bytes(), maxEntries, maxBytes)
			}
		})
	}
}

func TestScanResistantPagedStorePinnedBodySurvivesScan(t *testing.T) {
	s := NewScanResistantPagedStore(160, 16)
	body := make([]byte, 10)
	s.Stage("pinned", body)
	s.Pin("pinned")
	for i := 0; i < 400; i++ {
		s.Stage(fmt.Sprintf("scan-%d", i), body)
	}
	if _, ok := s.entries["pinned"]; !ok {
		t.Fatal("pinned body evicted by a one-shot scan")
	}
	s.Unpin("pinned")
	if s.Len() > 16 || s.Bytes() > 160 {
		t.Fatalf("after unpin store holds %d entries / %d bytes", s.Len(), s.Bytes())
	}
}
