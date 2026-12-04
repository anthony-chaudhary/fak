package model

import (
	"reflect"
	"slices"
	"testing"
)

// fak-test:justify why=contract when=changed:internal/model/paged_read_window.go
// fak-test:runtime fast est=10ms lane=default
func TestPagedReadWindowUnvisitedBackingAndTail(t *testing.T) {
	cfg := pagedTestCfg()
	for _, raw := range []bool{false, true} {
		p := NewPagedKVPool(cfg, 4)
		if raw {
			p = NewPagedKVPoolWithRaw(cfg, 4)
		}
		s := p.NewSequence()
		for pos := 0; pos < 5; pos++ {
			k, v := pagedTokenKV(p, pos)
			if raw {
				s.AppendRaw(k, k, v)
			} else {
				s.Append(k, v)
			}
		}
		if !s.TryReserveBlocks(2) {
			t.Fatal("reserve")
		}
		want := s.ToKVCache(cfg)
		got, r := s.ToKVCacheWithPageReads(cfg)
		if !reflect.DeepEqual(got.K, want.K) || !reflect.DeepEqual(got.V, want.V) || !reflect.DeepEqual(got.Kraw, want.Kraw) {
			t.Fatal("cache changed")
		}
		if !slices.Equal(r.OwnedBlockIDs, []int{0, 1, 2, 3}) || !slices.Equal(r.ReadBlockIDs, []int{0, 1}) {
			t.Fatalf("backing identities %+v", r)
		}
		payload := int64(5*p.nLayers*p.planes*p.stride) * 4
		if r.UniqueBytesRead != payload || r.PayloadBytesRead != payload || r.BytesPerBlock != int64(p.blockFloats())*4 {
			t.Fatalf("payload %+v", r)
		}
		s.Free()
	}
}
