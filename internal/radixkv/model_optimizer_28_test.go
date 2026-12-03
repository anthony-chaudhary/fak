package radixkv

import (
	"bytes"
	"testing"
)

func TestModelOptimizer28FusedKVAppendSliceMerge(t *testing.T) {
	layout := FusedKVLayout{
		NumLayers:    2,
		NumKVHeads:   2,
		HeadDim:      4,
		MaxSeqLen:    8,
		ElementBytes: 1,
	}
	tokBytes := layout.TokenBytes() // 8 bytes per token
	kCache := make([]byte, layout.TotalBytes())
	vCache := make([]byte, layout.TotalBytes())

	keys := make([]byte, 3*tokBytes)
	vals := make([]byte, 3*tokBytes)
	for i := range keys {
		keys[i] = byte(10 + i)
		vals[i] = byte(100 + i)
	}

	stats, err := ApplyFusedKVAppend(kCache, vCache, layout, 1, FusedKVAppendBatch{
		SeqPositions: []int{0, 5, 2}, // index 1 is masked out
		ActiveMask:   []bool{true, false, true},
		Keys:         keys,
		Values:       vals,
	})
	if err != nil {
		t.Fatalf("ApplyFusedKVAppend failed: %v", err)
	}
	if stats.WrittenTokens != 2 || stats.SkippedTokens != 1 {
		t.Fatalf("stats = %+v, want Written=2 Skipped=1", stats)
	}

	// Masked slot 5 must remain zero.
	off5, _ := layout.TokenOffset(1, 5)
	if !bytes.Equal(kCache[off5:off5+tokBytes], make([]byte, tokBytes)) {
		t.Fatalf("masked slot 5 was modified")
	}

	kSlice, vSlice, err := SliceFusedKVContext(kCache, vCache, layout, 1, 2, 1)
	if err != nil {
		t.Fatalf("SliceFusedKVContext failed: %v", err)
	}
	if !bytes.Equal(kSlice, keys[2*tokBytes:3*tokBytes]) || !bytes.Equal(vSlice, vals[2*tokBytes:3*tokBytes]) {
		t.Fatalf("slice mismatch for token 2")
	}

	dstK := make([]byte, layout.TotalBytes())
	dstV := make([]byte, layout.TotalBytes())
	if err := MergeFusedKVContexts(dstK, dstV, kCache, vCache, layout, 1, 0, 4, 3); err != nil {
		t.Fatalf("MergeFusedKVContexts failed: %v", err)
	}
	off4, _ := layout.TokenOffset(1, 4)
	if !bytes.Equal(dstK[off4:off4+tokBytes], keys[:tokBytes]) {
		t.Fatalf("merged slot 4 mismatch")
	}
}

func TestModelOptimizer28Errors(t *testing.T) {
	layout := FusedKVLayout{NumLayers: 1, NumKVHeads: 1, HeadDim: 4, MaxSeqLen: 4, ElementBytes: 1}
	k := make([]byte, layout.TotalBytes())
	v := make([]byte, layout.TotalBytes())

	if _, err := ApplyFusedKVAppend(k, v, layout, 0, FusedKVAppendBatch{
		SeqPositions: []int{4}, // out of bounds
		Keys:         make([]byte, layout.TokenBytes()),
		Values:       make([]byte, layout.TokenBytes()),
	}); err == nil {
		t.Fatalf("expected out-of-bounds seqPos error")
	}
}
