package radixkv

import "fmt"

// FusedKVLayout defines the contiguous/paged buffer contract for fused K/V append
// and context slice/merge operations.
type FusedKVLayout struct {
	NumLayers    int
	NumKVHeads   int
	HeadDim      int
	MaxSeqLen    int
	ElementBytes int
}

// Validate checks that all layout dimensions are strictly positive.
func (l FusedKVLayout) Validate() error {
	if l.NumLayers <= 0 || l.NumKVHeads <= 0 || l.HeadDim <= 0 || l.MaxSeqLen <= 0 || l.ElementBytes <= 0 {
		return fmt.Errorf("fused kv layout: all dimensions must be > 0, got %+v", l)
	}
	return nil
}

// TokenBytes returns the byte size of one token across all KV heads for one tensor (K or V).
func (l FusedKVLayout) TokenBytes() int {
	return l.NumKVHeads * l.HeadDim * l.ElementBytes
}

// LayerBytes returns the byte size of one layer for one tensor (K or V).
func (l FusedKVLayout) LayerBytes() int {
	return l.MaxSeqLen * l.TokenBytes()
}

// TotalBytes returns the total byte size of K (or V) across all layers.
func (l FusedKVLayout) TotalBytes() int {
	return l.NumLayers * l.LayerBytes()
}

// TokenOffset returns the byte offset for (layer, seqPos) within a K or V cache buffer.
func (l FusedKVLayout) TokenOffset(layer, seqPos int) (int, error) {
	if err := l.Validate(); err != nil {
		return 0, err
	}
	if layer < 0 || layer >= l.NumLayers {
		return 0, fmt.Errorf("fused kv offset: layer %d out of [0,%d)", layer, l.NumLayers)
	}
	if seqPos < 0 || seqPos >= l.MaxSeqLen {
		return 0, fmt.Errorf("fused kv offset: seqPos %d out of [0,%d)", seqPos, l.MaxSeqLen)
	}
	return layer*l.LayerBytes() + seqPos*l.TokenBytes(), nil
}

// FusedKVAppendBatch holds one batch of K/V tokens to append with optional masking.
type FusedKVAppendBatch struct {
	SeqPositions []int
	ActiveMask   []bool
	Keys         []byte
	Values       []byte
}

// FusedKVAppendStats reports how many tokens were written vs masked out.
type FusedKVAppendStats struct {
	WrittenTokens int
	SkippedTokens int
}

// ApplyFusedKVAppend performs a masked, fused K+V cache append for a single layer.
func ApplyFusedKVAppend(kCache, vCache []byte, layout FusedKVLayout, layer int, batch FusedKVAppendBatch) (FusedKVAppendStats, error) {
	if err := layout.Validate(); err != nil {
		return FusedKVAppendStats{}, err
	}
	if len(kCache) < layout.TotalBytes() || len(vCache) < layout.TotalBytes() {
		return FusedKVAppendStats{}, fmt.Errorf("fused kv append: cache buffers too small (k=%d, v=%d, need=%d)", len(kCache), len(vCache), layout.TotalBytes())
	}

	n := len(batch.SeqPositions)
	if len(batch.ActiveMask) != 0 && len(batch.ActiveMask) != n {
		return FusedKVAppendStats{}, fmt.Errorf("fused kv append: ActiveMask len %d != SeqPositions len %d", len(batch.ActiveMask), n)
	}
	tokBytes := layout.TokenBytes()
	if len(batch.Keys) != n*tokBytes || len(batch.Values) != n*tokBytes {
		return FusedKVAppendStats{}, fmt.Errorf("fused kv append: key/val byte len (%d,%d) != %d", len(batch.Keys), len(batch.Values), n*tokBytes)
	}

	var stats FusedKVAppendStats
	for i, pos := range batch.SeqPositions {
		if len(batch.ActiveMask) > 0 && !batch.ActiveMask[i] {
			stats.SkippedTokens++
			continue
		}
		dstOff, err := layout.TokenOffset(layer, pos)
		if err != nil {
			return FusedKVAppendStats{}, err
		}
		srcOff := i * tokBytes
		copy(kCache[dstOff:dstOff+tokBytes], batch.Keys[srcOff:srcOff+tokBytes])
		copy(vCache[dstOff:dstOff+tokBytes], batch.Values[srcOff:srcOff+tokBytes])
		stats.WrittenTokens++
	}
	return stats, nil
}

// SliceFusedKVContext extracts [start, start+count) from one layer of K and V caches.
func SliceFusedKVContext(srcK, srcV []byte, layout FusedKVLayout, layer, start, count int) ([]byte, []byte, error) {
	if count < 0 {
		return nil, nil, fmt.Errorf("fused kv slice: count %d < 0", count)
	}
	if err := layout.Validate(); err != nil {
		return nil, nil, err
	}
	if len(srcK) < layout.TotalBytes() || len(srcV) < layout.TotalBytes() {
		return nil, nil, fmt.Errorf("fused kv slice: cache buffers too small")
	}
	if count == 0 {
		return nil, nil, nil
	}
	startOff, err := layout.TokenOffset(layer, start)
	if err != nil {
		return nil, nil, err
	}
	if _, err := layout.TokenOffset(layer, start+count-1); err != nil {
		return nil, nil, err
	}
	nBytes := count * layout.TokenBytes()
	kOut := make([]byte, nBytes)
	vOut := make([]byte, nBytes)
	copy(kOut, srcK[startOff:startOff+nBytes])
	copy(vOut, srcV[startOff:startOff+nBytes])
	return kOut, vOut, nil
}

// MergeFusedKVContexts copies count tokens from src[srcStart..] into dst[dstStart..] for one layer.
func MergeFusedKVContexts(dstK, dstV, srcK, srcV []byte, layout FusedKVLayout, layer, srcStart, dstStart, count int) error {
	if count < 0 {
		return fmt.Errorf("fused kv merge: count %d < 0", count)
	}
	if count == 0 {
		return layout.Validate()
	}
	kSlice, vSlice, err := SliceFusedKVContext(srcK, srcV, layout, layer, srcStart, count)
	if err != nil {
		return err
	}
	if len(dstK) < layout.TotalBytes() || len(dstV) < layout.TotalBytes() {
		return fmt.Errorf("fused kv merge: dst buffers too small")
	}
	dstOff, err := layout.TokenOffset(layer, dstStart)
	if err != nil {
		return err
	}
	if _, err := layout.TokenOffset(layer, dstStart+count-1); err != nil {
		return err
	}
	copy(dstK[dstOff:dstOff+len(kSlice)], kSlice)
	copy(dstV[dstOff:dstOff+len(vSlice)], vSlice)
	return nil
}
