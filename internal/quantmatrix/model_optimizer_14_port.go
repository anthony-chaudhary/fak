package quantmatrix

import (
	"fmt"
	"math"
)

// DMSCacheMode selects how prefill interacts with the KV cache.
type DMSCacheMode int

const (
	// DMSCacheModeStandard appends each chunk's K/V to the cache and attends over all prior keys.
	DMSCacheModeStandard DMSCacheMode = iota
	// DMSCacheModeDMS appends each chunk's K/V using DMS incremental cache semantics.
	DMSCacheModeDMS
	// DMSCacheModeReadOnly attends over existing cached K/V plus the current chunk without mutating the cache.
	DMSCacheModeReadOnly
)

// DMSChunkedPrefillConfig configures chunked prefill execution.
type DMSChunkedPrefillConfig struct {
	ChunkSize int
	CacheMode DMSCacheMode
}

// DMSPrefillKVState holds accumulated K/V vectors for a single sequence/head.
type DMSPrefillKVState struct {
	Keys   [][]float64
	Values [][]float64
}

// Clone returns a deep copy of the KV state.
func (s *DMSPrefillKVState) Clone() *DMSPrefillKVState {
	if s == nil {
		return &DMSPrefillKVState{}
	}
	out := &DMSPrefillKVState{
		Keys:   make([][]float64, len(s.Keys)),
		Values: make([][]float64, len(s.Values)),
	}
	for i := range s.Keys {
		out.Keys[i] = append([]float64(nil), s.Keys[i]...)
		out.Values[i] = append([]float64(nil), s.Values[i]...)
	}
	return out
}

// Len returns the number of cached KV entries.
func (s *DMSPrefillKVState) Len() int {
	if s == nil {
		return 0
	}
	return len(s.Keys)
}

func validateQKV(q, k, v [][]float64) (int, error) {
	if len(q) == 0 {
		return 0, fmt.Errorf("quantmatrix: empty query sequence")
	}
	if len(k) != len(q) || len(v) != len(q) {
		return 0, fmt.Errorf("quantmatrix: q/k/v length mismatch (%d/%d/%d)", len(q), len(k), len(v))
	}
	dim := len(q[0])
	if dim == 0 {
		return 0, fmt.Errorf("quantmatrix: headDim must be >= 1")
	}
	for i := range q {
		if len(q[i]) != dim || len(k[i]) != dim || len(v[i]) != dim {
			return 0, fmt.Errorf("quantmatrix: ragged vector at token %d", i)
		}
	}
	return dim, nil
}

// PrefillUnchunked runs causal scaled dot-product prefill in a single pass.
func PrefillUnchunked(q, k, v [][]float64, cache *DMSPrefillKVState, mode DMSCacheMode) ([][]float64, error) {
	dim, err := validateQKV(q, k, v)
	if err != nil {
		return nil, err
	}
	if cache == nil {
		cache = &DMSPrefillKVState{}
	}
	return prefillStep(q, k, v, dim, cache, mode)
}

// PrefillChunked splits (q, k, v) into fixed-size chunks and executes prefill
// incrementally under cfg.CacheMode.
func PrefillChunked(q, k, v [][]float64, cache *DMSPrefillKVState, cfg DMSChunkedPrefillConfig) ([][]float64, error) {
	if cfg.ChunkSize < 1 {
		return nil, fmt.Errorf("quantmatrix: chunkSize must be >= 1, got %d", cfg.ChunkSize)
	}
	dim, err := validateQKV(q, k, v)
	if err != nil {
		return nil, err
	}
	if cache == nil {
		cache = &DMSPrefillKVState{}
	}

	out := make([][]float64, 0, len(q))
	for start := 0; start < len(q); start += cfg.ChunkSize {
		end := start + cfg.ChunkSize
		if end > len(q) {
			end = len(q)
		}
		chunkOut, err := prefillStep(q[start:end], k[start:end], v[start:end], dim, cache, cfg.CacheMode)
		if err != nil {
			return nil, err
		}
		out = append(out, chunkOut...)
	}
	return out, nil
}

func prefillStep(q, k, v [][]float64, dim int, cache *DMSPrefillKVState, mode DMSCacheMode) ([][]float64, error) {
	prefixLen := cache.Len()
	var keys, vals [][]float64
	if mode == DMSCacheModeReadOnly {
		keys = make([][]float64, 0, prefixLen+len(k))
		vals = make([][]float64, 0, prefixLen+len(v))
		keys = append(keys, cache.Keys...)
		vals = append(vals, cache.Values...)
		keys = append(keys, k...)
		vals = append(vals, v...)
	} else {
		for i := range k {
			cache.Keys = append(cache.Keys, append([]float64(nil), k[i]...))
			cache.Values = append(cache.Values, append([]float64(nil), v[i]...))
		}
		keys = cache.Keys
		vals = cache.Values
	}

	invSqrtD := 1.0 / math.Sqrt(float64(dim))
	out := make([][]float64, len(q))
	for i := range q {
		// Causal bound: token i in this step attends up to prefixLen + i.
		attendEnd := prefixLen + i + 1
		scores := make([]float64, attendEnd)
		maxScore := math.Inf(-1)
		for j := 0; j < attendEnd; j++ {
			dot := 0.0
			for d := 0; d < dim; d++ {
				dot += q[i][d] * keys[j][d]
			}
			s := dot * invSqrtD
			scores[j] = s
			if s > maxScore {
				maxScore = s
			}
		}

		sumExp := 0.0
		for j := 0; j < attendEnd; j++ {
			e := math.Exp(scores[j] - maxScore)
			scores[j] = e
			sumExp += e
		}

		row := make([]float64, dim)
		invSum := 1.0 / sumExp
		for j := 0; j < attendEnd; j++ {
			w := scores[j] * invSum
			vj := vals[j]
			for d := 0; d < dim; d++ {
				row[d] += w * vj[d]
			}
		}
		out[i] = row
	}
	return out, nil
}

// MaxAbsDiff returns the maximum elementwise absolute difference between a and b.
func MaxAbsDiff(a, b [][]float64) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("quantmatrix: row count mismatch (%d != %d)", len(a), len(b))
	}
	maxDiff := 0.0
	for i := range a {
		if len(a[i]) != len(b[i]) {
			return 0, fmt.Errorf("quantmatrix: col count mismatch at row %d (%d != %d)", i, len(a[i]), len(b[i]))
		}
		for j := range a[i] {
			diff := math.Abs(a[i][j] - b[i][j])
			if diff > maxDiff {
				maxDiff = diff
			}
		}
	}
	return maxDiff, nil
}

// AssertPrefillEquivalent verifies that chunked prefill matches unchunked prefill within tol.
func AssertPrefillEquivalent(unchunked, chunked [][]float64, tol float64) error {
	diff, err := MaxAbsDiff(unchunked, chunked)
	if err != nil {
		return err
	}
	if diff > tol {
		return fmt.Errorf("quantmatrix: chunked prefill max diff %.3e exceeds tol %.3e", diff, tol)
	}
	return nil
}
