package compute

import (
	"math"
	"testing"
)

func TestHotPathNext100Bug1_Cascade2DAttendCPU(t *testing.T) {
	t.Run("zero_kv_heads_no_panic", func(t *testing.T) {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("unexpected panic: %v", r)
			}
		}()
		q := make([]float32, 4)
		_, err := Cascade2DAttendCPU(q, nil, nil, nil, 1, 0, 0, 2, 0, 2, 16, 1.0)
		if err == nil {
			t.Fatal("expected error for kvHeads=0, got nil")
		}
	})

	t.Run("empty_prefix_and_suffix_no_nan", func(t *testing.T) {
		q := []float32{1, 2, 3, 4}
		out, err := Cascade2DAttendCPU(q, nil, nil, nil, 1, 0, 0, 1, 1, 4, 16, 1.0)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		for i, v := range out {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v != 0 {
				t.Fatalf("out[%d] = %v, want 0", i, v)
			}
		}
	})
}

func TestHotPathNext100Bug2_CascadeAttendBatchCPU(t *testing.T) {
	t.Run("released_pool_returns_error", func(t *testing.T) {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("unexpected panic: %v", r)
			}
		}()
		pool, err := NewSharedPrefixPool(1, 4, 4, 2, 2, false)
		if err != nil {
			t.Fatalf("NewSharedPrefixPool: %v", err)
		}
		pool.Release()
		params := CascadeAttentionParams{
			Heads:   1,
			KVHeads: 1,
			HeadDim: 4,
			PrefLen: 2,
			PrefCap: 2,
			SufCap:  2,
			Scale:   0.5,
		}
		q := make([]float32, 4)
		sufK := make([]float32, 8)
		sufV := make([]float32, 8)
		out := make([]float32, 4)
		if err := CascadeAttendBatchCPU(params, pool, sufK, sufV, q, nil, out, []int{0}); err == nil {
			t.Fatal("expected error for released pool, got nil")
		}
	})

	t.Run("short_buffers_and_negative_pos_return_error", func(t *testing.T) {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("unexpected panic: %v", r)
			}
		}()
		params := CascadeAttentionParams{
			Heads:   1,
			KVHeads: 1,
			HeadDim: 4,
			PrefLen: 1,
			PrefCap: 1,
			SufCap:  1,
			Scale:   0.5,
		}
		q := make([]float32, 4)
		prefK := make([]float32, 4)
		prefV := make([]float32, 4)
		sufK := make([]float32, 4)
		sufV := make([]float32, 4)
		out := make([]float32, 4)
		if err := CascadeAttendCPU(params, q, nil, prefK, prefV, sufK, sufV, out, -1); err == nil {
			t.Fatal("expected error for pos=-1, got nil")
		}
		if err := CascadeAttendCPU(params, q, nil, prefK[:1], prefV, sufK, sufV, out, 0); err == nil {
			t.Fatal("expected error for short prefK, got nil")
		}
		if err := CascadeAttendCPU(params, q, nil, prefK, prefV, sufK[:1], sufV, out, 1); err == nil {
			t.Fatal("expected error for short sufK, got nil")
		}
	})
}

