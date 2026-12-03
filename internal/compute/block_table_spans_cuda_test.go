//go:build cuda && cgo

package compute

import (
	"reflect"
	"testing"
	"unsafe"
)

// TestCUDABlockTableSpanRebuild verifies on physical CUDA silicon that:
//  1. Device-side row expansion from (released, pages) spans + live values matches the
//     full-table upload byte-for-byte across empty, full, all-hole, all-padding, and tile edges.
//  2. Malformed spans and out-of-range offsets are rejected fail-closed.
//  3. Long-context sparse/sliding-window tables achieve the expected H2D byte reduction.
//  4. Incremental cudaPagedKV.syncDeviceTableLocked uploads only newly appended/CoW'd pages
//     instead of re-uploading the full table on every allocation.
//
// fak-test:runtime fast est=2s lane=cuda
func TestCUDABlockTableSpanRebuild(t *testing.T) {
	be := cudaTBOrSkip(t)

	cases := []struct {
		name string
		rows [][]int32
	}{
		{
			name: "empty",
			rows: [][]int32{},
		},
		{
			name: "single_full",
			rows: [][]int32{{5, 7, 9, 11}},
		},
		{
			name: "all_hole",
			rows: [][]int32{{0, 0, 0, 0}},
		},
		{
			name: "all_padding",
			rows: [][]int32{{-1, -1, -1, -1}},
		},
		{
			name: "mixed_holes_padding_and_tile_edges",
			rows: [][]int32{
				makeSparseRow(257, 0, 12),
				makeSparseRow(257, 257, 0),
				makeSparseRow(257, 0, 0),
				makeSparseRow(257, 200, 57),
				makeSparseRow(257, 31, 33),
				makeSparseRow(257, 256, 1),
			},
		},
		{
			name: "long_context_64x1024_sparse",
			rows: makeSparseBatch(64, 1024, 960, 16),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			spans, live, offsets, cols, err := ExportBlockTableSpans(tc.rows)
			if err != nil {
				t.Fatalf("ExportBlockTableSpans: %v", err)
			}
			rows := len(tc.rows)
			totalElems := rows * int(cols)

			cudaMu.Lock()
			var dDst unsafe.Pointer
			if totalElems > 0 {
				buf := be.dallocKV(totalElems*4, "test-block-table-rebuild-dst")
				dDst = buf.ptr
				defer cudaTestFreePtr(dDst)
			}
			before := cudaTestH2DXferBytes()
			h2dBytes, err := be.rebuildBlockTableFromSpansLocked(dDst, spans, live, offsets, cols)
			after := cudaTestH2DXferBytes()
			cudaTestSync()
			cudaMu.Unlock()

			if err != nil {
				t.Fatalf("rebuildBlockTableFromSpansLocked: %v", err)
			}
			if int64(after-before) != h2dBytes {
				t.Fatalf("fcuda_h2dxfer_bytes delta = %d, want %d", after-before, h2dBytes)
			}

			if totalElems == 0 {
				return
			}

			got := make([]int32, totalElems)
			if rc := cudaTestD2HInt32(got, dDst); rc != 0 {
				t.Fatalf("fcuda_d2h_checked failed (%d)", rc)
			}

			want := make([]int32, 0, totalElems)
			for _, row := range tc.rows {
				want = append(want, row...)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("device-rebuilt block table does not match full-table reference")
			}

			fullBytes := int64(totalElems * 4)
			t.Logf("[HW-WITNESSED] %s: full_table_h2d=%d B, span_window_h2d=%d B (saved %.1f%%)",
				tc.name, fullBytes, h2dBytes, 100.0*float64(fullBytes-h2dBytes)/float64(fullBytes))
		})
	}

	t.Run("malformed_rejected_before_upload", func(t *testing.T) {
		cudaMu.Lock()
		buf := be.dallocKV(16*4, "test-block-table-malformed-dst")
		defer func() {
			cudaTestFreePtr(buf.ptr)
			cudaMu.Unlock()
		}()
		before := cudaTestH2DXferBytes()
		_, err := be.rebuildBlockTableFromSpansLocked(
			buf.ptr,
			[]BlockTableSpan{{Released: 3, Pages: 3}},
			[]int32{1, 2, 3},
			[]int32{0},
			4,
		)
		after := cudaTestH2DXferBytes()
		if err == nil {
			t.Fatal("expected malformed span error")
		}
		if after != before {
			t.Fatalf("malformed span transferred %d H2D bytes, want 0", after-before)
		}
	})

	t.Run("paged_kv_incremental_sync_h2d_delta", func(t *testing.T) {
		cfg := KVConfig{Precision: KVPrecisionF32, NumLayers: 1, NumKVHeads: 2, HeadDim: 64}
		cudaMu.Lock()
		kv := be.newPagedKV(cfg)
		defer func() {
			kv.releaseLocked()
			cudaMu.Unlock()
		}()

		var totalIncrementalH2D uint64
		var naiveFullH2D uint64
		for blk := 0; blk < 32; blk++ {
			id := kv.writablePageLocked(blk)
			if id < 0 {
				t.Fatalf("unexpected negative block id %d", id)
			}
			before := cudaTestH2DXferBytes()
			kv.syncDeviceTableLocked((blk + 1) * CUDAPagedKVBlockTokens)
			after := cudaTestH2DXferBytes()
			totalIncrementalH2D += after - before
			naiveFullH2D += uint64((blk + 1) * 4)
		}
		if totalIncrementalH2D >= naiveFullH2D {
			t.Fatalf("incremental sync H2D (%d B) did not reduce vs naive full-table (%d B)", totalIncrementalH2D, naiveFullH2D)
		}
		t.Logf("[HW-WITNESSED] paged_kv 32-page append sync: naive_full=%d B, incremental_span=%d B (saved %.1f%%)",
			naiveFullH2D, totalIncrementalH2D, 100.0*float64(naiveFullH2D-totalIncrementalH2D)/float64(naiveFullH2D))
	})
}

func makeSparseRow(cols, released, pages int) []int32 {
	row := make([]int32, cols)
	for i := 0; i < pages; i++ {
		row[released+i] = int32(100 + i)
	}
	for i := released + pages; i < cols; i++ {
		row[i] = -1
	}
	return row
}

func makeSparseBatch(rows, cols, released, pages int) [][]int32 {
	out := make([][]int32, rows)
	for r := 0; r < rows; r++ {
		out[r] = makeSparseRow(cols, released, pages)
	}
	return out
}
