//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// rebuildBlockTableFromSpansLocked uploads only the (released, pages) spans, per-row live
// offsets, and packed live page IDs, then rebuilds the full [rows, totalCols] block table
// in dst on the device via fcuda_paged_rebuild_block_table. Caller holds cudaMu.
// Returns the exact H2D bytes transferred.
func (c *cudaBackend) rebuildBlockTableFromSpansLocked(
	dst unsafe.Pointer,
	spans []BlockTableSpan,
	liveValues []int32,
	liveOffsets []int32,
	totalCols int32,
) (int64, error) {
	if totalCols < 0 {
		return 0, fmt.Errorf("compute: block-table span: row width %d is negative", totalCols)
	}
	if len(spans) != len(liveOffsets) {
		return 0, fmt.Errorf("compute: block-table span: spans length %d disagrees with liveOffsets length %d", len(spans), len(liveOffsets))
	}
	rows := len(spans)
	if rows == 0 || totalCols == 0 {
		return 0, nil
	}
	if int64(rows) > int64(BlockTableSpanInt32Bound) || int64(rows)*int64(totalCols) > int64(BlockTableSpanInt32Bound) {
		return 0, fmt.Errorf("compute: block-table span: table element count %dx%d exceeds int32 bound", rows, totalCols)
	}
	var totalLive int64
	for r, sp := range spans {
		if err := sp.Validate(totalCols); err != nil {
			return 0, fmt.Errorf("row %d: %w", r, err)
		}
		off := liveOffsets[r]
		if off < 0 || int64(off)+int64(sp.Pages) > int64(len(liveValues)) {
			return 0, fmt.Errorf("compute: block-table span: row %d live slice [%d:+%d] out of range (len=%d)", r, off, sp.Pages, len(liveValues))
		}
		for i := int32(0); i < sp.Pages; i++ {
			v := liveValues[int(off)+int(i)]
			if v <= 0 || v > BlockTableSpanInt32Bound {
				return 0, fmt.Errorf("compute: block-table span: row %d live value %d at index %d is outside [1, 2**31)", r, v, i)
			}
		}
		totalLive += int64(sp.Pages)
	}
	if dst == nil {
		return 0, fmt.Errorf("compute: block-table span: nil device destination")
	}

	pairs := BlockTableSpanPairs(spans)
	dSpans := c.dallocKV(len(pairs)*4, "kv-block-table-spans")
	defer C.fcuda_free(dSpans.ptr)
	dOffsets := c.dallocKV(len(liveOffsets)*4, "kv-block-table-live-offsets")
	defer C.fcuda_free(dOffsets.ptr)

	var dLivePtr unsafe.Pointer
	if len(liveValues) > 0 {
		dLive := c.dallocKV(len(liveValues)*4, "kv-block-table-live-values")
		defer C.fcuda_free(dLive.ptr)
		dLivePtr = dLive.ptr
	}

	var h2dBytes int64
	if rc := C.fcuda_h2d_checked(dSpans.ptr, unsafe.Pointer(&pairs[0]), C.size_t(len(pairs)*4)); rc != 0 {
		return 0, fmt.Errorf("cuda: block-table spans H2D failed (%d)", int(rc))
	}
	h2dBytes += int64(len(pairs) * 4)

	if rc := C.fcuda_h2d_checked(dOffsets.ptr, unsafe.Pointer(&liveOffsets[0]), C.size_t(len(liveOffsets)*4)); rc != 0 {
		return 0, fmt.Errorf("cuda: block-table live-offsets H2D failed (%d)", int(rc))
	}
	h2dBytes += int64(len(liveOffsets) * 4)

	if len(liveValues) > 0 {
		if rc := C.fcuda_h2d_checked(dLivePtr, unsafe.Pointer(&liveValues[0]), C.size_t(len(liveValues)*4)); rc != 0 {
			return 0, fmt.Errorf("cuda: block-table live-values H2D failed (%d)", int(rc))
		}
		h2dBytes += int64(len(liveValues) * 4)
	}

	if rc := C.fcuda_paged_rebuild_block_table(
		(*C.int)(dst),
		(*C.int)(dSpans.ptr),
		(*C.int)(dLivePtr),
		(*C.int)(dOffsets.ptr),
		C.int(rows),
		C.int(totalCols),
	); rc != 0 {
		return 0, fmt.Errorf("cuda: paged_rebuild_block_table failed (%d)", int(rc))
	}
	return h2dBytes, nil
}

func cudaTestH2DXferBytes() uint64 {
	return uint64(C.fcuda_h2dxfer_bytes())
}

func cudaTestSync() {
	C.fcuda_sync()
}

func cudaTestFreePtr(p unsafe.Pointer) {
	if p != nil {
		C.fcuda_free(p)
	}
}

func cudaTestD2HInt32(dst []int32, src unsafe.Pointer) int {
	if len(dst) == 0 {
		return 0
	}
	return int(C.fcuda_d2h_checked(unsafe.Pointer(&dst[0]), src, C.size_t(len(dst)*4)))
}
