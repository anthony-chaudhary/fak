package model

import (
	"slices"
	"unsafe"
)

func (st *linearAttnLayerState) pushConvPrefillTail(mixed []float32, rows, width, keep int) bool {
	if st == nil || rows <= 0 || width <= 0 || keep <= 0 || rows <= keep ||
		len(mixed)%width != 0 || len(mixed)/width != rows || len(st.conv) > keep {
		return false
	}
	fill := keep - len(st.conv)
	if rows-keep <= fill {
		return false // no middle row to omit after the original initial fill
	}
	if uintptr(len(mixed)) > ^uintptr(0)/4 {
		return false
	}
	for i, row := range st.conv {
		if len(row) != width || convPrefillRowsOverlap(row, mixed) {
			return false
		}
		for _, prior := range st.conv[:i] {
			if convPrefillRowsOverlap(row, prior) {
				return false
			}
		}
	}
	for t := 0; t < fill; t++ {
		st.pushConvRow(mixed[t*width:(t+1)*width], keep)
	}
	shift := (rows - fill - keep) % keep
	if shift != 0 {
		slices.Reverse(st.conv[:shift])
		slices.Reverse(st.conv[shift:])
		slices.Reverse(st.conv)
	}
	for t := rows - keep; t < rows; t++ {
		st.pushConvRow(mixed[t*width:(t+1)*width], keep)
	}
	return true
}

func convPrefillRowsOverlap(a, b []float32) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	ap := uintptr(unsafe.Pointer(unsafe.SliceData(a)))
	bp := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	if ap <= bp {
		return bp-ap < uintptr(len(a))*4
	}
	return ap-bp < uintptr(len(b))*4
}
