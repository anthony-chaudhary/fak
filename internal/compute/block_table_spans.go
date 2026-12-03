package compute

import (
	"fmt"
	"unsafe"
)

// BlockTableSpanInt32Bound is the explicit int32 bound on block-table span counts and
// column counts: every count must fit in a non-negative int32 (<= 2**31 - 1). A span or
// row width beyond this bound is malformed and rejected fail-closed.
const BlockTableSpanInt32Bound = int32(1<<31 - 1)

// BlockTableSpan is the (released, pages) span of one block-table row. The row's closed
// contract is [0*released, values*pages, -1*padding] where padding = totalCols -
// released - pages: a released prefix of holes (0), a live run of page IDs (values in
// [1, 2**31)), and a padding tail (-1). The span plus the live values fully determine the
// row, so only the live window needs a host-to-device upload; the device rebuilds the full
// row from the span and the live values. The span is a value type, so a table of spans is
// a zero-copy [rows, 2] int32 view.
type BlockTableSpan struct {
	// Released is the count of leading hole entries (0) in the row.
	Released int32
	// Pages is the count of live page-ID entries (values) in the row.
	Pages int32
}

// Validate reports whether the span is well-formed for a row of totalCols columns. It
// fails closed: a negative count, a count beyond the int32 bound, or released+pages
// exceeding the row width is rejected. The overflow check is arranged so it cannot
// overflow int32.
func (s BlockTableSpan) Validate(totalCols int32) error {
	if totalCols < 0 {
		return fmt.Errorf("compute: block-table span: row width %d is negative", totalCols)
	}
	if s.Released < 0 || s.Pages < 0 {
		return fmt.Errorf("compute: block-table span: negative span (released=%d, pages=%d)", s.Released, s.Pages)
	}
	if s.Released > BlockTableSpanInt32Bound || s.Pages > BlockTableSpanInt32Bound || totalCols > BlockTableSpanInt32Bound {
		return fmt.Errorf("compute: block-table span: count exceeds the int32 bound (released=%d, pages=%d, cols=%d)", s.Released, s.Pages, totalCols)
	}
	if s.Released > totalCols {
		return fmt.Errorf("compute: block-table span: released %d exceeds row width %d", s.Released, totalCols)
	}
	if s.Pages > totalCols-s.Released {
		return fmt.Errorf("compute: block-table span: released+pages (%d+%d) exceeds row width %d", s.Released, s.Pages, totalCols)
	}
	return nil
}

// ExportBlockTableSpan extracts the (released, pages) span and the live values from a
// full block-table row following the closed 0 / values / -1 contract. The live values are
// a zero-copy view into row. It fails closed on a row that violates the contract: a 0 or
// a negative other than -1 inside the live run, or a non-(-1) entry in the padding tail.
func ExportBlockTableSpan(row []int32) (BlockTableSpan, []int32, error) {
	totalCols := int32(len(row))
	released := 0
	for released < len(row) && row[released] == 0 {
		released++
	}
	pages := 0
	for i := released; i < len(row); i++ {
		if row[i] == -1 {
			break
		}
		if row[i] <= 0 {
			return BlockTableSpan{}, nil, fmt.Errorf("compute: block-table span: hole or invalid value %d at column %d inside the live run", row[i], i)
		}
		pages++
	}
	for i := released + pages; i < len(row); i++ {
		if row[i] != -1 {
			return BlockTableSpan{}, nil, fmt.Errorf("compute: block-table span: padding entry %d at column %d is not -1", row[i], i)
		}
	}
	span := BlockTableSpan{Released: int32(released), Pages: int32(pages)}
	if err := span.Validate(totalCols); err != nil {
		return BlockTableSpan{}, nil, err
	}
	return span, row[released : released+pages], nil
}

// RebuildBlockTableRow reconstructs the full block-table row from its span and live
// values, following the closed 0 / values / -1 contract. It fails closed on a malformed
// span (see Validate), a live-values length that disagrees with the span, or a live value
// outside [1, 2**31).
func RebuildBlockTableRow(span BlockTableSpan, live []int32, totalCols int32) ([]int32, error) {
	if err := span.Validate(totalCols); err != nil {
		return nil, err
	}
	if int32(len(live)) != span.Pages {
		return nil, fmt.Errorf("compute: block-table span: live-values length %d disagrees with span pages %d", len(live), span.Pages)
	}
	for i, v := range live {
		if v <= 0 || v > BlockTableSpanInt32Bound {
			return nil, fmt.Errorf("compute: block-table span: live value %d at index %d is outside [1, 2**31)", v, i)
		}
	}
	row := make([]int32, totalCols) // zero-init: the released prefix is 0
	copy(row[span.Released:span.Released+span.Pages], live)
	for i := span.Released + span.Pages; i < totalCols; i++ {
		row[i] = -1
	}
	return row, nil
}

// BlockTableSpanPairs returns a zero-copy [rows, 2] int32 view over spans.
// Each row r occupies [2*r, 2*r+1] = (Released, Pages).
func BlockTableSpanPairs(spans []BlockTableSpan) []int32 {
	if len(spans) == 0 {
		return nil
	}
	return unsafe.Slice((*int32)(unsafe.Pointer(&spans[0])), len(spans)*2)
}

// ExportBlockTableSpans exports a rectangular block table into per-row (released, pages)
// spans, a packed live-values buffer, per-row offsets into liveValues, and the row width.
// It fails closed on ragged rows, malformed row entries, or counts exceeding int32 bounds.
func ExportBlockTableSpans(rows [][]int32) (spans []BlockTableSpan, liveValues []int32, liveOffsets []int32, totalCols int32, err error) {
	if len(rows) == 0 {
		return nil, nil, nil, 0, nil
	}
	if len(rows) > int(BlockTableSpanInt32Bound) {
		return nil, nil, nil, 0, fmt.Errorf("compute: block-table span: row count %d exceeds int32 bound", len(rows))
	}
	if len(rows[0]) > int(BlockTableSpanInt32Bound) {
		return nil, nil, nil, 0, fmt.Errorf("compute: block-table span: column count %d exceeds int32 bound", len(rows[0]))
	}
	totalCols = int32(len(rows[0]))
	if int64(len(rows))*int64(totalCols) > int64(BlockTableSpanInt32Bound) {
		return nil, nil, nil, 0, fmt.Errorf("compute: block-table span: table element count %dx%d exceeds int32 bound", len(rows), totalCols)
	}
	spans = make([]BlockTableSpan, len(rows))
	liveOffsets = make([]int32, len(rows))
	for r, row := range rows {
		if int32(len(row)) != totalCols {
			return nil, nil, nil, 0, fmt.Errorf("compute: block-table span: row %d has width %d, want %d", r, len(row), totalCols)
		}
		sp, live, rowErr := ExportBlockTableSpan(row)
		if rowErr != nil {
			return nil, nil, nil, 0, fmt.Errorf("row %d: %w", r, rowErr)
		}
		spans[r] = sp
		if len(liveValues) > int(BlockTableSpanInt32Bound)-len(live) {
			return nil, nil, nil, 0, fmt.Errorf("compute: block-table span: packed live values exceed int32 bound")
		}
		liveOffsets[r] = int32(len(liveValues))
		liveValues = append(liveValues, live...)
	}
	return spans, liveValues, liveOffsets, totalCols, nil
}

// RebuildBlockTableRows reconstructs a full [rows, totalCols] block table from exported
// spans, packed live values, and per-row offsets. It fails closed on malformed spans,
// out-of-range offsets, or invalid live values.
func RebuildBlockTableRows(spans []BlockTableSpan, liveValues, liveOffsets []int32, totalCols int32) ([][]int32, error) {
	if totalCols < 0 {
		return nil, fmt.Errorf("compute: block-table span: row width %d is negative", totalCols)
	}
	if len(spans) != len(liveOffsets) {
		return nil, fmt.Errorf("compute: block-table span: spans length %d disagrees with liveOffsets length %d", len(spans), len(liveOffsets))
	}
	if len(spans) == 0 {
		return nil, nil
	}
	if int64(len(spans))*int64(totalCols) > int64(BlockTableSpanInt32Bound) {
		return nil, fmt.Errorf("compute: block-table span: table element count %dx%d exceeds int32 bound", len(spans), totalCols)
	}
	out := make([][]int32, len(spans))
	for r, sp := range spans {
		if err := sp.Validate(totalCols); err != nil {
			return nil, fmt.Errorf("row %d: %w", r, err)
		}
		off := liveOffsets[r]
		if off < 0 || int64(off)+int64(sp.Pages) > int64(len(liveValues)) {
			return nil, fmt.Errorf("compute: block-table span: row %d live slice [%d:%d+%d] out of range (len=%d)", r, off, off, sp.Pages, len(liveValues))
		}
		row, err := RebuildBlockTableRow(sp, liveValues[off:off+sp.Pages], totalCols)
		if err != nil {
			return nil, fmt.Errorf("row %d: %w", r, err)
		}
		out[r] = row
	}
	return out, nil
}

// BlockTableSpanPayloadBytes returns the host-to-device payload byte count for uploading
// spans ([rows, 2] int32), liveOffsets ([rows] int32), and packed liveValues.
func BlockTableSpanPayloadBytes(spans []BlockTableSpan, liveValues []int32) int64 {
	return int64(len(spans))*8 + int64(len(spans))*4 + int64(len(liveValues))*4
}
