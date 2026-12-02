package compute

// V41RoutedExpertGroupBackend projects one routed expert's weight for every row that the
// cohort routed to it, in a single grouped launch (MMID-style). Each output row must equal
// the rows=1 MatMul of that row bit for bit; the grouped launch only changes how often the
// weight bytes are read, not the per-row reduction.
//
//   - V41RoutedExpertGroupAvailable reports whether the grouped projection is admitted for
//     this weight dtype and row count. It is false unless the backend's opt-in is on, so
//     default callers keep the per-row MatMul path.
//   - V41RoutedExpertGroupProject returns a fresh caller-owned Y[rows,out] = X[rows,in] @ W^T.
//     x is a [rows,in] F32 panel. A selected failure returns an error and must not be
//     replayed on the CPU.
//   - V41RoutedExpertGroupGather packs the spans into one fresh caller-owned [total,width]
//     F32 panel by byte-exact copies. It is gated by the same opt-in as the projection, not
//     by the row-log switch, so the grouped path needs no second gate.
type V41RoutedExpertGroupBackend interface {
	V41RoutedExpertGroupAvailable(dtype Dtype, rows int) bool
	V41RoutedExpertGroupProject(w Tensor, x Tensor, rows int) (Tensor, error)
	V41RoutedExpertGroupGather(spans []V41RowSpan, width int) (Tensor, error)
}
