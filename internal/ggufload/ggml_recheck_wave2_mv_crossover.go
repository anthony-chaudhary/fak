package ggufload

// Q4KMatDispatchKind identifies the selected Q4_K mat-vec or mat-mul path.
type Q4KMatDispatchKind uint8

const (
	Q4KDispatchInvalid Q4KMatDispatchKind = iota
	Q4KDispatchMVSingle
	Q4KDispatchMVExtSmallBatch
	Q4KDispatchMatMul
)

// SelectQ4KMatDispatch chooses the Q4_K kernel family for batch row count ne11:
// ne11 <= 0 -> invalid; ne11 == 1 -> single-row mv; 2 <= ne11 <= 8 -> small-batch
// extended mv; ne11 > 8 -> matrix-matrix (mm) crossover.
func SelectQ4KMatDispatch(ne11 int) Q4KMatDispatchKind {
	switch {
	case ne11 <= 0:
		return Q4KDispatchInvalid
	case ne11 == 1:
		return Q4KDispatchMVSingle
	case ne11 <= 8:
		return Q4KDispatchMVExtSmallBatch
	default:
		return Q4KDispatchMatMul
	}
}
