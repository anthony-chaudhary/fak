package compute

type TensorRef = Ink2Ref

func TensorAt(t Tensor, off int) TensorRef {
	return Ink2Ref{T: t, Off: off}
}

type KVSpanCopier interface {
	CopySpans(src, dst []TensorRef, n []int) error
}

type ink2SpanCopierAdapter struct {
	dev interface {
		Ink2CopySpans(src, dst []Ink2Ref, n []int) error
	}
}

func (a ink2SpanCopierAdapter) CopySpans(src, dst []TensorRef, n []int) error {
	return a.dev.Ink2CopySpans(src, dst, n)
}

func NewKVSpanCopier(be any) (KVSpanCopier, bool) {
	if be == nil {
		return nil, false
	}
	if c, ok := be.(KVSpanCopier); ok {
		return c, true
	}
	if d, ok := be.(interface {
		Ink2CopySpans(src, dst []Ink2Ref, n []int) error
	}); ok {
		return ink2SpanCopierAdapter{dev: d}, true
	}
	return nil, false
}
