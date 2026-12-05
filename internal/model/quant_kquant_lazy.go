package model

import "fmt"

func (qt *kQuantTensor) materializeRaw() ([]byte, error) {
	if qt.denseBound != nil {
		qt.denseBound.mu.Lock()
		defer qt.denseBound.mu.Unlock()
	}
	return qt.materializeRawLocked()
}

func (qt *kQuantTensor) residentRawSnapshot() []byte {
	if qt == nil {
		return nil
	}
	if qt.denseBound != nil {
		qt.denseBound.mu.Lock()
		defer qt.denseBound.mu.Unlock()
	}
	return qt.raw
}

func (qt *kQuantTensor) materializeRawLocked() ([]byte, error) {
	if len(qt.raw) > 0 {
		return qt.raw, nil
	}
	if span, offset, ok := mappedLazyRaw(qt.lazy); ok {
		return span[offset : offset+qt.lazy.Bytes], nil
	}
	if qt.lazy == nil || qt.lazy.Reader == nil || qt.lazy.Bytes <= 0 {
		return nil, fmt.Errorf("model: k-quant tensor has no resident or lazy payload")
	}
	raw := makePageAlignedResidentBytes(qt.lazy.Bytes)
	window := q4kMaterializeWindowBytes
	if window <= 0 || window > qt.lazy.Bytes {
		window = qt.lazy.Bytes
	}
	for done := 0; done < qt.lazy.Bytes; {
		n := qt.lazy.Bytes - done
		if n > window {
			n = window
		}
		if _, err := qt.lazy.Reader.ReadAt(raw[done:done+n], qt.lazy.Offset+int64(done)); err != nil {
			return nil, err
		}
		done += n
	}
	return raw, nil
}

func (qt *kQuantTensor) ensureRawCPU(op string) {
	if qt == nil || qt.lazy == nil {
		return
	}
	if qt.denseBound != nil {
		qt.denseBound.mu.Lock()
		defer qt.denseBound.mu.Unlock()
	}
	if len(qt.raw) > 0 {
		return
	}
	if qt.denseBound != nil && !qt.denseBound.canRetainLocked(int64(qt.lazy.Bytes)) {
		panic(denseResidentBoundPanic(op, qt.denseBound.bound, int64(qt.lazy.Bytes), qt.denseBound.retained))
	}
	raw, err := qt.materializeRawLocked()
	if err != nil {
		panic(fmt.Sprintf("model: lazy k-quant %s materialization failed (kind=%s out=%d in=%d): %v "+
			"(#13216; the lazy range could not be faulted and a CPU k-quant matmul ran — refusing "+
			"to read nil raw and silently produce zeros).", op, qt.kind, qt.out, qt.in, err))
	}
	if qt.denseBound != nil {
		incoming := int64(len(raw))
		if !qt.denseBound.chargeRetainedLocked(incoming) {
			panic(denseResidentBoundPanic(op, qt.denseBound.bound, incoming, qt.denseBound.retained))
		}
	}
	qt.raw = raw
}

func (qt *kQuantTensor) requireRawCPU(op string) {
	if qt == nil || qt.lazy == nil {
		return
	}
	if qt.denseBound != nil {
		qt.denseBound.mu.Lock()
		defer qt.denseBound.mu.Unlock()
	}
	if len(qt.raw) == 0 && qt.out > 0 {
		panic(fmt.Sprintf("model: k-quant %s on a lazy tensor (kind=%s out=%d in=%d): the resident "+
			"raw bytes are a checkpoint range that has not been materialized, and a CPU k-quant "+
			"matmul ran — reading nil raw would silently produce zeros. Call materializeRaw first, "+
			"or route the matmul through a device path that reads the lazy range (#13202).",
			op, qt.kind, qt.out, qt.in))
	}
}

// AddLazyKQuantQ2K stores a checkpoint-backed Q2_K descriptor without reading its payload.
func (b *QuantBuilder) AddLazyKQuantQ2K(canon string, shape []int, src LazyQ4KRange) error {
	return b.AddLazyKQuant(canon, shape, kindQ2K, src)
}

// AddLazyKQuantQ3K stores a checkpoint-backed Q3_K descriptor without reading its payload.
func (b *QuantBuilder) AddLazyKQuantQ3K(canon string, shape []int, src LazyQ4KRange) error {
	return b.AddLazyKQuant(canon, shape, kindQ3K, src)
}

// AddLazyKQuantQ5K stores a checkpoint-backed Q5_K descriptor without reading its payload.
func (b *QuantBuilder) AddLazyKQuantQ5K(canon string, shape []int, src LazyQ4KRange) error {
	return b.AddLazyKQuant(canon, shape, kindQ5K, src)
}

// AddLazyKQuantQ6K stores a checkpoint-backed Q6_K descriptor without reading its payload.
func (b *QuantBuilder) AddLazyKQuantQ6K(canon string, shape []int, src LazyQ4KRange) error {
	return b.AddLazyKQuant(canon, shape, kindQ6K, src)
}

func (b *QuantBuilder) AddLazyKQuant(canon string, shape []int, kind kQuantKind, src LazyQ4KRange) error {
	return b.addResidentQuant(canon, shape, func(name string) {
		if b.m.kqw == nil {
			b.m.kqw = map[string]*kQuantTensor{}
		}
		blockWeights := kind.blockWeights()
		if shape[1]%blockWeights != 0 {
			panic("model: lazy k-quant reduction dim not a multiple of block size")
		}
		want := shape[0] * (shape[1] / blockWeights) * kind.blockBytes()
		if src.Bytes != want {
			panic("model: lazy k-quant payload size mismatch")
		}
		b.m.kqw[name] = &kQuantTensor{
			out:  shape[0],
			in:   shape[1],
			nblk: shape[1] / blockWeights,
			kind: kind,
			lazy: &src,
			// Shared model-level ledger; nil unless a dense bound was declared.
			denseBound: b.m.denseLedger(),
		}
	})
}

func (m *Model) KQuantLazy(name string) bool { return m.kqw[name] != nil && m.kqw[name].lazy != nil }
