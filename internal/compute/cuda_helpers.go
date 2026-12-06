//go:build cuda && cgo

package compute

import (
	"fmt"
	"strconv"
	"strings"
	"unsafe"
)

func (c *cudaBackend) compactTransientLocked() {
	kept := c.transient[:0]
	for _, b := range c.transient {
		if b != nil && b.ptr != nil {
			kept = append(kept, b)
		}
	}
	clear(c.transient[len(kept):])
	c.transient = kept
}

const graphPrewarmDepth = 128

func (c *cudaBackend) Qwen35GDNCaptureLegal() bool { return true }

func (c *cudaBackend) IsCapturing() bool {
	if c == nil {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.capturing
}

func (c *cudaBackend) SupportsDeviceWeightDtype(dt Dtype) bool {
	return cudaDeviceWeightDtypeSupported(dt)
}

const cudaNVFP4IntMax = int(^uint32(0) >> 1)

type cudaNVFP4ResidentMeta struct {
	buf              *cudaBuf
	packedBytes      int
	linearScaleBytes int
	globalScale      float32
	linearScale      unsafe.Pointer
}

func (c *cudaBackend) checkedCUDANVFP4Resident(t Tensor) (cudaNVFP4ResidentMeta, error) {
	if t.Backend() != c || t.Dtype != NVFP4 || t.Layout != RowMajor {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: requires an owned row-major NVFP4 tensor", ErrNVFP4Shape)
	}
	packedBytes, linearBytes, err := nvfp4PayloadShape(t.Shape)
	if err != nil {
		return cudaNVFP4ResidentMeta{}, err
	}
	q := t.Quant
	if q == nil || q.Block != NVFP4BlockSize || q.Axis != 2 || q.Bits != 4 ||
		!q.Symmetric || q.StaticAct || len(q.ZeroPoint) != 0 || len(q.Scale) != 1 {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: invalid CUDA NVFP4 quantization metadata", ErrNVFP4Scale)
	}
	global := q.Scale[0]
	if !nvfp4Finite(global) || global < 0 {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: tensor scale must be finite and non-negative", ErrNVFP4Scale)
	}
	b, ok := t.buf.(*cudaBuf)
	if !ok || b == nil || b.ptr == nil {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: invalid resident CUDA NVFP4 payload", ErrNVFP4Shape)
	}
	linear := unsafe.Add(b.ptr, packedBytes)
	if b.view {
		if b.n != packedBytes || b.scales == nil || b.scalesN != linearBytes {
			return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: invalid CUDA NVFP4 row view", ErrNVFP4Shape)
		}
		linear = b.scales
	} else if b.n != packedBytes+linearBytes || b.scales != nil {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: invalid resident CUDA NVFP4 payload", ErrNVFP4Shape)
	}
	return cudaNVFP4ResidentMeta{b, packedBytes, linearBytes, global, linear}, nil
}

func cudaNVFP4SM(tier string) (int, bool) {
	value, ok := strings.CutPrefix(tier, "sm_")
	if !ok {
		return 0, false
	}
	sm, err := strconv.Atoi(value)
	return sm, err == nil
}

func (c *cudaBackend) cudaNVFP4Operands(w, x Tensor, rows int, batched bool) (out, in int, global float32, scales unsafe.Pointer) {
	resident, err := c.checkedCUDANVFP4Resident(w)
	if err != nil {
		panic(err)
	}
	out, in = w.Shape[0], w.Shape[1]
	global, scales = resident.globalScale, resident.linearScale
	validShape := !batched && rows == 1 && len(x.Shape) == 1 && x.Shape[0] == in
	if batched {
		validShape = rows > 0 && len(x.Shape) == 2 && x.Shape[0] == rows && x.Shape[1] == in
	}
	if !validShape || x.Dtype != F32 || x.Layout != RowMajor || x.Quant != nil {
		panic(fmt.Errorf("%w: CUDA requires matching row-major F32 activations", ErrNVFP4Input))
	}
	xb, ok := x.buf.(*cudaBuf)
	values, valuesOK := fp8Block32Product(rows, in)
	bytes, bytesOK := fp8Block32Product(values, F32.Bytes())
	outputs, outputsOK := fp8Block32Product(rows, out)
	if !ok || xb == nil || xb.ptr == nil || !valuesOK || !bytesOK || !outputsOK || xb.n != bytes ||
		out > cudaNVFP4IntMax || in > cudaNVFP4IntMax || rows > cudaNVFP4IntMax || outputs > cudaNVFP4IntMax {
		panic(fmt.Errorf("%w: invalid or unrepresentable CUDA activation payload", ErrNVFP4Input))
	}
	return out, in, global, scales
}

func cudaQ56KMMVQSelected(w Tensor, p int) bool {
	return (w.Dtype == Q5_K || w.Dtype == Q6_K) && p < 4 && cudaQ56KMMVQQualification
}

func cudaQ56KMMVQRefusal(reason string) error {
	return &CUDAOpError{Op: "Q56KMMVQ", Site: "preflight", Msg: reason, Code: -75603, Class: MemoryActivation}
}

func (c *cudaBackend) cudaQ56KMMVQBuffer(t Tensor, n int) (*cudaBuf, error) {
	b, ok := t.buf.(*cudaBuf)
	if t.Backend() != c || !ok || b == nil || b.ptr == nil || b.device != 0 || b.managed || b.scales != nil || b.n < n || b.invalidForSubmit() {
		return nil, cudaQ56KMMVQRefusal("require live owned device-0 storage, sufficient extent and no auxiliary scales")
	}
	if _, pending := cudaAsyncPending[b.ptr]; pending {
		return nil, cudaQ56KMMVQRefusal("upload owner has not retired")
	}
	if cudaV41CompressorPendingIndex(b) >= 0 {
		return nil, cudaQ56KMMVQRefusal("pending compressor owner is not adopted")
	}
	return b, nil
}

func (c *cudaBackend) MatMul(w, x Tensor) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.cudaMatMulLocked(w, x)
}

func (c *cudaBackend) BatchedMatMul(w, X Tensor, P int) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.batchedMatMulLocked(w, X, P)
}

func inspectCUDAPrefillKV(kv KVStore) (prec KVPrecision, paged bool, panelSupported bool) {
	if kv == nil {
		return KVPrecisionF32, false, true
	}
	switch s := kv.(type) {
	case *cudaKV:
		p := s.cfg.Precision
		return p, false, p == 0 || p == KVPrecisionF32
	case *cudaPagedKV:
		p := s.cfg.Precision
		return p, true, p == 0 || p == KVPrecisionF32
	default:
		return KVPrecisionF32, false, false
	}
}

func (c *cudaBackend) uploadPrefillQKVPanels(qf, kf, vf []float32, P, qOut, kvOut int) (Tensor, Tensor, Tensor) {
	qTen := c.Upload(NewF32(Default(), []int{P, qOut}, qf), F32)
	kTen := c.Upload(NewF32(Default(), []int{P, kvOut}, kf), F32)
	vTen := c.Upload(NewF32(Default(), []int{P, kvOut}, vf), F32)
	return qTen, kTen, vTen
}
