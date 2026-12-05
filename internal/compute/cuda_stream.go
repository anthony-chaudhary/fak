//go:build cuda && cgo

package compute

/*
#include <stdlib.h>
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"sync"
	"sync/atomic"
	"unsafe"
)

// cudaSession owns an independent non-blocking CUDA stream, cuBLAS handle +
// workspace, stream-ordered allocation pool, transient list, and fence generation
// (#13986). Multiple cudaSessions run concurrently on one GPU without holding
// cudaMu across kernel launches or stream synchronizes.
type cudaSession struct {
	be        *cudaBackend
	cSess     *C.fcuda_session_t
	transient []*cudaBuf
	fenceGen  atomic.Uint64
	mu        sync.Mutex
	closed    atomic.Bool
}

// NewStream creates an independent per-session CUDA execution context with its
// own non-blocking stream, cuBLAS handle, and transient/fence state.
func (c *cudaBackend) NewStream() (Backend, func(), error) {
	if c == nil {
		return nil, nil, fmt.Errorf("cuda: nil backend")
	}
	if err := AdmitDevice(c, "new-session"); err != nil {
		return nil, nil, err
	}
	tf32 := C.int(0)
	cudaMu.Lock()
	if tf32Enabled {
		tf32 = 1
	}
	cudaMu.Unlock()
	var cs *C.fcuda_session_t
	if rc := int(C.fcuda_session_create(&cs, tf32)); rc != 0 || cs == nil {
		return nil, nil, fmt.Errorf("cuda: fcuda_session_create failed (rc=%d)", rc)
	}
	s := &cudaSession{
		be:    c,
		cSess: cs,
	}
	var closeOnce sync.Once
	closeFn := func() {
		closeOnce.Do(func() {
			s.close()
		})
	}
	return s, closeFn, nil
}

func (s *cudaSession) close() {
	if s == nil || !s.closed.CompareAndSwap(false, true) {
		return
	}
	s.mu.Lock()
	s.recycleLocked()
	cs := s.cSess
	s.cSess = nil
	s.mu.Unlock()
	if cs != nil {
		C.fcuda_session_destroy(cs)
	}
}

func (s *cudaSession) Name() string                        { return s.be.Name() }
func (s *cudaSession) Tier() string                        { return s.be.Tier() }
func (s *cudaSession) Class() CorrectnessClass             { return s.be.Class() }
func (s *cudaSession) Caps() Caps                          { return s.be.Caps() }
func (s *cudaSession) Host(t Tensor) ([]float32, bool)     { return nil, false }
func (s *cudaSession) DeviceFaultLatch() *DeviceFaultLatch { return s.be.DeviceFaultLatch() }
func (s *cudaSession) DeviceLocalCeiling() (int64, bool)   { return s.be.DeviceLocalCeiling() }
func (s *cudaSession) SupportsDeviceWeightDtype(dt Dtype) bool {
	return s.be.SupportsDeviceWeightDtype(dt)
}
func (s *cudaSession) GraphBegin() bool { return false }

func (s *cudaSession) devTr(shape []int, dt Dtype) (Tensor, *cudaBuf) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.devTrLocked(shape, dt)
}

func (s *cudaSession) devTrLocked(shape []int, dt Dtype) (Tensor, *cudaBuf) {
	elems := 1
	for _, d := range shape {
		elems *= d
	}
	n := elems * dt.Bytes()
	if n == 0 {
		n = 4
	}
	if s.cSess == nil {
		panic("cuda: session is closed")
	}
	p := C.fcuda_session_malloc(s.cSess, C.size_t(n))
	if p == nil {
		panic(&CUDAOpError{Op: "Alloc", Site: "session-malloc", Msg: fmt.Sprintf("cudaMalloc(%d bytes) failed", n)})
	}
	b := &cudaBuf{
		ptr:     p,
		n:       n,
		class:   MemoryActivation,
		sess:    s,
		bornGen: s.fenceGen.Load(),
	}
	s.transient = append(s.transient, b)
	return makeTensor(s.be, dt, RowMajor, shape, nil, b), b
}

func (s *cudaSession) bufPtr(t Tensor) unsafe.Pointer {
	b := t.buf.(*cudaBuf)
	if err := b.invalidStateError("buffer"); err != nil {
		panic(err)
	}
	return b.ptr
}

func (s *cudaSession) cf(t Tensor) *C.float {
	return (*C.float)(s.bufPtr(t))
}

func (s *cudaSession) Upload(t Tensor, as Dtype) Tensor {
	if len(t.Shape) >= 2 {
		return s.be.Upload(t, as)
	}
	// Rank-1 / scalar activation or bias: upload on this session's stream without cudaMu.
	if t.Dtype != F32 {
		return s.be.Upload(t, as)
	}
	hb, ok := t.buf.(HostBuffer)
	if !ok {
		panic(&CUDAOpError{Op: "Upload", Site: "session-upload", Msg: "cuda Upload expects host data", Class: MemoryActivation})
	}
	src := hb.F32()
	nbytes := len(src) * 4
	s.mu.Lock()
	if s.cSess == nil {
		s.mu.Unlock()
		panic("cuda: session is closed")
	}
	allocBytes := nbytes
	if allocBytes == 0 {
		allocBytes = 4
	}
	p := C.fcuda_session_malloc(s.cSess, C.size_t(allocBytes))
	if p == nil {
		s.mu.Unlock()
		panic(&CUDAOpError{Op: "Upload", Site: "session-upload", Msg: "session malloc failed"})
	}
	if nbytes > 0 {
		if rc := int(C.fcuda_session_h2d_async(s.cSess, p, unsafe.Pointer(&src[0]), C.size_t(nbytes))); rc != 0 {
			C.fcuda_session_free(s.cSess, p)
			s.mu.Unlock()
			panic(&CUDAOpError{Op: "Upload", Site: "session-h2d", Code: rc, Msg: "session h2d failed"})
		}
	}
	s.mu.Unlock()
	b := &cudaBuf{ptr: p, n: allocBytes, class: MemoryActivation, sess: s}
	return makeTensor(s.be, F32, t.Layout, append([]int(nil), t.Shape...), nil, b)
}

func (s *cudaSession) Read(t Tensor) []float32 {
	b := t.buf.(*cudaBuf)
	n := t.Numel()
	out := make([]float32, n)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cSess == nil {
		panic("cuda: session is closed")
	}
	if n == 0 {
		C.fcuda_session_sync(s.cSess)
		s.fenceGen.Add(1)
		return out
	}
	if b.ptr == nil {
		panic(&CUDAOpError{Op: "Read", Site: "session-d2h", Msg: "session buffer is freed"})
	}
	// Never hold cudaMu across cudaStreamSynchronize.
	if rc := int(C.fcuda_session_d2h_async(s.cSess, unsafe.Pointer(&out[0]), b.ptr, C.size_t(n*4))); rc != 0 {
		panic(&CUDAOpError{Op: "Read", Site: "session-d2h", Code: rc, Msg: "session d2h failed"})
	}
	s.fenceGen.Add(1)
	return out
}

func (s *cudaSession) Argmax(logits Tensor) int {
	b := logits.buf.(*cudaBuf)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cSess == nil {
		panic("cuda: session is closed")
	}
	if b.ptr == nil {
		panic(&CUDAOpError{Op: "Argmax", Site: "session-argmax", Msg: "session argmax buffer is freed"})
	}
	// Never hold cudaMu across cudaStreamSynchronize.
	idx := int(C.fcuda_session_argmax_f32(s.cSess, (*C.float)(b.ptr), C.int(logits.Numel())))
	if idx < 0 {
		panic(&CUDAOpError{Op: "Argmax", Site: "session-argmax", Msg: "session argmax failed"})
	}
	s.fenceGen.Add(1)
	return idx
}

func (s *cudaSession) Free(t Tensor) {
	b, ok := t.buf.(*cudaBuf)
	if !ok || b == nil || b.view {
		return
	}
	if b.sess == s {
		s.mu.Lock()
		if b.ptr != nil {
			if s.cSess != nil {
				C.fcuda_session_free(s.cSess, b.ptr)
			}
			b.ptr = nil
		}
		s.mu.Unlock()
		return
	}
	if b.ptr == nil {
		return
	}
	s.be.Free(t)
}

func (s *cudaSession) Recycle() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.recycleLocked()
}

func (s *cudaSession) recycleLocked() {
	if s.cSess == nil {
		return
	}
	for _, b := range s.transient {
		if b != nil && b.ptr != nil {
			C.fcuda_session_free(s.cSess, b.ptr)
			b.ptr = nil
		}
	}
	clear(s.transient)
	s.transient = s.transient[:0]
}

func (s *cudaSession) MatMul(w, x Tensor) Tensor {
	return s.BatchedMatMul(w, x, 1)
}

func (s *cudaSession) BatchedMatMul(w, X Tensor, P int) Tensor {
	out, in := w.Shape[0], w.Shape[1]
	shape := []int{out}
	if len(X.Shape) == 2 || P > 1 {
		shape = []int{P, out}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	y, _ := s.devTrLocked(shape, F32)
	wb := w.buf.(*cudaBuf)
	var rc C.int
	switch w.Dtype {
	case F32:
		rc = C.fcuda_session_matmul_f32(s.cSess, (*C.float)(wb.ptr), s.cf(X), s.cf(y), C.int(out), C.int(in), C.int(P))
	case F16:
		rc = C.fcuda_session_matmul_f16(s.cSess, wb.ptr, s.cf(X), s.cf(y), C.int(out), C.int(in), C.int(P), colMajorFlag(w))
	case Q8_0:
		rc = C.fcuda_session_q8_matmul_f32(s.cSess, (*C.int8_t)(wb.ptr), (*C.float)(wb.scales), s.cf(X), s.cf(y), C.int(out), C.int(in), C.int(P), C.int(w.Quant.Block))
	case Q4_K:
		rc = C.fcuda_session_q4k_matmul_f32(s.cSess, (*C.uint8_t)(wb.ptr), s.cf(X), s.cf(y), C.int(out), C.int(in), C.int(P))
	default:
		panic(&CUDAOpError{Op: "MatMul", Site: "session-matmul", Msg: fmt.Sprintf("unsupported session weight dtype %s", w.Dtype)})
	}
	if rc != 0 {
		panic(&CUDAOpError{Op: "MatMul", Site: "session-matmul", Code: int(rc), Msg: "session matmul failed"})
	}
	return y
}

func (s *cudaSession) RMSNorm(x, weight Tensor, eps float32) Tensor {
	n := weight.Numel()
	rows := x.Numel() / n
	s.mu.Lock()
	defer s.mu.Unlock()
	y, _ := s.devTrLocked(append([]int(nil), x.Shape...), F32)
	C.fcuda_session_rmsnorm_f32(s.cSess, s.cf(x), s.cf(weight), s.cf(y), C.int(rows), C.int(n), C.float(eps))
	return y
}

func (s *cudaSession) RoPE(x Tensor, pos, nHeads, headDim int, theta float64) Tensor {
	s.mu.Lock()
	defer s.mu.Unlock()
	y, ybuf := s.devTrLocked(append([]int(nil), x.Shape...), F32)
	C.fcuda_session_d2d_async(s.cSess, ybuf.ptr, s.bufPtr(x), C.size_t(x.Numel()*4))
	C.fcuda_session_rope_f32(s.cSess, s.cf(y), C.int(pos), C.int(nHeads), C.int(headDim), C.double(theta))
	return y
}

func (s *cudaSession) SwiGLU(gate, up Tensor) Tensor {
	s.mu.Lock()
	defer s.mu.Unlock()
	y, _ := s.devTrLocked(append([]int(nil), gate.Shape...), F32)
	C.fcuda_session_swiglu_f32(s.cSess, s.cf(gate), s.cf(up), s.cf(y), C.int(gate.Numel()))
	return y
}

func (s *cudaSession) AddInPlace(dst, src Tensor) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cSess == nil {
		panic("cuda: session is closed")
	}
	C.fcuda_session_add_f32(s.cSess, s.cf(dst), s.cf(src), C.int(dst.Numel()))
}

func (s *cudaSession) AddBias(dst, bias Tensor) {
	width := bias.Numel()
	rows := dst.Numel() / width
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cSess == nil {
		panic("cuda: session is closed")
	}
	C.fcuda_session_add_bias_f32(s.cSess, s.cf(dst), s.cf(bias), C.int(rows), C.int(width))
}

func (s *cudaSession) Attention(q Tensor, kv KVStore, layer int, causal bool, grp int, scale float32) Tensor {
	skv := kv.(*cudaSessionKV)
	hd, nKV := skv.cfg.HeadDim, skv.cfg.NumKVHeads
	nH := grp * nKV
	w := nKV * hd
	s.mu.Lock()
	defer s.mu.Unlock()
	nPos := skv.K[layer].len / w
	out, _ := s.devTrLocked([]int{nH * hd}, F32)
	C.fcuda_session_flash_attention_f32(s.cSess, s.cf(q),
		(*C.float)(skv.K[layer].ptr), (*C.float)(skv.V[layer].ptr),
		s.cf(out), C.int(nPos), C.int(0), C.int(nH), C.int(nKV), C.int(hd), C.float(scale))
	return out
}

func (s *cudaSession) NewKV(cfg KVConfig) KVStore {
	if cfg.Precision != 0 && cfg.Precision != KVPrecisionF32 {
		return s.be.NewKV(cfg)
	}
	return &cudaSessionKV{
		sess: s,
		cfg:  cfg,
		K:    make([]dslice, cfg.NumLayers),
		V:    make([]dslice, cfg.NumLayers),
	}
}

type cudaSessionKV struct {
	sess *cudaSession
	cfg  KVConfig
	K, V []dslice
	pos  []int
}

func (k *cudaSessionKV) ensureSliceLocked(s *dslice, need int) {
	if need <= s.cap {
		return
	}
	if k.sess.cSess == nil {
		panic("cuda: session is closed")
	}
	newCap := s.cap * 2
	if newCap < 256*k.cfg.NumKVHeads*k.cfg.HeadDim {
		newCap = 256 * k.cfg.NumKVHeads * k.cfg.HeadDim
	}
	if newCap < need {
		newCap = need
	}
	np := C.fcuda_session_malloc(k.sess.cSess, C.size_t(newCap*4))
	if np == nil {
		panic(&CUDAOpError{Op: "NewKV", Site: "session-kv-grow", Msg: "session KV malloc failed"})
	}
	if s.len > 0 && s.ptr != nil {
		C.fcuda_session_d2d_async(k.sess.cSess, np, s.ptr, C.size_t(s.len*4))
		C.fcuda_session_free(k.sess.cSess, s.ptr)
	}
	s.ptr = np
	s.cap = newCap
}

func (k *cudaSessionKV) AppendKV(layer int, _, kRow, vRow Tensor, pos int) {
	w := k.cfg.NumKVHeads * k.cfg.HeadDim
	off := pos * w
	need := off + w
	k.sess.mu.Lock()
	defer k.sess.mu.Unlock()
	if k.sess.cSess == nil {
		panic("cuda: session is closed")
	}
	k.ensureSliceLocked(&k.K[layer], need)
	k.ensureSliceLocked(&k.V[layer], need)
	C.fcuda_session_kv_write(k.sess.cSess, (*C.float)(k.K[layer].ptr), k.sess.cf(kRow), C.int(off), C.int(w))
	C.fcuda_session_kv_write(k.sess.cSess, (*C.float)(k.V[layer].ptr), k.sess.cf(vRow), C.int(off), C.int(w))
	if need > k.K[layer].len {
		k.K[layer].len = need
		k.V[layer].len = need
	}
	if layer == 0 && len(k.pos) < need/w {
		k.pos = append(k.pos, pos)
	}
}

func (k *cudaSessionKV) Pos() []int {
	return append([]int(nil), k.pos...)
}

func (k *cudaSessionKV) ResidentBytes() int64 {
	var total int64
	for l := range k.K {
		total += int64(k.K[l].cap*4 + k.V[l].cap*4)
	}
	return total
}

func (k *cudaSessionKV) Len() int {
	w := k.cfg.NumKVHeads * k.cfg.HeadDim
	if w == 0 || len(k.K) == 0 {
		return 0
	}
	return k.K[0].len / w
}

func (k *cudaSessionKV) KeysView(layer int) Tensor {
	return makeTensor(k.sess.be, F32, RowMajor, []int{k.K[layer].len}, nil, &cudaBuf{ptr: k.K[layer].ptr, n: k.K[layer].len * 4, view: true})
}

func (k *cudaSessionKV) ValuesView(layer int) Tensor {
	return makeTensor(k.sess.be, F32, RowMajor, []int{k.V[layer].len}, nil, &cudaBuf{ptr: k.V[layer].ptr, n: k.V[layer].len * 4, view: true})
}

func (k *cudaSessionKV) Reset() {
	if k.sess != nil {
		k.sess.mu.Lock()
		defer k.sess.mu.Unlock()
	}
	for l := range k.K {
		k.K[l].len = 0
		k.V[l].len = 0
	}
	k.pos = k.pos[:0]
}

func (k *cudaSessionKV) Evict(from, n int) int {
	w := k.cfg.NumKVHeads * k.cfg.HeadDim
	if w <= 0 || from < 0 || n <= 0 || len(k.K) == 0 {
		return 0
	}
	if k.sess != nil {
		k.sess.mu.Lock()
		defer k.sess.mu.Unlock()
	}
	cur := k.K[0].len / w
	if from >= cur {
		return 0
	}
	end := cur
	if n < cur-from {
		end = from + n
	}
	drop := end - from
	tail := cur - end
	if tail > 0 && (k.sess == nil || k.sess.cSess == nil) {
		panic("cuda: session is closed")
	}
	for l := range k.K {
		if tail > 0 {
			tailBytes := C.size_t(tail * w * 4)
			dstOff := unsafe.Add(k.K[l].ptr, from*w*4)
			srcOff := unsafe.Add(k.K[l].ptr, end*w*4)
			C.fcuda_session_d2d_async(k.sess.cSess, dstOff, srcOff, tailBytes)
			dstVOff := unsafe.Add(k.V[l].ptr, from*w*4)
			srcVOff := unsafe.Add(k.V[l].ptr, end*w*4)
			C.fcuda_session_d2d_async(k.sess.cSess, dstVOff, srcVOff, tailBytes)
		}
		k.K[l].len = (cur - drop) * w
		k.V[l].len = (cur - drop) * w
	}
	if from < len(k.pos) {
		posEnd := end
		if posEnd > len(k.pos) {
			posEnd = len(k.pos)
		}
		k.pos = append(k.pos[:from], k.pos[posEnd:]...)
		for i := range k.pos {
			k.pos[i] = i
		}
	}
	return drop
}

func (k *cudaSessionKV) Clone() KVStore {
	k.sess.mu.Lock()
	defer k.sess.mu.Unlock()
	if k.sess.cSess == nil {
		panic("cuda: session is closed")
	}
	cp := &cudaSessionKV{
		sess: k.sess,
		cfg:  k.cfg,
		K:    make([]dslice, len(k.K)),
		V:    make([]dslice, len(k.V)),
		pos:  append([]int(nil), k.pos...),
	}
	for l := range k.K {
		if k.K[l].len > 0 && k.K[l].ptr != nil {
			cp.ensureSliceLocked(&cp.K[l], k.K[l].len)
			C.fcuda_session_d2d_async(k.sess.cSess, cp.K[l].ptr, k.K[l].ptr, C.size_t(k.K[l].len*4))
			cp.K[l].len = k.K[l].len
		}
		if k.V[l].len > 0 && k.V[l].ptr != nil {
			cp.ensureSliceLocked(&cp.V[l], k.V[l].len)
			C.fcuda_session_d2d_async(k.sess.cSess, cp.V[l].ptr, k.V[l].ptr, C.size_t(k.V[l].len*4))
			cp.V[l].len = k.V[l].len
		}
	}
	return cp
}

func (k *cudaSessionKV) Free() {
	if k == nil || k.sess == nil {
		return
	}
	k.sess.mu.Lock()
	defer k.sess.mu.Unlock()
	for l := range k.K {
		if k.K[l].ptr != nil {
			if k.sess.cSess != nil {
				C.fcuda_session_free(k.sess.cSess, k.K[l].ptr)
			}
			k.K[l].ptr = nil
		}
		if k.V[l].ptr != nil {
			if k.sess.cSess != nil {
				C.fcuda_session_free(k.sess.cSess, k.V[l].ptr)
			}
			k.V[l].ptr = nil
		}
		k.K[l].len, k.K[l].cap = 0, 0
		k.V[l].len, k.V[l].cap = 0, 0
	}
	k.pos = nil
}
