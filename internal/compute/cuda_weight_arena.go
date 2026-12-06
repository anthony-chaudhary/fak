//go:build cuda && cgo

package compute

import (
	"fmt"
	"unsafe"
)

type CUDAWeightSlab struct {
	be   *cudaBackend
	buf  *cudaBuf
	size int64
}

func (c *cudaBackend) NewWeightSlab(bytes int64, site string) (*CUDAWeightSlab, error) {
	if bytes <= 0 {
		return nil, fmt.Errorf("cuda weight slab: invalid size %d", bytes)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	buf := c.dallocClass(int(bytes), MemoryWeights, site)
	return &CUDAWeightSlab{be: c, buf: buf, size: bytes}, nil
}

func (s *CUDAWeightSlab) Bytes() int64 {
	if s == nil {
		return 0
	}
	return s.size
}

func (s *CUDAWeightSlab) PtrAt(offset int64) unsafe.Pointer {
	if s == nil || s.buf == nil || s.buf.ptr == nil || offset < 0 || offset > s.size {
		return nil
	}
	return unsafe.Add(s.buf.ptr, offset)
}

func (s *CUDAWeightSlab) SliceTensor(offset int64, byteLen int, shape []int, dt Dtype, lo Layout, q *QuantSpec) Tensor {
	sub := &cudaBuf{
		ptr:   s.PtrAt(offset),
		n:     byteLen,
		class: MemoryWeights,
		view:  true,
	}
	return makeTensor(s.be, dt, lo, append([]int(nil), shape...), q, sub)
}

func (s *CUDAWeightSlab) Free() {
	if s == nil || s.buf == nil || s.be == nil {
		return
	}
	s.be.Free(makeTensor(s.be, F32, RowMajor, nil, nil, s.buf))
	s.buf = nil
}
