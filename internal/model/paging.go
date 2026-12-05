package model

import "github.com/anthony-chaudhary/fak/internal/compute"

type pagedKernel struct {
	be     compute.Backend
	pageIn int // observable: weights paged in (uploaded fresh) by this kernel; never cached
}

func newPagedKernel(be compute.Backend) *pagedKernel {
	if be == nil {
		be = compute.Default()
	}
	return &pagedKernel{be: be}
}

func (p *pagedKernel) matMul(shape []int, w []float32, x compute.Tensor) []float32 {
	wt := uploadHostF32Class(p.be, shape, w, compute.MemoryOffload, "paged-weight")
	p.pageIn++
	y := p.be.MatMul(wt, x)
	out := append([]float32(nil), p.be.Read(y)...) // materialize before page-out
	p.be.Free(wt)                                  // page OUT: the weight leaves the device
	return out
}
