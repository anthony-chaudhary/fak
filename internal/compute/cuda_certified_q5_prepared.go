//go:build cuda && cgo

package compute

/*
#include "cuda/certified_q5_prepared.h"
*/
import "C"

import "fmt"

// Ink2CertifiedQ5Prepared is a diagnostic launch plan for one head geometry.
// Its workspace is owned by the caller for the lifetime of any captured graph.
type Ink2CertifiedQ5Prepared struct {
	owner *cudaBackend
	plan  C.fak_certified_q5_prepared
}

func (p *Ink2CertifiedQ5Prepared) WorkspaceWords() (activation, fixup int) {
	return int(p.plan.activation_bytes / 4), int(p.plan.fixup_bytes / 4)
}

func (c *cudaBackend) Ink2CertifiedQ5Prepare(rows int) (*Ink2CertifiedQ5Prepared, error) {
	if !cudaQ56KMMQQualification || rows < 8 || rows > 56 {
		return nil, fmt.Errorf("invalid prepared Q5 head geometry")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	p := &Ink2CertifiedQ5Prepared{owner: c}
	if err := ink2Status("prepared Q5 plan", C.fcuda_certified_q5_prepare(C.int(rows), &p.plan)); err != nil {
		return nil, err
	}
	return p, nil
}

func (c *cudaBackend) Ink2CertifiedQ5PreparedMultiply(p *Ink2CertifiedQ5Prepared, w Tensor, x, y, activation, fixup Ink2Ref) error {
	if p == nil || p.owner != c || !c.certifiedQ5Weight(w) || x.Off%4 != 0 || activation.Off%4 != 0 {
		return fmt.Errorf("invalid prepared Q5 owner, weight, or alignment")
	}
	activationWords, fixupWords := p.WorkspaceWords()
	rows := int(p.plan.rows)
	ranges := []struct {
		ref   Ink2Ref
		words int
	}{
		{x, rows * certifiedHeadHidden}, {y, rows * certifiedHeadStride},
		{activation, activationWords}, {fixup, fixupWords},
	}
	for i, a := range ranges {
		if a.words == 0 {
			if a.ref.T.Buf() != nil {
				return fmt.Errorf("unexpected prepared Q5 fixup storage")
			}
			continue
		}
		if !c.certifiedQ5Span(a.ref, a.words) || a.ref.T.Buf() == w.Buf() {
			return fmt.Errorf("invalid prepared Q5 span %d", i)
		}
		for _, b := range ranges[:i] {
			if a.ref.T.Buf() == b.ref.T.Buf() && a.ref.Off < b.ref.Off+b.words && b.ref.Off < a.ref.Off+a.words {
				return fmt.Errorf("overlapping prepared Q5 span %d", i)
			}
		}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	b := c.cudaBufForSubmit(w)
	if b.n < certifiedHeadStride*(certifiedHeadHidden/256)*176 {
		return fmt.Errorf("prepared Q5 weight buffer is too short")
	}
	return ink2Status("prepared Q5 multiply", C.fcuda_certified_q5_prepared_multiply(
		(*C.uchar)(b.ptr), c.ink2F(x), c.ink2F(y), c.ink2Ptr(activation), c.ink2F(fixup), &p.plan))
}
