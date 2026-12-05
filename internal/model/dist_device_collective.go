package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type devicePGCollective struct {
	be compute.Backend
	pg compute.ProcessGroupBackend
}

func NewDevicePGCollective(be compute.Backend) (Collective, error) {
	if be == nil {
		return nil, fmt.Errorf("model: NewDevicePGCollective got a nil backend")
	}
	pg, ok := be.(compute.ProcessGroupBackend)
	if !ok {
		return nil, fmt.Errorf("model: backend %q does not implement the ProcessGroupBackend seam", be.Name())
	}
	return devicePGCollective{be: be, pg: pg}, nil
}

func (d devicePGCollective) AllReduceSum(parts [][]float32) ([]float32, error) {
	if len(parts) != 1 {
		return nil, fmt.Errorf("model: devicePGCollective.AllReduceSum expects this rank's single part, got %d (a distributed collective holds only its own part)", len(parts))
	}
	t := compute.NewF32(d.be, []int{len(parts[0])}, parts[0])
	up := d.be.Upload(t, compute.F32)
	defer d.be.Free(up)
	out, err := d.pg.AllReduceSumPG(up)
	if err != nil {
		return nil, err
	}
	if out.Buf() != nil && out.Buf() != up.Buf() {
		defer d.be.Free(out)
	}
	return d.be.Read(out), nil
}

func (d devicePGCollective) AllGather(parts [][]float32, p TPPlan) ([]float32, error) {
	return nil, fmt.Errorf("model: devicePGCollective does not implement AllGather (expert-parallel reduces [H] partials through AllReduceSum, it never gathers expert bands)")
}

// devicePGCollective is a drop-in for the model Collective seam.
var _ Collective = devicePGCollective{}
