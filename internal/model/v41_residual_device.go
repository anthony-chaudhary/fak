package model

import (
	"errors"
	"slices"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// errV41DeviceStreams reports a malformed or foreign device stream panel.
var errV41DeviceStreams = errors.New("model: invalid V4.1 device-resident stream panel")

type v41DeviceStreams struct {
	be     compute.Backend
	t      compute.Tensor
	rows   int
	hidden int
}

func newV41DeviceStreams(be compute.Backend, t compute.Tensor) (*v41DeviceStreams, error) {
	if !v41DeviceStreamsShapeOK(be, t) {
		return nil, errV41DeviceStreams
	}
	return &v41DeviceStreams{be: be, t: t, rows: t.Shape[0], hidden: t.Shape[2]}, nil
}

func v41DeviceStreamsShapeOK(be compute.Backend, t compute.Tensor) bool {
	return be != nil && t.Buf() != nil && t.Backend() == be && t.Dtype == compute.F32 && t.Layout == compute.RowMajor &&
		t.Quant == nil && len(t.Shape) == 3 && t.Shape[0] > 0 && t.Shape[1] == compute.V41MHCStreams && t.Shape[2] > 0
}

// Tensor lends the [rows, 4, hidden] panel.
func (d *v41DeviceStreams) Tensor() compute.Tensor { return d.t }

// Flat lends the same buffer viewed as [rows, 4*hidden], the mHC projection input.
func (d *v41DeviceStreams) Flat() compute.Tensor {
	view := d.t
	view.Shape = []int{d.rows, compute.V41MHCStreams * d.hidden}
	return view
}

func (d *v41DeviceStreams) Rows() int   { return d.rows }
func (d *v41DeviceStreams) Hidden() int { return d.hidden }

func (d *v41DeviceStreams) Replace(next compute.Tensor) error {
	if d == nil || d.t.Buf() == nil || !v41DeviceStreamsShapeOK(d.be, next) || !slices.Equal(next.Shape, d.t.Shape) || next.Buf() == d.t.Buf() {
		return errV41DeviceStreams
	}
	old := d.t
	d.t = next
	d.be.Free(old)
	return nil
}

func (d *v41DeviceStreams) ReadHost() ([][][]float32, error) {
	if d == nil || d.t.Buf() == nil {
		return nil, errV41DeviceStreams
	}
	values := d.be.Read(d.t)
	if len(values) != d.rows*compute.V41MHCStreams*d.hidden {
		return nil, errV41DeviceStreams
	}
	flat := append([]float32(nil), values...)
	out := make([][][]float32, d.rows)
	for r := range out {
		out[r] = make([][]float32, compute.V41MHCStreams)
		for h := range out[r] {
			base := (r*compute.V41MHCStreams + h) * d.hidden
			out[r][h] = flat[base : base+d.hidden : base+d.hidden]
		}
	}
	return out, nil
}

// Free releases the panel; later calls are no-ops.
func (d *v41DeviceStreams) Free() {
	if d == nil || d.t.Buf() == nil {
		return
	}
	owned := d.t
	d.t = compute.Tensor{}
	d.be.Free(owned)
}
