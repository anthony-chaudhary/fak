// SPDX-License-Identifier: Apache-2.0
// Manifold-constrained hyper-connections (mHC) multi-stream residual mixing for DFly2.

package model

import (
	"errors"
	"fmt"
	"math"
)

const (
	dfly2DefaultHCMult          = 4
	dfly2DefaultHCSinkhornIters = 20
	dfly2DefaultHCEps           = float32(1e-6)
)

// DFly2MHCWeights holds the learnable mHC projection, scaling, and bias
// parameters for one sub-layer residual mixing step.
type DFly2MHCWeights struct {
	HCMult        int       // number of residual streams (4)
	SinkhornIters int       // Sinkhorn-Knopp iterations (default 20)
	HCEps         float32   // numerical epsilon for Sinkhorn and pre-mix (default 1e-6)
	NormEps       float32   // RMS normalization epsilon (default 1e-6)
	Fn            []float32 // [(2+HCMult)*HCMult, HCMult*HiddenSize]
	Scale         []float32 // [3] (pre, post, comb)
	Base          []float32 // [(2+HCMult)*HCMult]
}

// DFly2MHCMix holds the per-token pre, post, and doubly-stochastic comb weights.
type DFly2MHCMix struct {
	Pre  []float32 // [HCMult]
	Post []float32 // [HCMult]
	Comb []float32 // [HCMult*HCMult], row-major [src, dst]
}

func (w DFly2MHCWeights) normalized(hiddenSize int) (DFly2MHCWeights, error) {
	if hiddenSize <= 0 {
		return w, fmt.Errorf("dfly2: mHC hiddenSize must be positive, got %d", hiddenSize)
	}
	if w.HCMult == 0 {
		w.HCMult = dfly2DefaultHCMult
	}
	if w.HCMult != 4 {
		return w, fmt.Errorf("dfly2: mHC hc_mult must be 4, got %d", w.HCMult)
	}
	if w.SinkhornIters == 0 {
		w.SinkhornIters = dfly2DefaultHCSinkhornIters
	}
	if w.SinkhornIters < 1 {
		return w, fmt.Errorf("dfly2: mHC sinkhorn_iters must be >= 1, got %d", w.SinkhornIters)
	}
	if w.HCEps == 0 {
		w.HCEps = dfly2DefaultHCEps
	}
	if w.NormEps == 0 {
		w.NormEps = dfly2DefaultHCEps
	}
	mixDim := (2 + w.HCMult) * w.HCMult
	if len(w.Fn) != mixDim*w.HCMult*hiddenSize {
		return w, fmt.Errorf("dfly2: mHC fn length %d, want %d", len(w.Fn), mixDim*w.HCMult*hiddenSize)
	}
	if len(w.Scale) != 3 {
		return w, fmt.Errorf("dfly2: mHC scale length %d, want 3", len(w.Scale))
	}
	if len(w.Base) != mixDim {
		return w, fmt.Errorf("dfly2: mHC base length %d, want %d", len(w.Base), mixDim)
	}
	return w, nil
}

// DFly2MHCMixes computes per-token pre, post, and doubly-stochastic comb
// coefficients from multi-stream hidden states h [rows, HCMult, hiddenSize]
// using v41MHCSplit.
func DFly2MHCMixes(h []float32, rows, hiddenSize int, w DFly2MHCWeights) ([]DFly2MHCMix, error) {
	if rows <= 0 {
		return nil, fmt.Errorf("dfly2: mHC rows must be positive, got %d", rows)
	}
	nw, err := w.normalized(hiddenSize)
	if err != nil {
		return nil, err
	}
	streamWidth := nw.HCMult * hiddenSize
	if len(h) != rows*streamWidth {
		return nil, fmt.Errorf("dfly2: mHC input length %d, want %d", len(h), rows*streamWidth)
	}

	rawMixes, err := dfly2Linear(h, nw.Fn, rows, streamWidth, (2+nw.HCMult)*nw.HCMult)
	if err != nil {
		return nil, err
	}
	mixDim := (2 + nw.HCMult) * nw.HCMult
	out := make([]DFly2MHCMix, rows)
	for r := 0; r < rows; r++ {
		rowH := h[r*streamWidth : (r+1)*streamWidth]
		var sumSq float32
		for _, v := range rowH {
			if !finite32(v) {
				return nil, fmt.Errorf("dfly2: non-finite mHC input at row %d", r)
			}
			sumSq += v * v
		}
		rsqrt := float32(1.0 / math.Sqrt(float64(sumSq/float32(streamWidth)+nw.NormEps)))
		rowMix := make([]float32, mixDim)
		base := r * mixDim
		for i := 0; i < mixDim; i++ {
			rowMix[i] = rawMixes[base+i] * rsqrt
		}
		split, err := v41MHCSplit(rowMix, nw.Scale, nw.Base, nw.HCMult, nw.SinkhornIters, nw.HCEps)
		if err != nil {
			return nil, err
		}
		out[r] = DFly2MHCMix{Pre: split.pre, Post: split.post, Comb: split.comb}
	}
	return out, nil
}

// DFly2MHCPre collapses multi-stream hidden states h [rows, HCMult, hiddenSize]
// into [rows, hiddenSize] using v41MHCPre.
func DFly2MHCPre(h []float32, rows, hiddenSize int, mixes []DFly2MHCMix) ([]float32, error) {
	if rows <= 0 || hiddenSize <= 0 {
		return nil, fmt.Errorf("dfly2: invalid mHC pre shape rows=%d hidden=%d", rows, hiddenSize)
	}
	if len(mixes) != rows {
		return nil, fmt.Errorf("dfly2: mHC mixes length %d, want %d", len(mixes), rows)
	}
	const hc = 4
	if len(h) != rows*hc*hiddenSize {
		return nil, fmt.Errorf("dfly2: mHC input length %d, want %d", len(h), rows*hc*hiddenSize)
	}
	out := make([]float32, rows*hiddenSize)
	streams := make([][]float32, hc)
	for r := 0; r < rows; r++ {
		base := r * hc * hiddenSize
		for k := 0; k < hc; k++ {
			streams[k] = h[base+k*hiddenSize : base+(k+1)*hiddenSize]
		}
		collapsed, err := v41MHCPre(streams, mixes[r].Pre)
		if err != nil {
			return nil, err
		}
		copy(out[r*hiddenSize:(r+1)*hiddenSize], collapsed)
	}
	return out, nil
}

// DFly2MHCPost refills multi-stream residual states [rows, HCMult, hiddenSize]
// from sub-layer output x [rows, hiddenSize] and residual [rows, HCMult, hiddenSize]
// using v41MHCPost.
func DFly2MHCPost(x, residual []float32, rows, hiddenSize int, mixes []DFly2MHCMix) ([]float32, error) {
	if rows <= 0 || hiddenSize <= 0 {
		return nil, fmt.Errorf("dfly2: invalid mHC post shape rows=%d hidden=%d", rows, hiddenSize)
	}
	if len(mixes) != rows {
		return nil, fmt.Errorf("dfly2: mHC mixes length %d, want %d", len(mixes), rows)
	}
	const hc = 4
	if len(x) != rows*hiddenSize || len(residual) != rows*hc*hiddenSize {
		return nil, fmt.Errorf("dfly2: mHC post tensor length mismatch")
	}
	out := make([]float32, rows*hc*hiddenSize)
	resStreams := make([][]float32, hc)
	for r := 0; r < rows; r++ {
		rBase := r * hc * hiddenSize
		for k := 0; k < hc; k++ {
			resStreams[k] = residual[rBase+k*hiddenSize : rBase+(k+1)*hiddenSize]
		}
		refilled, err := v41MHCPost(x[r*hiddenSize:(r+1)*hiddenSize], resStreams, mixes[r].Post, mixes[r].Comb)
		if err != nil {
			return nil, err
		}
		for k := 0; k < hc; k++ {
			copy(out[rBase+k*hiddenSize:rBase+(k+1)*hiddenSize], refilled[k])
		}
	}
	return out, nil
}

// DFly2MHCStep executes one complete mHC sub-layer step: computes mixes from
// multi-stream h, collapses h via DFly2MHCPre, runs sublayer(collapsed), and
// updates all streams via DFly2MHCPost.
func DFly2MHCStep(
	h []float32,
	rows, hiddenSize int,
	w DFly2MHCWeights,
	sublayer func(collapsed []float32) ([]float32, error),
) ([]float32, error) {
	if sublayer == nil {
		return nil, errors.New("dfly2: mHC sublayer callback is nil")
	}
	mixes, err := DFly2MHCMixes(h, rows, hiddenSize, w)
	if err != nil {
		return nil, err
	}
	collapsed, err := DFly2MHCPre(h, rows, hiddenSize, mixes)
	if err != nil {
		return nil, err
	}
	delta, err := sublayer(collapsed)
	if err != nil {
		return nil, err
	}
	return DFly2MHCPost(delta, h, rows, hiddenSize, mixes)
}
