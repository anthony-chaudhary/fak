package model

import (
	"context"
	"errors"
	"fmt"
	"math"
)

type DSpineAttentionDirection int

const (
	DSpineCausal DSpineAttentionDirection = iota
	DSpineBidirectional
	DSpineSlidingWindow
)

// String renders the direction for receipts.
func (d DSpineAttentionDirection) String() string {
	switch d {
	case DSpineCausal:
		return "causal"
	case DSpineBidirectional:
		return "bidirectional"
	case DSpineSlidingWindow:
		return "sliding-window"
	default:
		return "unknown"
	}
}

func (d DSpineAttentionDirection) truncationSafe() bool {
	return d == DSpineCausal || d == DSpineSlidingWindow
}

type DSpineLayerSpec struct {
	Direction DSpineAttentionDirection
	Window    int
}

var (
	ErrDSpineDisabled = errors.New("model: dspine bridge is disabled; plain DFlash behavior applies")

	ErrDSpineConfigInvalid = errors.New("model: dspine bridge config is invalid")

	ErrDSpineContractVersion            = errors.New("model: dspine checkpoint version stamp must equal 1")
	ErrDSpineContractTerminalEnabled    = errors.New("model: dspine terminal-enabled bridge is not supported")
	ErrDSpineContractWritesDependent    = errors.New("model: dspine per-layer writes are not independent")
	ErrDSpineContractDecodeNonSerial    = errors.New("model: dspine decode mode is not serial")
	ErrDSpineContractSelectorCoLocated  = errors.New("model: dspine selector and convolution are co-located")
	ErrDSpineContractFinalWrite         = errors.New("model: dspine final-layer write is missing or out of range")
	ErrDSpineContractRefinementWidths   = errors.New("model: dspine refinement widths disagree")
	ErrDSpineContractTopK               = errors.New("model: dspine top-k is outside [2,64]")
	ErrDSpineContractTerminalProjection = errors.New("model: dspine terminal projection is non-zero despite a disabled terminal")

	ErrDSpineTruncationRefused = errors.New("model: dspine block truncation is refused for a non-block-causal head")

	ErrDSpineWalkDeadEnd = errors.New("model: dspine lattice walk reached a dead end")
)

type DSpineCheckpointContract struct {
	// Version is the int64 version-stamp tensor value; it must equal 1.
	Version           int64
	TerminalEnabled   bool
	WritesIndependent bool
	// SerialDecode declares the serial decode mode; parallel decode refuses.
	SerialDecode      bool
	SelectorSeparated bool
	FinalLayerWrite   int
	RefinementWidths  []int
	// TopK is the checkpoint-declared refinement top-k; it must lie in [2, 64].
	TopK               int
	TerminalProjection []float32
}

func (c DSpineCheckpointContract) Validate(numLayers int) error {
	if c.Version != 1 {
		return fmt.Errorf("%w: got %d", ErrDSpineContractVersion, c.Version)
	}
	if c.TerminalEnabled {
		return ErrDSpineContractTerminalEnabled
	}
	if !c.WritesIndependent {
		return ErrDSpineContractWritesDependent
	}
	if !c.SerialDecode {
		return ErrDSpineContractDecodeNonSerial
	}
	if !c.SelectorSeparated {
		return ErrDSpineContractSelectorCoLocated
	}
	if c.FinalLayerWrite < 0 || c.FinalLayerWrite >= numLayers {
		return fmt.Errorf("%w: final write at layer %d of %d", ErrDSpineContractFinalWrite, c.FinalLayerWrite, numLayers)
	}
	if len(c.RefinementWidths) == 0 {
		return fmt.Errorf("%w: no refinement widths declared", ErrDSpineContractRefinementWidths)
	}
	for _, w := range c.RefinementWidths[1:] {
		if w != c.RefinementWidths[0] {
			return fmt.Errorf("%w: slot widths %v disagree", ErrDSpineContractRefinementWidths, c.RefinementWidths)
		}
	}
	if c.TopK < 2 || c.TopK > 64 {
		return fmt.Errorf("%w: top-k=%d", ErrDSpineContractTopK, c.TopK)
	}
	if !c.TerminalEnabled {
		for _, v := range c.TerminalProjection {
			if v != 0 {
				return ErrDSpineContractTerminalProjection
			}
		}
	}
	return nil
}

type DSpineBridgeConfig struct {
	// Enabled requests the DSpine bridge; false keeps plain DFlash behavior.
	Enabled bool
	// Checkpoint is the version-stamped checkpoint contract gate.
	Checkpoint DSpineCheckpointContract
	Layers     []DSpineLayerSpec
	BlockSize  int
	TopK       int
	// Rank is the transfer-space width.
	Rank int
	// MaskToken is the placeholder token embedding for non-anchor block rows.
	MaskToken int
	// Eps is the RMS normalization epsilon.
	Eps float64
}

func (c DSpineBridgeConfig) Validate() error {
	if !c.Enabled {
		return ErrDSpineDisabled
	}
	if len(c.Layers) < 2 {
		return fmt.Errorf("%w: %d layers declared, need at least 2", ErrDSpineConfigInvalid, len(c.Layers))
	}
	if c.BlockSize < 2 {
		return fmt.Errorf("%w: block size %d", ErrDSpineConfigInvalid, c.BlockSize)
	}
	if c.Rank < 1 {
		return fmt.Errorf("%w: rank %d", ErrDSpineConfigInvalid, c.Rank)
	}
	if c.TopK < 2 || c.TopK > 64 {
		return fmt.Errorf("%w: top-k %d outside [2,64]", ErrDSpineConfigInvalid, c.TopK)
	}
	if c.Eps <= 0 || math.IsNaN(c.Eps) || math.IsInf(c.Eps, 0) {
		return fmt.Errorf("%w: eps %v", ErrDSpineConfigInvalid, c.Eps)
	}
	for i, l := range c.Layers {
		switch l.Direction {
		case DSpineCausal, DSpineBidirectional:
			if l.Window != 0 {
				return fmt.Errorf("%w: layer %d window %d on a %s layer", ErrDSpineConfigInvalid, i, l.Window, l.Direction)
			}
		case DSpineSlidingWindow:
			if l.Window < 2 || l.Window > c.BlockSize {
				return fmt.Errorf("%w: layer %d window %d outside [2,%d]", ErrDSpineConfigInvalid, i, l.Window, c.BlockSize)
			}
		default:
			return fmt.Errorf("%w: layer %d direction %v", ErrDSpineConfigInvalid, i, l.Direction)
		}
	}
	return nil
}

type DSpineWeights struct {
	Hidden int
	Rank   int
	Vocab  int
	// Dense is the per-layer dense transform, [layers][Hidden*Hidden] row-major.
	Dense    [][]float32
	Transfer []float32
	Gate     []float32
	Lift     []float32
	// Embed is the shared embedding matrix, [Vocab*Hidden] row-major.
	Embed []float32
	Head  []float32
}

type DSpineBridgeDrafter struct {
	cfg DSpineBridgeConfig
	w   *DSpineWeights
}

func NewDSpineBridge(cfg DSpineBridgeConfig, w *DSpineWeights) (*DSpineBridgeDrafter, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if err := cfg.Checkpoint.Validate(len(cfg.Layers)); err != nil {
		return nil, err
	}
	if w == nil {
		return nil, fmt.Errorf("%w: nil weights", ErrDSpineConfigInvalid)
	}
	if w.Hidden < 1 || w.Rank != cfg.Rank || w.Vocab < 1 {
		return nil, fmt.Errorf("%w: weight geometry hidden=%d rank=%d vocab=%d", ErrDSpineConfigInvalid, w.Hidden, w.Rank, w.Vocab)
	}
	if len(w.Dense) != len(cfg.Layers) {
		return nil, fmt.Errorf("%w: %d dense matrices for %d layers", ErrDSpineConfigInvalid, len(w.Dense), len(cfg.Layers))
	}
	for _, dense := range w.Dense {
		if len(dense) != w.Hidden*w.Hidden {
			return nil, fmt.Errorf("%w: dense width %d for hidden %d", ErrDSpineConfigInvalid, len(dense), w.Hidden)
		}
	}
	if len(w.Transfer) != cfg.Rank*w.Hidden || len(w.Gate) != cfg.Rank*w.Hidden || len(w.Lift) != w.Hidden*cfg.Rank || len(w.Embed) != w.Vocab*w.Hidden || len(w.Head) != w.Vocab*w.Hidden {
		return nil, fmt.Errorf("%w: bridge/embedding/head width", ErrDSpineConfigInvalid)
	}
	if cfg.MaskToken < 0 || cfg.MaskToken >= w.Vocab {
		return nil, fmt.Errorf("%w: mask token %d outside vocab %d", ErrDSpineConfigInvalid, cfg.MaskToken, w.Vocab)
	}
	if cfg.Checkpoint.RefinementWidths[0] != cfg.TopK {
		return nil, fmt.Errorf("%w: checkpoint width %d vs runtime top-k %d", ErrDSpineContractRefinementWidths, cfg.Checkpoint.RefinementWidths[0], cfg.TopK)
	}
	return &DSpineBridgeDrafter{cfg: cfg, w: w}, nil
}

type DSPineLayerTrace struct {
	Norm []float32
	// Out is the layer output features, [rows*Hidden] row-major.
	Out []float32
}

// DSPineForwardTrace is the full forward-pass decomposition.
type DSPineForwardTrace struct {
	Anchor int
	Rows   int
	// Layers is the per-layer trace, index order.
	Layers []DSPineLayerTrace
	// Features is the final-normed feature per row, [rows*Hidden] row-major.
	Features []float32
	// Logits is the target-head logit row per row, [rows*Vocab].
	Logits [][]float32
}

func (d *DSpineBridgeDrafter) Forward(ctx context.Context, anchor, rows int) (DSPineForwardTrace, error) {
	if err := ctx.Err(); err != nil {
		return DSPineForwardTrace{}, err
	}
	if d == nil || d.w == nil {
		return DSPineForwardTrace{}, fmt.Errorf("%w: drafter is nil", ErrDSpineConfigInvalid)
	}
	h, r, b := d.w.Hidden, d.w.Rank, d.cfg.BlockSize
	if anchor < 0 || anchor >= d.w.Vocab {
		return DSPineForwardTrace{}, fmt.Errorf("%w: anchor %d outside vocab %d", ErrDSpineConfigInvalid, anchor, d.w.Vocab)
	}
	if rows < 2 || rows > b {
		return DSPineForwardTrace{}, fmt.Errorf("%w: rows %d outside [2,%d]", ErrDSpineConfigInvalid, rows, b)
	}
	if rows < b && !d.truncationSafe() {
		return DSPineForwardTrace{}, fmt.Errorf("%w: %d rows < trained block %d", ErrDSpineTruncationRefused, rows, b)
	}
	trace := DSPineForwardTrace{Anchor: anchor, Rows: rows}
	x := make([]float32, rows*h)
	anchorEmb := d.w.Embed[anchor*h : (anchor+1)*h]
	maskEmb := d.w.Embed[d.cfg.MaskToken*h : (d.cfg.MaskToken+1)*h]
	copy(x[:h], anchorEmb)
	for i := 1; i < rows; i++ {
		copy(x[i*h:], maskEmb)
	}
	hPrev := []float32(nil)
	for l := range d.cfg.Layers {
		var msgs [][]float32
		if l > 0 {
			msgs = d.dspineBridgeWrite(hPrev, anchorEmb, rows, h, r)
		}
		n := make([]float32, rows*h)
		for i := 0; i < rows; i++ {
			norm := dspineRMS(x[i*h:(i+1)*h], float32(d.cfg.Eps))
			if i >= 1 && l > 0 {
				for k := 0; k < h; k++ {
					norm[k] += msgs[i][k]
				}
			}
			copy(n[i*h:], norm)
		}
		out := make([]float32, rows*h)
		dense := d.w.Dense[l]
		for i := 0; i < rows; i++ {
			proj := dspineRow(dense, n[i*h:(i+1)*h], h, h)
			mix := d.dspineMix(l, i, n, h)
			for k := 0; k < h; k++ {
				out[i*h+k] = x[i*h+k] + proj[k] + mix[k]
			}
		}
		trace.Layers = append(trace.Layers, DSPineLayerTrace{Norm: n, Out: out})
		hPrev = out
	}
	feat := make([]float32, rows*h)
	for i := 0; i < rows; i++ {
		copy(feat[i*h:], dspineRMS(hPrev[i*h:(i+1)*h], float32(d.cfg.Eps)))
	}
	logits := make([][]float32, rows)
	for i := 0; i < rows; i++ {
		logits[i] = dspineRow(d.w.Head, feat[i*h:(i+1)*h], d.w.Vocab, h)
	}
	trace.Features = feat
	trace.Logits = logits
	return trace, nil
}

func (d *DSpineBridgeDrafter) truncationSafe() bool {
	for _, l := range d.cfg.Layers {
		if !l.Direction.truncationSafe() {
			return false
		}
	}
	return true
}

func (d *DSpineBridgeDrafter) dspineBridgeWrite(hPrev []float32, anchorEmb []float32, rows, h, r int) [][]float32 {
	msgs := make([][]float32, rows)
	for i := 1; i < rows; i++ {
		var src []float32
		if i == 1 {
			src = anchorEmb
		} else {
			src = hPrev[(i-1)*h : i*h]
		}
		pred := dspineRow(d.w.Transfer, src, r, h)
		gamma := dspineRow(d.w.Gate, hPrev[i*h:(i+1)*h], r, h)
		gated := make([]float32, r)
		for k := 0; k < r; k++ {
			gated[k] = dspineSigmoid(gamma[k]) * pred[k]
		}
		msgs[i] = dspineRow(d.w.Lift, gated, h, r)
	}
	return msgs
}

func (d *DSpineBridgeDrafter) dspineMix(l, i int, n []float32, h int) []float32 {
	spec := d.cfg.Layers[l]
	start := 0
	if spec.Direction == DSpineSlidingWindow {
		start = i - spec.Window + 1
		if start < 0 {
			start = 0
		}
	}
	out := make([]float32, h)
	for j := start; j <= i; j++ {
		for k := 0; k < h; k++ {
			out[k] += n[j*h+k]
		}
	}
	return out
}

func dspineRMS(v []float32, eps float32) []float32 {
	var ss float32
	for _, x := range v {
		ss += x * x
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(v))+eps)))
	y := make([]float32, len(v))
	for i, x := range v {
		y[i] = x * inv
	}
	return y
}

func dspineRow(w, x []float32, out, in int) []float32 {
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		var s float32
		base := o * in
		for i := 0; i < in; i++ {
			s += w[base+i] * x[i]
		}
		y[o] = s
	}
	return y
}

func dspineSigmoid(g float32) float32 {
	return g / (1 + float32(math.Exp(float64(-g))))
}

func dspineTopK(logits []float32, k int) []int {
	if k < 1 {
		return nil
	}
	cands := make([]int, 0, k)
	for token, value := range logits {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			continue
		}
		at := len(cands)
		for at > 0 && (value > logits[cands[at-1]] || (value == logits[cands[at-1]] && token < cands[at-1])) {
			at--
		}
		if at < k {
			if len(cands) < k {
				cands = append(cands, 0)
			}
			copy(cands[at+1:k], cands[at:k-1])
			cands[at] = token
		}
	}
	return cands
}

type DSPineRefinementTable struct {
	K int
	// Senders is [slot][K] sender token IDs (-1 = sentinel).
	Senders [][]int
	// Candidates is [slot][K] candidate token IDs.
	Candidates [][]int
	// Cells is [slot][K sender][K candidate] refined scores.
	Cells [][][]float32
}

func (d *DSpineBridgeDrafter) Refine(t DSPineForwardTrace) (DSPineRefinementTable, error) {
	if d == nil || d.w == nil {
		return DSPineRefinementTable{}, fmt.Errorf("%w: drafter is nil", ErrDSpineConfigInvalid)
	}
	if t.Rows < 2 || len(t.Layers) != len(d.cfg.Layers) {
		return DSPineRefinementTable{}, fmt.Errorf("%w: trace holds %d rows / %d layers for a %d-layer head", ErrDSpineConfigInvalid, t.Rows, len(t.Layers), len(d.cfg.Layers))
	}
	k := d.cfg.TopK
	h, r := d.w.Hidden, d.w.Rank
	slots := t.Rows - 1
	lastL := len(d.cfg.Layers) - 1
	nLast := t.Layers[lastL].Norm
	hGate := t.Layers[lastL-1].Out
	dense := d.w.Dense[lastL]
	maskEmb := d.w.Embed[d.cfg.MaskToken*h : (d.cfg.MaskToken+1)*h]
	tab := DSPineRefinementTable{K: k, Senders: make([][]int, slots), Candidates: make([][]int, slots), Cells: make([][][]float32, slots)}
	for s := 1; s < t.Rows; s++ {
		cand := dspineTopK(t.Logits[s], k)
		send := make([]int, k)
		if s == 1 {
			send[0] = t.Anchor
			for j := 1; j < k; j++ {
				send[j] = -1
			}
		} else {
			copy(send, dspineTopK(t.Logits[s-1], k))
		}
		tab.Senders[s-1] = send
		tab.Candidates[s-1] = cand
		tab.Cells[s-1] = make([][]float32, k)
		mix := d.dspineMix(lastL, s, nLast, h)
		ns := nLast[s*h : (s+1)*h]
		for si, sigma := range send {
			row := make([]float32, k)
			tab.Cells[s-1][si] = row
			if sigma < 0 {
				for ci := range row {
					row[ci] = float32(math.Inf(-1))
				}
				continue
			}
			sigmaEmb := d.w.Embed[sigma*h : (sigma+1)*h]
			pred := dspineRow(d.w.Transfer, sigmaEmb, r, h)
			gamma := dspineRow(d.w.Gate, hGate[s*h:(s+1)*h], r, h)
			gated := make([]float32, r)
			for kk := 0; kk < r; kk++ {
				gated[kk] = dspineSigmoid(gamma[kk]) * pred[kk]
			}
			nPrime := dspineRMS(maskEmb, float32(d.cfg.Eps))
			for kk, m := range dspineRow(d.w.Lift, gated, h, r) {
				nPrime[kk] += m
			}
			proj := dspineRow(dense, nPrime, h, h)
			hPrime := make([]float32, h)
			for kk := 0; kk < h; kk++ {
				hPrime[kk] = maskEmb[kk] + proj[kk] + mix[kk] - ns[kk] + nPrime[kk]
			}
			fPrime := dspineRMS(hPrime, float32(d.cfg.Eps))
			logitsPrime := dspineRow(d.w.Head, fPrime, d.w.Vocab, h)
			for ci, c := range cand {
				row[ci] = logitsPrime[c]
			}
		}
	}
	return tab, nil
}

func (tab DSPineRefinementTable) Walk(anchor int) ([]int, error) {
	path := make([]int, 0, len(tab.Cells))
	decided := anchor
	for s, cells := range tab.Cells {
		senderIdx := -1
		for i, tok := range tab.Senders[s] {
			if tok == decided {
				senderIdx = i
				break
			}
		}
		if senderIdx < 0 {
			return nil, fmt.Errorf("%w: slot %d lost sender %d", ErrDSpineWalkDeadEnd, s+1, decided)
		}
		row := cells[senderIdx]
		best, bestScore := -1, float32(math.Inf(-1))
		for ci, score := range row {
			if math.IsInf(float64(score), -1) {
				continue
			}
			if best < 0 || score > bestScore || (score == bestScore && tab.Candidates[s][ci] < tab.Candidates[s][best]) {
				best, bestScore = ci, score
			}
		}
		if best < 0 {
			return nil, fmt.Errorf("%w: slot %d has no finite candidate", ErrDSpineWalkDeadEnd, s+1)
		}
		path = append(path, tab.Candidates[s][best])
		decided = tab.Candidates[s][best]
	}
	return path, nil
}

func (d *DSpineBridgeDrafter) Draft(ctx context.Context, anchor, cap int) ([]int, error) {
	if d == nil {
		return nil, fmt.Errorf("%w: drafter is nil", ErrDSpineConfigInvalid)
	}
	if cap < 1 || cap > d.cfg.BlockSize-1 {
		return nil, fmt.Errorf("%w: cap %d outside [1,%d]", ErrDSpineConfigInvalid, cap, d.cfg.BlockSize-1)
	}
	trace, err := d.Forward(ctx, anchor, cap+1)
	if err != nil {
		return nil, err
	}
	tab, err := d.Refine(trace)
	if err != nil {
		return nil, err
	}
	return tab.Walk(anchor)
}
