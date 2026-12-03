package modelengine

import (
	"errors"
	"fmt"
	"math"
)

var (
	// ErrInvalidResidualShape is returned for non-positive dimensions or
	// alignment.
	ErrInvalidResidualShape = errors.New("modelengine: invalid residual workspace shape")
	// ErrResidualLengthMismatch is returned when fused norm/residual slices
	// differ in length.
	ErrResidualLengthMismatch = errors.New("modelengine: residual slice length mismatch")
)

// ResidualWorkspaceConfig specifies the element counts for each stage in a
// decode layer pipeline sharing one contiguous residual buffer.
type ResidualWorkspaceConfig struct {
	HiddenElems        int
	AttnOutElems       int
	ProjOutElems       int
	MoEOutElems        int
	NormOutElems       int
	RouterScratchElems int
	AlignElems         int // element alignment between stage views (e.g. 16 for 64-byte float32)
}

// ResidualWorkspace holds one pre-allocated contiguous float32 backing slice
// partitioned into aligned, non-overlapping views across Attention,
// Projections, MoE, Norms, and RouterScratch.
type ResidualWorkspace struct {
	backing       []float32
	Hidden        []float32
	AttnOut       []float32
	ProjOut       []float32
	MoEOut        []float32
	NormOut       []float32
	RouterScratch []float32
}

func alignUp(n, align int) int {
	if align <= 1 {
		return n
	}
	rem := n % align
	if rem == 0 {
		return n
	}
	return n + (align - rem)
}

// NewResidualWorkspace allocates a single contiguous backing slice and carves
// aligned, non-overlapping sub-slices for every decode-layer stage.
func NewResidualWorkspace(cfg ResidualWorkspaceConfig) (*ResidualWorkspace, error) {
	if cfg.HiddenElems <= 0 || cfg.AttnOutElems <= 0 || cfg.ProjOutElems <= 0 ||
		cfg.MoEOutElems <= 0 || cfg.NormOutElems <= 0 || cfg.RouterScratchElems <= 0 {
		return nil, ErrInvalidResidualShape
	}
	align := cfg.AlignElems
	if align <= 0 {
		align = 16
	}

	oHidden := 0
	oAttn := alignUp(oHidden+cfg.HiddenElems, align)
	oProj := alignUp(oAttn+cfg.AttnOutElems, align)
	oMoE := alignUp(oProj+cfg.ProjOutElems, align)
	oNorm := alignUp(oMoE+cfg.MoEOutElems, align)
	oRouter := alignUp(oNorm+cfg.NormOutElems, align)
	total := oRouter + cfg.RouterScratchElems

	backing := make([]float32, total)
	return &ResidualWorkspace{
		backing:       backing,
		Hidden:        backing[oHidden : oHidden+cfg.HiddenElems : oHidden+cfg.HiddenElems],
		AttnOut:       backing[oAttn : oAttn+cfg.AttnOutElems : oAttn+cfg.AttnOutElems],
		ProjOut:       backing[oProj : oProj+cfg.ProjOutElems : oProj+cfg.ProjOutElems],
		MoEOut:        backing[oMoE : oMoE+cfg.MoEOutElems : oMoE+cfg.MoEOutElems],
		NormOut:       backing[oNorm : oNorm+cfg.NormOutElems : oNorm+cfg.NormOutElems],
		RouterScratch: backing[oRouter : oRouter+cfg.RouterScratchElems : oRouter+cfg.RouterScratchElems],
	}, nil
}

// BackingLen returns the total number of float32 elements in the contiguous
// backing allocation.
func (w *ResidualWorkspace) BackingLen() int {
	return len(w.backing)
}

// ResidualAddRMSNorm fuses residual addition (residual += delta) and RMSNorm
// (dst = (residual / rms) * weight) into one pass over the contiguous slices.
func ResidualAddRMSNorm(dst, residual, delta, weight []float32, eps float32) error {
	n := len(residual)
	if n == 0 || len(dst) != n || len(delta) != n || len(weight) != n {
		return fmt.Errorf("%w: dst=%d residual=%d delta=%d weight=%d",
			ErrResidualLengthMismatch, len(dst), n, len(delta), len(weight))
	}
	if eps <= 0 {
		eps = 1e-6
	}
	var sumSq float64
	for i := 0; i < n; i++ {
		v := residual[i] + delta[i]
		residual[i] = v
		sumSq += float64(v) * float64(v)
	}
	invRMS := float32(1.0 / math.Sqrt(sumSq/float64(n)+float64(eps)))
	for i := 0; i < n; i++ {
		dst[i] = residual[i] * invRMS * weight[i]
	}
	return nil
}

// DecodeLayerReceipt records the execution order and stream overlap of one
// decode layer pass across Attention->Projections->MoE->Norms.
type DecodeLayerReceipt struct {
	RouterOverlapped bool
	BarrierSynced    bool
	FusedNormApplied bool
}

// DecodeLayerHooks supplies the stage callbacks for a decode layer pass.
type DecodeLayerHooks struct {
	Attention   func(ws *ResidualWorkspace) error
	Router      func(ws *ResidualWorkspace) error
	Projections func(ws *ResidualWorkspace) error
	MoE         func(ws *ResidualWorkspace) error
	NormWeight  []float32
	NormEps     float32
}

// RunDecodeLayerPipeline executes Attention->Projections->MoE->Norms over one
// shared ResidualWorkspace, overlapping Router on a secondary goroutine behind
// the attention tail and synchronizing before MoE dispatch.
func RunDecodeLayerPipeline(ws *ResidualWorkspace, hooks DecodeLayerHooks) (DecodeLayerReceipt, error) {
	if ws == nil {
		return DecodeLayerReceipt{}, ErrInvalidResidualShape
	}
	if hooks.Attention != nil {
		if err := hooks.Attention(ws); err != nil {
			return DecodeLayerReceipt{}, err
		}
	}

	var routerErr error
	var routerDone chan struct{}
	overlapped := false
	if hooks.Router != nil {
		overlapped = true
		routerDone = make(chan struct{})
		go func() {
			defer close(routerDone)
			routerErr = hooks.Router(ws)
		}()
	}

	if hooks.Projections != nil {
		if err := hooks.Projections(ws); err != nil {
			if routerDone != nil {
				<-routerDone
			}
			return DecodeLayerReceipt{}, err
		}
	}

	synced := false
	if routerDone != nil {
		<-routerDone
		synced = true
		if routerErr != nil {
			return DecodeLayerReceipt{}, routerErr
		}
	}

	if hooks.MoE != nil {
		if err := hooks.MoE(ws); err != nil {
			return DecodeLayerReceipt{}, err
		}
	}

	fused := false
	if len(hooks.NormWeight) > 0 {
		if err := ResidualAddRMSNorm(ws.NormOut, ws.Hidden, ws.MoEOut, hooks.NormWeight, hooks.NormEps); err != nil {
			return DecodeLayerReceipt{}, err
		}
		fused = true
	}

	return DecodeLayerReceipt{
		RouterOverlapped: overlapped,
		BarrierSynced:    synced,
		FusedNormApplied: fused,
	}, nil
}
