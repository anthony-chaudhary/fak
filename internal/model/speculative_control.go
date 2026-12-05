package model

import (
	"errors"
	"fmt"
	"math"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var ErrInvalidAcceptanceThreshold = errors.New("model: speculative acceptance threshold must be between 0.0 and 1.0")

// SpeculativeControlSnapshot captures an immutable point-in-time state of the speculative controller.
type SpeculativeControlSnapshot struct {
	KMax                int     `json:"k_max"`
	Depth               int     `json:"depth"`
	AcceptanceThreshold float64 `json:"acceptance_threshold"`
	IsActive            bool    `json:"is_active"`
}

type SpeculativeControl struct {
	kMax      int
	depth     atomic.Uint32 // active draft depth K in [0, kMax]
	threshold atomic.Uint64 // math.Float64bits of threshold in [0.0, 1.0]

	// Pre-allocated buffers sized for verification ceiling kMax to prevent CUDA graph invalidation
	draftTokensBuffer       []int32
	acceptedTokensBuffer    []int32
	draftTokensIntBuffer    []int
	acceptedTokensIntBuffer []int
	acceptanceMaskBuffer    []bool

	drafterAvailable atomic.Bool
}

func NewSpeculativeControl(kMax int, defaultK int, defaultThreshold float64) *SpeculativeControl {
	if kMax < 0 {
		kMax = 0
	}
	ctrl := &SpeculativeControl{
		kMax:                    kMax,
		draftTokensBuffer:       make([]int32, kMax),
		acceptedTokensBuffer:    make([]int32, kMax+1),
		draftTokensIntBuffer:    make([]int, kMax),
		acceptedTokensIntBuffer: make([]int, kMax+1),
		acceptanceMaskBuffer:    make([]bool, kMax),
	}

	clampedK := ctrl.Clamp(defaultK)
	ctrl.depth.Store(uint32(clampedK))

	if math.IsNaN(defaultThreshold) || defaultThreshold < 0.0 {
		defaultThreshold = 0.0
	} else if defaultThreshold > 1.0 {
		defaultThreshold = 1.0
	}
	ctrl.threshold.Store(math.Float64bits(defaultThreshold))

	return ctrl
}

// GetDepth returns the active draft depth K.
func (c *SpeculativeControl) GetDepth() int {
	if c == nil {
		return 0
	}
	return int(c.depth.Load())
}

func (c *SpeculativeControl) SetDepth(k int) error {
	if c == nil {
		return errors.New("model: nil speculative control")
	}
	clamped := c.Clamp(k)
	c.depth.Store(uint32(clamped))
	return nil
}

// GetAcceptanceThreshold returns the currently active acceptance probability/entropy threshold.
func (c *SpeculativeControl) GetAcceptanceThreshold() float64 {
	if c == nil {
		return 0.0
	}
	bits := c.threshold.Load()
	return math.Float64frombits(bits)
}

func (c *SpeculativeControl) SetAcceptanceThreshold(threshold float64) error {
	if c == nil {
		return errors.New("model: nil speculative control")
	}
	if math.IsNaN(threshold) || threshold < 0.0 || threshold > 1.0 {
		return fmt.Errorf("%w: got %v", ErrInvalidAcceptanceThreshold, threshold)
	}
	c.threshold.Store(math.Float64bits(threshold))
	return nil
}

// KMax returns the verification ceiling KMax configured at construction.
func (c *SpeculativeControl) KMax() int {
	if c == nil {
		return 0
	}
	return c.kMax
}

// IsActive returns true if the active draft depth K > 0.
func (c *SpeculativeControl) IsActive() bool {
	if c == nil {
		return false
	}
	return c.GetDepth() > 0
}

// Clamp bounds requestedK within [0, KMax].
func (c *SpeculativeControl) Clamp(requestedK int) int {
	if c == nil {
		return 0
	}
	if requestedK < 0 {
		return 0
	}
	if requestedK > c.kMax {
		return c.kMax
	}
	return requestedK
}

// Snapshot returns an immutable point-in-time snapshot of the control state.
func (c *SpeculativeControl) Snapshot() SpeculativeControlSnapshot {
	if c == nil {
		return SpeculativeControlSnapshot{}
	}
	depth := c.GetDepth()
	threshold := c.GetAcceptanceThreshold()
	return SpeculativeControlSnapshot{
		KMax:                c.kMax,
		Depth:               depth,
		AcceptanceThreshold: threshold,
		IsActive:            depth > 0,
	}
}

func (c *SpeculativeControl) ShouldBypass() bool {
	return !c.IsActive()
}

// Bypass is an alias for ShouldBypass.
func (c *SpeculativeControl) Bypass() bool {
	return !c.IsActive()
}

func (c *SpeculativeControl) StepOrBypass(
	speculativeFn func(k int, threshold float64) error,
	fallbackTargetFn func() error,
) error {
	k := c.GetDepth()
	if k == 0 {
		if fallbackTargetFn != nil {
			return fallbackTargetFn()
		}
		return nil
	}
	if speculativeFn != nil {
		return speculativeFn(k, c.GetAcceptanceThreshold())
	}
	return nil
}

// ExecuteWithBypass executes speculativeFn when K > 0, or bypasses directly to fallbackTargetFn when K = 0.
func (c *SpeculativeControl) ExecuteWithBypass(
	speculativeFn func(k int, threshold float64) ([]int, error),
	fallbackTargetFn func() ([]int, error),
) ([]int, error) {
	k := c.GetDepth()
	if k == 0 {
		if fallbackTargetFn != nil {
			return fallbackTargetFn()
		}
		return nil, nil
	}
	if speculativeFn != nil {
		return speculativeFn(k, c.GetAcceptanceThreshold())
	}
	return nil, nil
}

// DraftTokensBuffer returns the pre-allocated int32 draft tokens buffer sized to KMax.
func (c *SpeculativeControl) DraftTokensBuffer() []int32 {
	if c == nil {
		return nil
	}
	return c.draftTokensBuffer
}

// AcceptedTokensBuffer returns the pre-allocated int32 accepted tokens buffer sized to KMax+1.
func (c *SpeculativeControl) AcceptedTokensBuffer() []int32 {
	if c == nil {
		return nil
	}
	return c.acceptedTokensBuffer
}

// DraftTokensIntBuffer returns the pre-allocated int draft tokens buffer sized to KMax.
func (c *SpeculativeControl) DraftTokensIntBuffer() []int {
	if c == nil {
		return nil
	}
	return c.draftTokensIntBuffer
}

// AcceptedTokensIntBuffer returns the pre-allocated int accepted tokens buffer sized to KMax+1.
func (c *SpeculativeControl) AcceptedTokensIntBuffer() []int {
	if c == nil {
		return nil
	}
	return c.acceptedTokensIntBuffer
}

// AcceptanceMaskBuffer returns the pre-allocated verification boolean mask buffer sized to KMax.
func (c *SpeculativeControl) AcceptanceMaskBuffer() []bool {
	if c == nil {
		return nil
	}
	return c.acceptanceMaskBuffer
}

// ActiveDraftSlice returns the pre-allocated int buffer sliced to current active depth K.
func (c *SpeculativeControl) ActiveDraftSlice() []int {
	if c == nil {
		return nil
	}
	k := c.GetDepth()
	return c.draftTokensIntBuffer[:k]
}

// ActiveDraftSlice32 returns the pre-allocated int32 buffer sliced to current active depth K.
func (c *SpeculativeControl) ActiveDraftSlice32() []int32 {
	if c == nil {
		return nil
	}
	k := c.GetDepth()
	return c.draftTokensBuffer[:k]
}

func (c *SpeculativeControl) SetDrafterAvailable(available bool) {
	if c == nil {
		return
	}
	c.drafterAvailable.Store(available)
}

// DrafterAvailable reports whether a co-resident drafter is currently live.
func (c *SpeculativeControl) DrafterAvailable() bool {
	if c == nil {
		return false
	}
	return c.drafterAvailable.Load()
}

type BlockVerifyReceipt struct {
	Mode             string `json:"mode"` // "serial" or "batched" (compute.BlockVerifyMode.String)
	DrafterAvailable bool   `json:"drafter_available"`
	BlockSize        int    `json:"block_size"`
	BatchedOps       int    `json:"batched_ops"`
	SerialOps        int    `json:"serial_ops"`
}

func (c *SpeculativeControl) StepBlockVerify(blockSize int, batchedFn, serialFn func() error) (BlockVerifyReceipt, error) {
	receipt := BlockVerifyReceipt{BlockSize: blockSize}
	if c != nil {
		receipt.DrafterAvailable = c.DrafterAvailable()
	}
	if compute.SelectBlockVerifyMode(receipt.DrafterAvailable, blockSize) == compute.BlockVerifyModeBatched {
		receipt.Mode = compute.BlockVerifyModeBatched.String()
		receipt.BatchedOps = 1
		if batchedFn != nil {
			return receipt, batchedFn()
		}
		return receipt, nil
	}
	receipt.Mode = compute.BlockVerifyModeSerial.String()
	receipt.SerialOps = 1
	if serialFn != nil {
		return receipt, serialFn()
	}
	return receipt, nil
}
