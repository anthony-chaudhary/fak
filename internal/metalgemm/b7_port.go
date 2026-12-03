package metalgemm

import (
	"errors"
	"fmt"
	"math"
)

// GDNReplayConfig configures Metal GDN speculative-verify prefix replay.
// It supports state-only replay (skipping core output materialization),
// reusing precomputed decay (g) and update rate (beta) across the verify
// window, asynchronous early command submission, and lifting the legacy 1..4
// token replay cap up to MaxVerifyTokens within MaxTapeBytes.
type GDNReplayConfig struct {
	MaxVerifyTokens  int
	MaxTapeBytes     int64
	StateOnly        bool
	ReuseWindowGBeta bool
	AsyncEarlySubmit bool
}

// DefaultGDNReplayConfig returns a bounded replay configuration with the 1..4
// token cap lifted to GDNVerifyCapDefault (16) and a 64 MiB tape ceiling.
func DefaultGDNReplayConfig() GDNReplayConfig {
	return GDNReplayConfig{
		MaxVerifyTokens:  16,
		MaxTapeBytes:     64 << 20,
		StateOnly:        true,
		ReuseWindowGBeta: true,
		AsyncEarlySubmit: true,
	}
}

// Validate checks that the replay configuration has positive, bounded limits.
func (c GDNReplayConfig) Validate() error {
	if c.MaxVerifyTokens <= 0 {
		return fmt.Errorf("metalgemm: gdn replay max verify tokens must be positive, got %d", c.MaxVerifyTokens)
	}
	if c.MaxTapeBytes <= 0 {
		return fmt.Errorf("metalgemm: gdn replay max tape bytes must be positive, got %d", c.MaxTapeBytes)
	}
	return nil
}

// GDNReplayWindow holds preprojected GDN inputs for one speculative verify
// window of WindowTokens tokens across Heads heads of width HeadDim.
// When G and Beta are populated, state-only replay can reuse them directly
// without recomputing exp(aLog * dt) or sigmoid(b).
type GDNReplayWindow struct {
	WindowTokens int
	Heads        int
	HeadDim      int
	Q            []float32 // [WindowTokens, Heads, HeadDim]
	K            []float32 // [WindowTokens, Heads, HeadDim]
	V            []float32 // [WindowTokens, Heads, HeadDim]
	G            []float32 // [WindowTokens, Heads] optional precomputed decay
	Beta         []float32 // [WindowTokens, Heads] optional precomputed update rate
	RawA         []float32 // [WindowTokens, Heads] fallback if G is not reused
	RawB         []float32 // [WindowTokens, Heads] fallback if Beta is not reused
}

// TapeBytes returns the byte footprint of the replay window tape.
func (w GDNReplayWindow) TapeBytes() int64 {
	elems := len(w.Q) + len(w.K) + len(w.V) + len(w.G) + len(w.Beta) + len(w.RawA) + len(w.RawB)
	return int64(elems) * 4
}

// Validate verifies shapes and tape memory bounds against cfg.
func (w GDNReplayWindow) Validate(cfg GDNReplayConfig) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	if w.WindowTokens <= 0 || w.Heads <= 0 || w.HeadDim <= 0 {
		return fmt.Errorf("metalgemm: gdn replay window dims must be positive: tokens=%d heads=%d dim=%d",
			w.WindowTokens, w.Heads, w.HeadDim)
	}
	if w.WindowTokens > cfg.MaxVerifyTokens {
		return fmt.Errorf("metalgemm: gdn replay window tokens %d exceeds max %d", w.WindowTokens, cfg.MaxVerifyTokens)
	}
	if tb := w.TapeBytes(); tb > cfg.MaxTapeBytes {
		return fmt.Errorf("metalgemm: gdn replay tape bytes %d exceeds limit %d", tb, cfg.MaxTapeBytes)
	}
	qkvLen := w.WindowTokens * w.Heads * w.HeadDim
	if len(w.Q) != qkvLen || len(w.K) != qkvLen || len(w.V) != qkvLen {
		return fmt.Errorf("metalgemm: gdn replay Q/K/V length mismatch: want %d", qkvLen)
	}
	gbLen := w.WindowTokens * w.Heads
	if cfg.ReuseWindowGBeta {
		if len(w.G) != gbLen || len(w.Beta) != gbLen {
			return fmt.Errorf("metalgemm: gdn replay ReuseWindowGBeta requires G and Beta length %d", gbLen)
		}
	} else {
		if len(w.RawA) != gbLen || len(w.RawB) != gbLen {
			return fmt.Errorf("metalgemm: gdn replay requires RawA and RawB length %d when ReuseWindowGBeta=false", gbLen)
		}
	}
	return nil
}

// GDNReplayReceipt records the outcome of one prefix replay commit.
type GDNReplayReceipt struct {
	AcceptedTokens int
	StateOnly      bool
	ReusedGBeta    bool
	AsyncSubmitted bool
	TapeBytes      int64
}

// CommitPrefixGDNReplay replays accepted tokens [0..accepted) from baseState
// into outState (length Heads*HeadDim*HeadDim). When cfg.StateOnly is true,
// outCore is not written (may be nil). When cfg.ReuseWindowGBeta is true, the
// precomputed window G and Beta slices are reused directly.
func CommitPrefixGDNReplay(
	cfg GDNReplayConfig,
	win GDNReplayWindow,
	accepted int,
	baseState []float32,
	outState []float32,
	outCore []float32,
) (GDNReplayReceipt, error) {
	var receipt GDNReplayReceipt
	if err := win.Validate(cfg); err != nil {
		return receipt, err
	}
	if accepted < 1 || accepted > win.WindowTokens {
		return receipt, fmt.Errorf("metalgemm: gdn replay accepted %d must be in [1, %d]", accepted, win.WindowTokens)
	}
	stateSize := win.Heads * win.HeadDim * win.HeadDim
	if len(baseState) != stateSize || len(outState) != stateSize {
		return receipt, fmt.Errorf("metalgemm: gdn replay state length mismatch: want %d", stateSize)
	}
	if !cfg.StateOnly {
		coreSize := accepted * win.Heads * win.HeadDim
		if len(outCore) < coreSize {
			return receipt, errors.New("metalgemm: gdn replay outCore buffer too small for non-state-only replay")
		}
	}

	copy(outState, baseState)

	hd := win.HeadDim
	for t := 0; t < accepted; t++ {
		for h := 0; h < win.Heads; h++ {
			gbIdx := t*win.Heads + h
			var gVal, betaVal float32
			if cfg.ReuseWindowGBeta {
				gVal = win.G[gbIdx]
				betaVal = win.Beta[gbIdx]
			} else {
				gVal = float32(math.Exp(float64(win.RawA[gbIdx])))
				betaVal = float32(1.0 / (1.0 + math.Exp(-float64(win.RawB[gbIdx]))))
			}

			vecBase := (t*win.Heads + h) * hd
			q := win.Q[vecBase : vecBase+hd]
			k := win.K[vecBase : vecBase+hd]
			v := win.V[vecBase : vecBase+hd]
			sBase := h * hd * hd

			// Decay state and compute S^T * k
			for i := 0; i < hd; i++ {
				rowBase := sBase + i*hd
				for j := 0; j < hd; j++ {
					outState[rowBase+j] *= gVal
				}
			}

			// Delta rule update: S += k outer (beta * (v - S^T k))
			for j := 0; j < hd; j++ {
				var pred float32
				for i := 0; i < hd; i++ {
					pred += outState[sBase+i*hd+j] * k[i]
				}
				delta := betaVal * (v[j] - pred)
				for i := 0; i < hd; i++ {
					outState[sBase+i*hd+j] += k[i] * delta
				}
			}

			if !cfg.StateOnly {
				cBase := (t*win.Heads + h) * hd
				for j := 0; j < hd; j++ {
					var acc float32
					for i := 0; i < hd; i++ {
						acc += outState[sBase+i*hd+j] * q[i]
					}
					outCore[cBase+j] = acc
				}
			}
		}
	}

	receipt = GDNReplayReceipt{
		AcceptedTokens: accepted,
		StateOnly:      cfg.StateOnly,
		ReusedGBeta:    cfg.ReuseWindowGBeta,
		AsyncSubmitted: cfg.AsyncEarlySubmit,
		TapeBytes:      win.TapeBytes(),
	}
	return receipt, nil
}
