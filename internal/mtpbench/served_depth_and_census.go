package mtpbench

import (
	"errors"
	"fmt"
	"slices"
	"strings"
)

// ErrUnadvertisedDecoder is returned when a benchmark request names a decoder
// that is not in the target's advertised decoder set.
var ErrUnadvertisedDecoder = errors.New("mtpbench: requested decoder is not advertised")

// ServedDepthSpec declares the requested speculative decoder and depth alongside
// the runtime's advertised decoders and maximum supported depth.
type ServedDepthSpec struct {
	RequestedDepth     int
	RequestedDecoder   string
	AdvertisedDecoders []string
	MaxSupportedDepth  int
	RefuseUnadvertised bool
}

// ServedDepthDecision is the sealed outcome of resolving a ServedDepthSpec.
// Results must be keyed on EffectiveDepth rather than RequestedDepth.
type ServedDepthDecision struct {
	RequestedDepth int      `json:"requested_depth"`
	EffectiveDepth int      `json:"effective_depth"`
	ServedDecoder  string   `json:"served_decoder"`
	Clamped        bool     `json:"clamped"`
	ClampReasons   []string `json:"clamp_reasons,omitempty"`
}

// ResolveServedDepthSpec validates decoder advertisement and clamps requested
// depth to the supported ceiling, recording explicit clamp reasons.
func ResolveServedDepthSpec(spec ServedDepthSpec) (ServedDepthDecision, error) {
	if spec.RequestedDepth < 0 || spec.MaxSupportedDepth < 0 {
		return ServedDepthDecision{}, errors.New("mtpbench: depths must be non-negative")
	}

	reqDec := strings.TrimSpace(spec.RequestedDecoder)
	advertised := false
	if reqDec != "" {
		advertised = slices.Contains(spec.AdvertisedDecoders, reqDec)
		if !advertised && spec.RefuseUnadvertised {
			return ServedDepthDecision{}, fmt.Errorf("%w: %q", ErrUnadvertisedDecoder, reqDec)
		}
	}

	decision := ServedDepthDecision{
		RequestedDepth: spec.RequestedDepth,
		EffectiveDepth: spec.RequestedDepth,
		ServedDecoder:  reqDec,
	}

	if reqDec != "" && !advertised {
		decision.EffectiveDepth = 0
		decision.Clamped = true
		decision.ClampReasons = append(decision.ClampReasons, "unadvertised_decoder")
	}
	if decision.EffectiveDepth > spec.MaxSupportedDepth {
		decision.EffectiveDepth = spec.MaxSupportedDepth
		decision.Clamped = true
		decision.ClampReasons = append(decision.ClampReasons, "exceeds_max_supported_depth")
	}
	if spec.RequestedDepth > 0 && decision.EffectiveDepth == 0 && !slices.Contains(decision.ClampReasons, "unadvertised_decoder") {
		decision.Clamped = true
		decision.ClampReasons = append(decision.ClampReasons, "clamped_to_serial")
	}
	return decision, nil
}

// ServedDepthRow records one benchmark observation keyed by its sealed
// EffectiveDepth.
type ServedDepthRow struct {
	Decision        ServedDepthDecision `json:"decision"`
	TokensPerSecond float64             `json:"tokens_per_second"`
}

// ServedDepthLedger groups benchmark rows by EffectiveDepth so clamped runs
// never pollute a higher requested depth bucket.
type ServedDepthLedger struct {
	RowsByEffectiveDepth map[int][]ServedDepthRow `json:"rows_by_effective_depth"`
}

// NewServedDepthLedger creates an empty ServedDepthLedger.
func NewServedDepthLedger() *ServedDepthLedger {
	return &ServedDepthLedger{
		RowsByEffectiveDepth: make(map[int][]ServedDepthRow),
	}
}

// Record appends row under row.Decision.EffectiveDepth.
func (l *ServedDepthLedger) Record(row ServedDepthRow) {
	if l == nil {
		return
	}
	if l.RowsByEffectiveDepth == nil {
		l.RowsByEffectiveDepth = make(map[int][]ServedDepthRow)
	}
	depth := row.Decision.EffectiveDepth
	l.RowsByEffectiveDepth[depth] = append(l.RowsByEffectiveDepth[depth], row)
}

// WindowLaunchCounters captures cumulative launch/operation counters for a
// fixed-length generation window (e.g. 64 or 128 tokens).
type WindowLaunchCounters struct {
	Tokens                       int `json:"tokens"`
	CommandBuffers               int `json:"command_buffers"`
	TargetDecodeSteps            int `json:"target_decode_steps"`
	TargetVerificationOperations int `json:"target_verification_operations"`
	OneOperationRounds           int `json:"one_operation_rounds"`
	Q6KDownProjectionOperations  int `json:"q6k_down_projection_operations"`
	Q6KHeadOperations            int `json:"q6k_head_operations"`
	FallbackCount                int `json:"fallback_count"`
}

// WindowLaunchCountersFromObservation extracts launch counters from an
// Observation's NativeReceipt for a given token window length.
func WindowLaunchCountersFromObservation(tokens int, obs Observation) (WindowLaunchCounters, error) {
	if tokens <= 0 {
		return WindowLaunchCounters{}, errors.New("mtpbench: window tokens must be positive")
	}
	if obs.Receipt == nil {
		return WindowLaunchCounters{}, errors.New("mtpbench: observation receipt is required for launch census")
	}
	return WindowLaunchCounters{
		Tokens:                       tokens,
		CommandBuffers:               obs.Receipt.CommandBuffers,
		TargetDecodeSteps:            obs.Receipt.TargetDecodeSteps,
		TargetVerificationOperations: obs.Receipt.TargetVerificationOperations,
		OneOperationRounds:           obs.Receipt.OneOperationRounds,
		Q6KDownProjectionOperations:  obs.Receipt.Q6KDownProjectionOperations,
		Q6KHeadOperations:            obs.Receipt.Q6KHeadOperations,
		FallbackCount:                obs.Receipt.FallbackCount,
	}, nil
}

// LaunchCensus holds the steady-state per-token launch deltas obtained by
// differencing a longer window (e.g. 128 tokens) against a shorter window
// (e.g. 64 tokens) to cancel fixed seed/prefill launches.
type LaunchCensus struct {
	ShortTokens                       int     `json:"short_tokens"`
	LongTokens                        int     `json:"long_tokens"`
	DeltaTokens                       int     `json:"delta_tokens"`
	DeltaCommandBuffers               int     `json:"delta_command_buffers"`
	DeltaTargetDecodeSteps            int     `json:"delta_target_decode_steps"`
	DeltaTargetVerificationOperations int     `json:"delta_target_verification_operations"`
	DeltaOneOperationRounds           int     `json:"delta_one_operation_rounds"`
	DeltaQ6KDownProjectionOperations  int     `json:"delta_q6k_down_projection_operations"`
	DeltaQ6KHeadOperations            int     `json:"delta_q6k_head_operations"`
	DeltaFallbackCount                int     `json:"delta_fallback_count"`
	CommandBuffersPerToken            float64 `json:"command_buffers_per_token"`
	TargetDecodeStepsPerToken         float64 `json:"target_decode_steps_per_token"`
	TargetVerificationOpsPerToken     float64 `json:"target_verification_ops_per_token"`
}

// ComputeLaunchCensusByWindowDifferencing differences longWin minus shortWin
// (typically 128 vs 64 tokens) to isolate steady-state decode launch rates.
func ComputeLaunchCensusByWindowDifferencing(shortWin, longWin WindowLaunchCounters) (LaunchCensus, error) {
	if shortWin.Tokens <= 0 || longWin.Tokens <= shortWin.Tokens {
		return LaunchCensus{}, fmt.Errorf("mtpbench: invalid census windows short=%d long=%d", shortWin.Tokens, longWin.Tokens)
	}
	deltaTokens := longWin.Tokens - shortWin.Tokens
	deltaCmd := longWin.CommandBuffers - shortWin.CommandBuffers
	deltaDecode := longWin.TargetDecodeSteps - shortWin.TargetDecodeSteps
	deltaVerify := longWin.TargetVerificationOperations - shortWin.TargetVerificationOperations
	if deltaCmd < 0 || deltaDecode < 0 || deltaVerify < 0 {
		return LaunchCensus{}, errors.New("mtpbench: long window counters must not be smaller than short window")
	}
	return LaunchCensus{
		ShortTokens:                       shortWin.Tokens,
		LongTokens:                        longWin.Tokens,
		DeltaTokens:                       deltaTokens,
		DeltaCommandBuffers:               deltaCmd,
		DeltaTargetDecodeSteps:            deltaDecode,
		DeltaTargetVerificationOperations: deltaVerify,
		DeltaOneOperationRounds:           longWin.OneOperationRounds - shortWin.OneOperationRounds,
		DeltaQ6KDownProjectionOperations:  longWin.Q6KDownProjectionOperations - shortWin.Q6KDownProjectionOperations,
		DeltaQ6KHeadOperations:            longWin.Q6KHeadOperations - shortWin.Q6KHeadOperations,
		DeltaFallbackCount:                longWin.FallbackCount - shortWin.FallbackCount,
		CommandBuffersPerToken:            float64(deltaCmd) / float64(deltaTokens),
		TargetDecodeStepsPerToken:         float64(deltaDecode) / float64(deltaTokens),
		TargetVerificationOpsPerToken:     float64(deltaVerify) / float64(deltaTokens),
	}, nil
}
