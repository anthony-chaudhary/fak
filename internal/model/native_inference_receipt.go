package model

import (
	"errors"
	"fmt"
)

const NativeForwardCoverageSchemaV1 = "fak.native-forward-coverage/1"

type NativeForwardLogitsSource string

const (
	NativeForwardLogitsSourceV41Full        NativeForwardLogitsSource = "deepseek41_full_forward"
	NativeForwardLogitsSourceV41Incremental NativeForwardLogitsSource = "deepseek41_incremental_step"
)

var ErrNativeForwardCoverageInvalid = errors.New("model: native forward coverage invalid")

type NativeForwardCoverage struct {
	Schema           string                    `json:"schema"`
	ModelType        string                    `json:"model_type"`
	ConfiguredLayers int                       `json:"configured_layers"`
	HeadDim          int                       `json:"head_dim"`
	ExecutedLayers   int                       `json:"executed_layers"`
	FullDepth        bool                      `json:"full_depth"`
	Complete         bool                      `json:"complete"`
	LogitsSource     NativeForwardLogitsSource `json:"logits_source"`
}

func (c NativeForwardCoverage) Validate() error {
	if c.Schema != NativeForwardCoverageSchemaV1 {
		return fmt.Errorf("%w: schema %q", ErrNativeForwardCoverageInvalid, c.Schema)
	}
	switch c.ModelType {
	case "deepseek41", "deepseek_v41", "deepseek_v41_text":
	default:
		return fmt.Errorf("%w: model_type %q", ErrNativeForwardCoverageInvalid, c.ModelType)
	}
	if c.ConfiguredLayers <= 0 {
		return fmt.Errorf("%w: configured_layers must be positive", ErrNativeForwardCoverageInvalid)
	}
	if c.HeadDim <= 0 {
		return fmt.Errorf("%w: head_dim must be positive", ErrNativeForwardCoverageInvalid)
	}
	if c.ExecutedLayers < 0 || c.ExecutedLayers > c.ConfiguredLayers {
		return fmt.Errorf("%w: executed_layers %d outside [0,%d]", ErrNativeForwardCoverageInvalid, c.ExecutedLayers, c.ConfiguredLayers)
	}
	if c.ExecutedLayers != c.ConfiguredLayers || !c.FullDepth || !c.Complete {
		return fmt.Errorf("%w: incomplete traversal executed=%d configured=%d full_depth=%t complete=%t", ErrNativeForwardCoverageInvalid, c.ExecutedLayers, c.ConfiguredLayers, c.FullDepth, c.Complete)
	}
	switch c.LogitsSource {
	case NativeForwardLogitsSourceV41Full, NativeForwardLogitsSourceV41Incremental:
	default:
		return fmt.Errorf("%w: logits_source %q", ErrNativeForwardCoverageInvalid, c.LogitsSource)
	}
	return nil
}

func ValidateNativeForwardCoverage(coverage []NativeForwardCoverage, tokenCount int) error {
	if tokenCount < 0 || len(coverage) != tokenCount {
		return fmt.Errorf("%w: coverage cardinality %d != token cardinality %d", ErrNativeForwardCoverageInvalid, len(coverage), tokenCount)
	}
	for i := range coverage {
		if err := coverage[i].Validate(); err != nil {
			return fmt.Errorf("%w: output %d: %v", ErrNativeForwardCoverageInvalid, i, err)
		}
	}
	return nil
}

func (s *Session) NativeForwardCoverage() *NativeForwardCoverage {
	if s == nil || s.v41Forward == nil || s.v41Forward.forwardCoverage == nil {
		return nil
	}
	coverage := *s.v41Forward.forwardCoverage
	return &coverage
}

type NativeCacheOperation string

const (
	NativeCacheCold NativeCacheOperation = "cold"
	// NativeCacheExactHit restored the entire prompt from a prepared prefix.
	NativeCacheExactHit NativeCacheOperation = "exact_hit"
	// NativeCachePartialHit restored a prefix and computed the remaining tail.
	NativeCachePartialHit   NativeCacheOperation = "partial_hit"
	NativeCacheStartupPrime NativeCacheOperation = "startup_prime"
)

type NativeCacheRestoreSource string

const (
	// NativeCacheRestoreNone is the cold path: nothing was restored.
	NativeCacheRestoreNone NativeCacheRestoreSource = "none"
	// NativeCacheRestoreHost is a host-side prepared prefix.
	NativeCacheRestoreHost NativeCacheRestoreSource = "host"
	// NativeCacheRestoreDevice is a device-resident prepared prefix.
	NativeCacheRestoreDevice NativeCacheRestoreSource = "device"
)

var ErrNativeCacheAccountingInvalid = errors.New("model: native cache accounting invalid")

type NativeCacheAccounting struct {
	Operation         NativeCacheOperation `json:"operation"`
	TotalPromptTokens int                  `json:"total_prompt_tokens"`
	StableTokens      int                  `json:"stable_tokens"`
	CachedTokens      int                  `json:"cached_tokens"`
	RestoredTokens    int                  `json:"restored_tokens"`
	ComputedTokens    int                  `json:"computed_tokens"`
	// RestoreSource is "none" on the cold path and names the plane otherwise.
	RestoreSource       NativeCacheRestoreSource `json:"restore_source"`
	RestoreDurationSecs float64                  `json:"restore_duration_seconds"`
	PrimeDurationSecs   float64                  `json:"prime_duration_seconds"`
	GeneratedTokens     int                      `json:"generated_tokens"`
}

func (a *NativeCacheAccounting) Validate() error {
	if a == nil {
		return nil
	}
	switch a.Operation {
	case NativeCacheCold, NativeCacheExactHit, NativeCachePartialHit, NativeCacheStartupPrime:
	default:
		return errNativeCache(a, "unknown operation")
	}
	switch a.RestoreSource {
	case NativeCacheRestoreNone, NativeCacheRestoreHost, NativeCacheRestoreDevice:
	default:
		return errNativeCache(a, "unknown restore source")
	}
	for _, c := range []struct {
		name  string
		value int
	}{
		{"total_prompt_tokens", a.TotalPromptTokens},
		{"stable_tokens", a.StableTokens},
		{"cached_tokens", a.CachedTokens},
		{"restored_tokens", a.RestoredTokens},
		{"computed_tokens", a.ComputedTokens},
		{"generated_tokens", a.GeneratedTokens},
	} {
		if c.value < 0 {
			return errNativeCache(a, "negative "+c.name)
		}
	}
	if a.RestoreDurationSecs < 0 || a.PrimeDurationSecs < 0 {
		return errNativeCache(a, "negative duration")
	}
	if a.RestoredTokens+a.ComputedTokens != a.TotalPromptTokens {
		return errNativeCache(a, "restored+computed != total prompt")
	}
	if a.CachedTokens > a.TotalPromptTokens {
		return errNativeCache(a, "cached tokens exceed total prompt")
	}
	if a.RestoredTokens > a.CachedTokens {
		return errNativeCache(a, "restored tokens exceed cached tokens")
	}
	if a.StableTokens > a.TotalPromptTokens {
		return errNativeCache(a, "stable tokens exceed total prompt")
	}
	switch a.Operation {
	case NativeCacheCold:
		if a.RestoredTokens != 0 || a.RestoreSource != NativeCacheRestoreNone {
			return errNativeCache(a, "cold operation restored state")
		}
	case NativeCacheExactHit:
		if a.ComputedTokens != 0 || a.RestoredTokens != a.TotalPromptTokens {
			return errNativeCache(a, "exact hit did not restore the whole prompt")
		}
		if a.RestoreSource == NativeCacheRestoreNone {
			return errNativeCache(a, "exact hit without a restore source")
		}
	case NativeCachePartialHit:
		if a.RestoredTokens == 0 || a.ComputedTokens == 0 {
			return errNativeCache(a, "partial hit must restore and compute")
		}
		if a.RestoreSource == NativeCacheRestoreNone {
			return errNativeCache(a, "partial hit without a restore source")
		}
	case NativeCacheStartupPrime:
		if a.GeneratedTokens != 0 {
			return errNativeCache(a, "startup prime generated tokens")
		}
	}
	return nil
}

func (a *NativeCacheAccounting) SatisfiesDemandThroughput() bool {
	if a == nil {
		return false
	}
	return a.Operation != NativeCacheStartupPrime
}

func errNativeCache(a *NativeCacheAccounting, why string) error {
	return &NativeCacheAccountingError{Operation: string(a.Operation), Reason: why}
}

type NativeCacheAccountingError struct {
	Operation string
	Reason    string
}

func (e *NativeCacheAccountingError) Error() string {
	return "native cache accounting " + e.Operation + ": " + e.Reason
}

func (e *NativeCacheAccountingError) Unwrap() error { return ErrNativeCacheAccountingInvalid }

type NativeInferenceReceipt struct {
	TokenIDs                   []int                                 `json:"token_ids"`
	TokenLogprobs              []float64                             `json:"token_logprobs"`
	PromptTokenIDs             []int                                 `json:"prompt_token_ids,omitempty"`
	TokenizerID                string                                `json:"tokenizer_id,omitempty"`
	RendererID                 string                                `json:"renderer_id,omitempty"`
	RenderedSHA256             string                                `json:"rendered_sha256,omitempty"`
	PrefillSeconds             float64                               `json:"prefill_seconds"`
	TTFTSeconds                float64                               `json:"ttft_seconds"`
	DecodeSeconds              float64                               `json:"decode_seconds"`
	Model                      string                                `json:"model"`
	Engine                     string                                `json:"engine"`
	Planner                    string                                `json:"planner"`
	Owner                      string                                `json:"owner"`
	Backend                    string                                `json:"backend"`
	ForwardPath                string                                `json:"forward_path"`
	Q4K                        bool                                  `json:"q4k"`
	FallbackActive             bool                                  `json:"fallback_active"`
	HostPathBypass             string                                `json:"host_path_bypass,omitempty"`
	HostStages                 []string                              `json:"host_stages,omitempty"`
	PrefillChunkTokens         int                                   `json:"prefill_chunk_tokens"`
	NativeSelection            NativeSelectionIdentity               `json:"kernel_selection"`
	NativeSelectionDigest      string                                `json:"kernel_selection_digest"`
	ForwardCoverage            []NativeForwardCoverage               `json:"forward_coverage,omitempty"`
	Qwen35MetalForwardSequence *Qwen35MetalForwardSequenceReceipt    `json:"qwen35_metal_forward_sequence,omitempty"`
	Qwen35MetalStateIdentity   *Qwen35MetalStateIdentityReceipt      `json:"qwen35_metal_state_identity,omitempty"`
	Qwen35SequencePrefillRoute *NativeSequencePrefillRouteReceipt    `json:"qwen35_sequence_prefill_route,omitempty"`
	CUDAImmutableWeightUploads *NativeCUDAImmutableWeightUploadDelta `json:"cuda_immutable_weight_uploads,omitempty"`
	CUDAUploadHostRetention    *NativeCUDAUploadHostRetention        `json:"cuda_upload_host_retention,omitempty"`
	CUDASequenceLockProfile    *NativeCUDASequenceLockProfile        `json:"cuda_qwen35_sequence_lock_profile,omitempty"`
	NativeCacheAccounting      *NativeCacheAccounting                `json:"native_cache_accounting,omitempty"`
}

type NativeSequencePrefillRouteReceipt struct {
	PrefillCalls                int                               `json:"prefill_calls"`
	ObservedCalls               int                               `json:"observed_calls"`
	Complete                    bool                              `json:"complete"`
	NativePerformanceQualifying bool                              `json:"native_performance_qualifying"`
	Status                      *Qwen35SequencePrefillRouteStatus `json:"status,omitempty"`
}

type NativeCUDAImmutableWeightUploadCounters struct {
	Calls         uint64 `json:"calls"`
	TransferBytes uint64 `json:"transfer_bytes"`
	ResidentBytes uint64 `json:"resident_bytes"`
}

type NativeCUDAImmutableWeightUploadDelta struct {
	Before NativeCUDAImmutableWeightUploadCounters `json:"before"`
	After  NativeCUDAImmutableWeightUploadCounters `json:"after"`
	Delta  NativeCUDAImmutableWeightUploadCounters `json:"delta"`
}

type NativeCUDAUploadHostRetention struct {
	Scope                string `json:"scope"`
	Accounting           string `json:"accounting"`
	Backing              string `json:"backing"`
	EntriesWithHostOwner uint64 `json:"entries_with_host_owner"`
	PayloadViewBytes     uint64 `json:"payload_view_bytes"`
	ScaleViewBytes       uint64 `json:"scale_view_bytes"`
}

type NativeCUDASequenceLockProfile struct {
	Scope                 string `json:"scope"`
	Accounting            string `json:"accounting"`
	Gate                  string `json:"gate"`
	CompletedAcquisitions uint64 `json:"completed_acquisitions"`
	WaitNS                uint64 `json:"wait_ns"`
	HoldNS                uint64 `json:"hold_ns"`
}

type NativeInferenceReceiptUnsupportedError struct {
	Reason string
}

func (e *NativeInferenceReceiptUnsupportedError) Error() string {
	return "native inference receipt unsupported: " + e.Reason
}

type InKernelQwenQ4KPrefillChunkConfigError struct {
	Value string
}

func (e *InKernelQwenQ4KPrefillChunkConfigError) Error() string {
	return "native Qwen Q4_K prefill chunk tokens " + e.Value + ": want 128..8192 (set with --native-qwen-q4k-prefill-chunk-tokens)"
}
