package model

import (
	"strings"

	"github.com/anthony-chaudhary/fak/internal/cachelayout"
)

// Architecture-support gate (issue #934).
//
// fak's in-kernel forward implements a fixed set of token-mixer paths: the
// standard separate-projection GQA attention (forward.go attnSeq), the qwen35
// gated full-attention + Gated-DeltaNet linear-attention hybrid (qwen35.go), the
// GLM-DSA MLA path, the MiniMax lightning-indexer path, and the Gemma-4
// heterogeneous-geometry path. A checkpoint whose architecture maps onto none of
// these would, at forward time, look up a projection tensor that does not exist
// and panic deep inside a request — exactly the failure #934 witnessed on the
// real lmstudio-community/Qwen3.6-27B-GGUF: it is a Qwen3-Next-style
// Gated-DeltaNet/SSM hybrid (fused attn_qkv + a per-layer ssm_* core, no
// self_attn.q_proj), and when its GGUF general.architecture is NOT recognized as
// the qwen35 family the loader leaves config.layer_types empty. With empty
// layer_types every layer falls to the standard attnSeq path, which calls
// m.tensor("…self_attn.q_proj.weight") and panics ("model: missing tensor …")
// on the first real /v1/chat/completions turn.
//
// refuseUnsupportedHybridArch turns that would-be mid-request panic into an
// honest, typed, named LOAD-time refusal — the model-support analogue of the
// FitTooBig capacity refusal (internal/compute FitError). It is the interim the
// #934 acceptance asks for ("a typed refusal naming the unsupported arch …
// instead of a nil/missing-tensor panic mid-request") while the full GDN/SSM
// forward + real-artifact parity (epic #931, kernels #65/#67) remains open.

// UnsupportedArchError is the typed refusal newModel returns when a checkpoint
// carries weights for an architecture whose in-kernel forward fak does not yet
// implement. A caller (fak serve) can surface a named refusal before serving a
// single token instead of binding the gateway and panicking on the first turn.
type UnsupportedArchError struct {
	// Arch is the loaded checkpoint's architecture / model_type (cfg.ModelType,
	// i.e. the GGUF general.architecture). Empty if the source did not declare one.
	Arch string
	// Tensor is one witness weight whose presence signals the unsupported arch —
	// here a per-layer Gated-DeltaNet/SSM tensor the standard forward cannot run.
	Tensor string
}

func (e *UnsupportedArchError) Error() string {
	arch := e.Arch
	if arch == "" {
		arch = "<unknown>"
	}
	return "model: unsupported architecture " + arch +
		": checkpoint carries Gated-DeltaNet/SSM hybrid weights (e.g. " + e.Tensor +
		") but config.layer_types is empty, so fak's qwen35-family GDN forward is not enabled and" +
		" the standard attention path would panic on a missing self_attn.q_proj.weight." +
		" Serving this architecture on the in-kernel forward is not yet supported (issue #934);" +
		" use a checkpoint of a supported architecture or a backend that implements it."
}

// refuseUnsupportedHybridArch fails the load with a typed UnsupportedArchError when
// the manifest carries the Gated-DeltaNet/SSM hybrid signature — any per-layer
// linear_attn.* (canonicalized ssm_*) tensor — while the config does NOT enable the
// qwen35-family hybrid forward (IsQwen35Hybrid is false because layer_types is empty).
//
// That combination is unambiguous: linear_attn.* weights exist ONLY in qwen35-family
// (Qwen3.5 / Qwen3.6 / Qwen3-Next) checkpoints, and every config that legitimately
// drives the GDN forward marks its linear-attention layers in layer_types (so
// IsQwen35Hybrid is true). The only way to reach "linear_attn weights present, hybrid
// forward disabled" is a qwen35-family GGUF whose general.architecture the loader did
// not recognize as qwen35 — precisely the #934 state. It must run BEFORE
// splitFusedProjections so the operator gets this named arch refusal rather than a
// misleading "fused tensor has N rows, config implies M" from the GDN in_proj
// (attn_qkv) being mistaken for a standard q/k/v stack.
func refuseUnsupportedHybridArch(cfg Config, man map[string]tensorMeta) error {
	if err := refuseErgoNative(cfg); err != nil {
		return err
	}
	if err := refuseQwen4ExpNative(cfg); err != nil {
		return err
	}
	if err := refuseInkling2LoopNative(cfg); err != nil {
		return &Inkling2SafetensorsRefusal{Err: err}
	}
	if cfg.IsQwen35Hybrid() {
		return nil // layer_types marks the linear-attention layers — GDN forward is wired
	}
	for name := range man {
		if strings.Contains(name, ".linear_attn.") {
			return &UnsupportedArchError{Arch: cfg.ModelType, Tensor: name}
		}
	}
	return nil
}

// Inkling2LoopBackend is the only compute backend with fak's dedicated
// inkling2_loop looped forward. The generic loader still refuses the family on
// every backend because that forward is not a *Model.
const Inkling2LoopBackend = "cuda"

// Inkling2LoopMetalBackend names the Apple-Silicon native target. It is a
// session forward selected with --metal, not a compute backend.
const Inkling2LoopMetalBackend = "metal"

// RefuseInkling2LoopBackend is nil when backend runs the looped forward and the
// typed refusal naming backend otherwise; "" is the host CPU forward. Metal is
// admitted only by a build that links the native target, so callers choosing a
// default model from this gate never pick one the binary cannot run.
func RefuseInkling2LoopBackend(backend string) error {
	if backend == Inkling2LoopBackend || (backend == Inkling2LoopMetalBackend && inkling2MetalLinked) {
		return nil
	}
	if backend == "" {
		backend = "cpu"
	}
	return &UnsupportedInkling2LoopExecutionError{Engine: "fak-native", ModelType: inkling2LoopEnvelopeType, Architecture: inkling2LoopArchitecture, Backend: backend}
}

// ForwardPathKind names the in-kernel token-mixer forward a loaded checkpoint
// dispatches to. It is the load-time, device-independent classification issue #3814
// asks for — "confirm it maps to a supported forward path (attnSeq GQA for
// llama3/dense-Qwen2.5; gemma4.go for Gemma)" — resolved from the SAME cfg predicates
// forwardHiddenRows (forward.go) switches on, so a serve/bench caller can name the
// path (or surface the typed UnsupportedArchError) BEFORE binding the gateway and
// decoding a token on Metal, instead of a missing-tensor panic mid-request.
type ForwardPathKind string

const (
	// ForwardAttnSeqGQA is the standard separate-projection GQA attention
	// (forward.go's default m.layer / attnSeq): llama3, dense Qwen2.5 /
	// Qwen2.5-Coder, and every generic q/k/v-proj checkpoint. This is the small-GQA
	// class epic #3809 selects and the #67-proven Qwen2.5-7B-Q8 Metal decode path.
	ForwardAttnSeqGQA ForwardPathKind = "attnSeq-gqa"
	// ForwardGemma4 is the Gemma-4 heterogeneous per-layer geometry path (gemma4.go).
	ForwardGemma4 ForwardPathKind = "gemma4"
	// ForwardGLMDsaMLA is the GLM-DSA / DeepSeek MLA-latent + MoE layout path.
	ForwardGLMDsaMLA ForwardPathKind = "glm-dsa-mla"
	// ForwardGLM5Next is the GLM-5.3-Flash KDA/DSA hybrid attention and sparse MoE path.
	ForwardGLM5Next ForwardPathKind = "glm5-next"
	// ForwardMiniMax is the MiniMax-M3 lightning-indexer sparse-attention path.
	ForwardMiniMax ForwardPathKind = "minimax-msa"
	// ForwardMiniMaxM4 is the MiniMax-M4 MSA2 shared-KV + compressed lookahead indexer path.
	ForwardMiniMaxM4 ForwardPathKind = "minimax-m4-msa2"
	// ForwardQwen35GDN is the qwen35-family gated full-attention + Gated-DeltaNet
	// linear-attention hybrid (qwen35.go). It rides forward.go's default m.layer,
	// which dispatches per layer on layer_types (isLinearAttnLayer); it is reached
	// only for a RECOGNIZED hybrid (IsQwen35Hybrid), never the #934 refusal state.
	ForwardQwen35GDN ForwardPathKind = "qwen35-gdn"
	// ForwardKimiK31 is the Kimi K3.1 hybrid text stack: 69 KDA linear-attention
	// layers + 24 Gated-DSA sparse-MLA layers under one layer_types dispatch
	// (kimik31_forward.go, the L8 composite over the landed L5/L6 host oracles).
	// It is reached only for a RECOGNIZED K3.1 checkpoint (IsKimiK31) whose
	// LayerTypes carry the L1 admission's "kda"/"dsa" tokens, never the generic
	// attnSeq fall-through that would panic on the KDA/DSA weight set (issue
	// #14363). Its per-layer dispatch switches on IsKimiK31KDALayer/DSALayer so
	// the classification cannot drift from what the composite actually runs.
	ForwardKimiK31 ForwardPathKind = "kimi-k31"
)

// ClassifyForwardPath resolves the in-kernel forward path a checkpoint (cfg +
// materialized manifest) will take, or returns a typed *UnsupportedArchError when the
// load gate refuses it. It runs the SAME refuseUnsupportedHybridArch newModel runs,
// then reads the SAME cfg predicates forwardHiddenRows dispatches on — so the named
// path cannot drift from what the forward actually does.
//
// This is the #3814 load-time confirmation seam: a serve/bench caller (cmd/modelbench,
// epic #3809 children #4/#6) asserts the selected small-GQA checkpoint maps to a
// supported path — or gets a named refusal — before serving a real
// /v1/chat/completions turn on Metal, never a mid-request missing-tensor panic. The
// case order mirrors forwardHiddenRows: gemma4, then MLA/MoE, then MiniMax MSA, then
// the qwen35 GDN hybrid, with standard GQA as the default.
func ClassifyForwardPath(cfg Config, man map[string]tensorMeta) (ForwardPathKind, error) {
	// Ergo has no in-kernel forward yet: fail closed before it can classify as
	// ForwardAttnSeqGQA or silently fall back to SwiGLU / softmax routing.
	if err := refuseErgoNative(cfg); err != nil {
		return "", err
	}
	// V4.1 has no generic forward path: refuse here, before it can classify as
	// ForwardAttnSeqGQA and reach a forward over V4.1 geometry. The load gate
	// refuses earlier; this is the independent forward-selection seam.
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return "", err
	}
	if cfg.GLM5Next {
		if man == nil {
			return "", &GLM5NextUnsupportedError{ModelType: glm5NextModelType, Architecture: glm5NextArchitecture}
		}
		if err := validateGLM5NextManifestFor(cfg, man); err != nil {
			return "", err
		}
		return ForwardGLM5Next, nil
	}
	if err := refuseUnsupportedHybridArch(cfg, man); err != nil {
		return "", err
	}
	// Kimi K3.1 before the qwen35 check: K3.1 shares no layer_types token with
	// qwen35, but it must never fall through to the generic attnSeq path (its
	// KDA/DSA weight set has no self_attn.q_proj). IsKimiK31 is the arch identity;
	// a checkpoint whose LayerTypes carry the L1 admission's "kda"/"dsa" tokens is
	// the one the composite dispatches (kimik31_forward.go). A recognized K3.1
	// family with no layer_types yet (config parsed, admission not applied) is
	// still named ForwardKimiK31 so classification never guesses attnSeq.
	if cfg.IsKimiK31() {
		return ForwardKimiK31, nil
	}
	switch {
	case cfg.isGemma4():
		return ForwardGemma4, nil
	case cfg.usesMLAMoELayout():
		return ForwardGLMDsaMLA, nil
	case cfg.isMiniMaxM4():
		return ForwardMiniMaxM4, nil
	case cfg.isMiniMaxSparseAttn():
		return ForwardMiniMax, nil
	case cfg.IsQwen35Hybrid():
		return ForwardQwen35GDN, nil
	default:
		return ForwardAttnSeqGQA, nil
	}
}

// cacheLayout derives the per-layer hybrid cache-type registry (#942) for this config
// from its layer_types. It is the model-side adapter over cachelayout.NewModelCacheLayout:
// the classification vocabulary (LayerKind / LayerCacheDescriptor / ModelCacheLayout)
// and the geometry live in cachelayout, so the swap, checkpoint and block-store seams share
// ONE per-layer storage-granularity answer instead of re-deriving a layout from
// constants. Derived on demand from the immutable loaded Config; pure and deterministic.
func (c Config) cacheLayout() cachelayout.ModelCacheLayout {
	return cachelayout.NewModelCacheLayout(c.LayerTypes, cachelayout.CacheLayoutGeometry{
		NumKVHeads:          c.NumKVHeads,
		HeadDim:             c.HeadDim,
		LinearNumValueHeads: c.LinearNumValueHeads,
		LinearKeyHeadDim:    c.LinearKeyHeadDim,
		LinearValueHeadDim:  c.LinearValueHeadDim,
		LinearConvKernelDim: c.LinearConvKernelDim,
	})
}

// Inkling2GGUFAliases are the run-by-name aliases that load Inkling-2 through
// the GGUF arm, which is the only inkling2 path fak runs.
var Inkling2GGUFAliases = []string{"inkling2-small", "inkling2-mini"}

// Inkling2SafetensorsRefusal is the safetensors/HF-path refusal for an
// inkling2_loop checkpoint. It wraps the UnsupportedInkling2LoopExecutionError
// and points the user at the GGUF aliases.
type Inkling2SafetensorsRefusal struct{ Err error }

func (e *Inkling2SafetensorsRefusal) Error() string {
	return e.Err.Error() + "; fak runs Inkling-2 from GGUF: fak run " + strings.Join(Inkling2GGUFAliases, " | fak run ")
}

func (e *Inkling2SafetensorsRefusal) Unwrap() error { return e.Err }

// UnsupportedErgoExecutionError is returned when an Amazon Ergo checkpoint
// (model_type "ergo" / ErgoForCausalLM) is loaded or classified before its
// ReLU^2 + per-expert RMSNorm + sigmoid_topk MoE forward path is implemented.
type UnsupportedErgoExecutionError struct {
	ModelType        string
	Architecture     string
	MoERoutingMethod string
	ExpertRMSNorm    bool
}

func (e *UnsupportedErgoExecutionError) Error() string {
	arch := e.ModelType
	if arch == "" {
		arch = e.Architecture
	}
	if arch == "" {
		arch = "ergo"
	}
	return "model: unsupported architecture " + arch +
		" (ErgoForCausalLM): ReLU^2 + per-expert RMSNorm + sigmoid_topk MoE forward is not yet implemented" +
		"; refusing to fall back to SwiGLU or softmax routing."
}

func refuseErgoNative(cfg Config) error {
	if !cfg.IsErgo() {
		return nil
	}
	arch := ""
	if len(cfg.Architectures) > 0 {
		arch = cfg.Architectures[0]
	}
	return &UnsupportedErgoExecutionError{
		ModelType:        cfg.ModelType,
		Architecture:     arch,
		MoERoutingMethod: cfg.MoERoutingMethod,
		ExpertRMSNorm:    cfg.MoEExpertOutputRMSNorm,
	}
}
