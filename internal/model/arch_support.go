package model

import (
	"strings"

	"github.com/anthony-chaudhary/fak/internal/cachelayout"
)

type UnsupportedArchError struct {
	Arch   string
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

const Inkling2LoopBackend = "cuda"

const Inkling2LoopMetalBackend = "metal"

func RefuseInkling2LoopBackend(backend string) error {
	if backend == Inkling2LoopBackend || (backend == Inkling2LoopMetalBackend && inkling2MetalLinked) {
		return nil
	}
	if backend == "" {
		backend = "cpu"
	}
	return &UnsupportedInkling2LoopExecutionError{Engine: "fak-native", ModelType: inkling2LoopEnvelopeType, Architecture: inkling2LoopArchitecture, Backend: backend}
}

type ForwardPathKind string

const (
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
	ForwardQwen35GDN ForwardPathKind = "qwen35-gdn"
	ForwardKimiK31   ForwardPathKind = "kimi-k31"
	ForwardErgo      ForwardPathKind = "ergo"
)

func ClassifyForwardPath(cfg Config, man map[string]tensorMeta) (ForwardPathKind, error) {
	if err := refuseErgoNative(cfg); err != nil {
		return "", err
	}
	if cfg.IsErgo() {
		return ForwardErgo, nil
	}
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

var Inkling2GGUFAliases = []string{"inkling2-small", "inkling2-mini"}

type Inkling2SafetensorsRefusal struct{ Err error }

func (e *Inkling2SafetensorsRefusal) Error() string {
	return e.Err.Error() + "; fak runs Inkling-2 from GGUF: fak run " + strings.Join(Inkling2GGUFAliases, " | fak run ")
}

func (e *Inkling2SafetensorsRefusal) Unwrap() error { return e.Err }

type UnsupportedErgoExecutionError struct {
	ModelType        string
	Architecture     string
	MoERoutingMethod string
	ExpertRMSNorm    bool
	Reason           string
}

func (e *UnsupportedErgoExecutionError) Error() string {
	arch := e.ModelType
	if arch == "" {
		arch = e.Architecture
	}
	if arch == "" {
		arch = "ergo"
	}
	reason := e.Reason
	if reason == "" {
		reason = "unsupported ReLU^2 + per-expert RMSNorm + sigmoid_topk MoE variant"
	}
	return "model: unsupported architecture " + arch +
		" (ErgoForCausalLM): " + reason +
		"; refusing to fall back to SwiGLU or softmax routing."
}

func refuseErgoNative(cfg Config) error {
	if !cfg.IsErgo() {
		return nil
	}
	method := strings.ToLower(strings.TrimSpace(cfg.MoERoutingMethod))
	if method == "" || method == "sigmoid_topk" || method == "sigmoid" {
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
		Reason:           "moe_routing_method " + cfg.MoERoutingMethod + " is not sigmoid_topk",
	}
}
