package gateway

import (
	"errors"
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/enginecache"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func newEngineCacheClient(cfg Config) (*enginecache.Client, error) {
	engineName := strings.ToLower(strings.TrimSpace(cfg.EngineCacheEngine))
	baseURL := strings.TrimSpace(cfg.EngineCacheBaseURL)
	if engineName == "" && baseURL == "" && strings.TrimSpace(cfg.EngineCacheAdminKey) == "" && cfg.EngineCacheIdleTimeout == 0 && !cfg.EngineCacheRequireExactSpan {
		return nil, nil
	}
	if engineName == "" {
		return nil, errors.New("gateway: engine cache reset requires EngineCacheEngine (sglang|vllm)")
	}
	if baseURL == "" {
		urls, err := proxyBaseURLs(cfg)
		if err != nil {
			return nil, err
		}
		if len(urls) > 1 {
			return nil, errors.New("gateway: engine cache reset with replica base URLs requires EngineCacheBaseURL")
		}
		if len(urls) == 1 {
			// urls[0] may carry a name=URL identity; the cache-control target is the URL.
			_, baseURL = parseReplicaEntry(urls[0])
		}
	}
	if baseURL == "" {
		return nil, errors.New("gateway: engine cache reset requires EngineCacheBaseURL or BaseURL")
	}
	engine := enginecache.Engine(engineName)
	switch engine {
	case enginecache.EngineSGLang, enginecache.EngineVLLM:
	default:
		return nil, fmt.Errorf("gateway: unsupported engine cache engine %q (want sglang|vllm)", cfg.EngineCacheEngine)
	}
	requiredScope := ""
	if cfg.EngineCacheRequireExactSpan {
		requiredScope = enginecache.ScopeExactSpan
	}
	return &enginecache.Client{
		Engine:        engine,
		BaseURL:       baseURL,
		AdminAPIKey:   cfg.EngineCacheAdminKey,
		IdleTimeout:   cfg.EngineCacheIdleTimeout,
		RequiredScope: requiredScope,
	}, nil
}

func HasProxyUpstream(cfg Config) (bool, error) {
	urls, err := proxyBaseURLs(cfg)
	return len(urls) != 0, err
}

func proxyBaseURLs(cfg Config) ([]string, error) {
	urls := make([]string, 0, 1+len(cfg.ReplicaBaseURLs))
	if base := strings.TrimSpace(cfg.BaseURL); base != "" {
		urls = append(urls, base)
	}
	for i, base := range cfg.ReplicaBaseURLs {
		base = strings.TrimSpace(base)
		if base == "" {
			return nil, fmt.Errorf("gateway: replica base URL %d is empty", i+1)
		}
		urls = append(urls, base)
	}
	return urls, nil
}

func newInKernelChatPlanner(cfg Config, modelID string, logf func(string, ...any)) agent.Planner {
	if cfg.ExpertParallelRanks > 1 && !cfg.InKernelModel.IsExpertParallelRankLocal() {
		cfg.InKernelModel.SetExpertParallelRanks(cfg.ExpertParallelRanks)
		if cfg.Backend != nil {
			if err := cfg.InKernelModel.SetExpertParallelDeviceCollective(cfg.Backend); err == nil {
				logf("gateway: expert-parallel ranks=%d → routed-expert AllReduceSum reduces through device collective %q (Caps().Collective=%v)", cfg.ExpertParallelRanks, cfg.Backend.Name(), cfg.Backend.Caps().Collective)
			} else {
				logf("gateway: expert-parallel ranks=%d: backend %q exposes no device collective (%v) — reducing host-side via LocalCollective (correct, single-box)", cfg.ExpertParallelRanks, cfg.Backend.Name(), err)
			}
		}
	} else if cfg.ExpertParallelRanks > 1 && cfg.InKernelModel.IsExpertParallelRankLocal() {
		logf("gateway: expert-parallel ranks=%d rank-local (sharded serve) — reducing through the serve's DistComm process group, device-collective wiring skipped", cfg.ExpertParallelRanks)
	}
	plannerCfg := cfg.InKernelPlanner
	plannerCfg.CPUOffloadExperts = cfg.CPUOffloadExperts
	if plannerCfg.CompactHistoryBudget == 0 && cfg.CompactHistoryBudget > 0 {
		plannerCfg.CompactHistoryBudget = cfg.CompactHistoryBudget
	}
	if !plannerCfg.ElideStaleReads && cfg.ElideStaleReads {
		plannerCfg.ElideStaleReads = cfg.ElideStaleReads
	}
	if !plannerCfg.DeferColdTools && cfg.DeferColdTools {
		plannerCfg.DeferColdTools = cfg.DeferColdTools
	}
	ikp := agent.NewInKernelPlannerWithConfig(cfg.InKernelModel, cfg.Tokenizer, modelID, cfg.InKernelQ4K, cfg.Backend, cfg.Metal, plannerCfg)
	selectedDFlash2, dflash2Err := dflash2Selected(cfg)
	if dflash2Err != nil {
		return &dflash2RefusedPlanner{model: modelID, err: dflash2Err}
	}
	if selectedDFlash2 {
		if err := ikp.EnableDFlash2(cfg.DFlash2Target); err != nil {
			return &dflash2RefusedPlanner{model: modelID, err: err}
		}
		return ikp
	}
	if shouldEnableMetalMTP(cfg) {
		if err := ikp.EnableMetalMTP(); err != nil {
			logf("gateway: failed to enable Metal MTP coordinator: %v", err)
		}
	}
	if shouldEnableVulkanMTP(cfg) {
		if err := ikp.EnableVulkanMTP(model.Qwen35MTPMaxDraftDepth); err != nil {
			logf("gateway: failed to enable resident %s MTP: %v", cfg.Backend.Name(), err)
		} else {
			logf("gateway: enabled request-bound resident %s MTP with resident target verification", cfg.Backend.Name())
		}
	} else if shouldEnableAdaptiveSpeculative(cfg) {
		drafter := newGatewayMultiStrategyDrafter(cfg)
		ikp.EnableSpeculativeDecoding(drafter, drafter.MaxDraft())
		logf("gateway: enabled multi-strategy adaptive speculation (proposer=%s strategy=%s max_draft=%d) with resident %s target verification", drafter.Name(), drafter.ActiveStrategy(), drafter.MaxDraft(), cfg.Backend.Name())
	} else if shouldEnableNGramSpeculative(cfg) {
		ikp.EnableSpeculativeDecoding(model.NewNGramProposalGenerator(model.NgramDrafter{
			Enabled:  true,
			MaxDraft: 4,
		}), 4)
		logf("gateway: enabled prompt n-gram speculation with resident %s target verification", cfg.Backend.Name())
	}
	return ikp
}

func shouldEnableAdaptiveSpeculative(cfg Config) bool {
	if cfg.InKernelModel == nil || cfg.Backend == nil || cfg.Metal || !cfg.InKernelQ4K {
		return false
	}
	if !isModelHybrid(cfg.InKernelModel) || !ngramSpeculativeBackendName(cfg.Backend.Name()) {
		return false
	}
	backend, ok := cfg.Backend.(compute.Qwen35SequenceAllLogitsBackend)
	if !ok || backend.Qwen35SequenceAllLogitsPath() != compute.Qwen35SequenceAllLogitsPath {
		return false
	}
	return speculativeModeSelected(cfg, "adaptive") || speculativeModeSelected(cfg, "multi") || speculativeModeSelected(cfg, "suffix")
}

func newGatewayMultiStrategyDrafter(cfg Config) *model.MultiStrategyDrafter {
	suffixCfg := model.DefaultOnlineSuffixConfig()
	ctrlCfg := model.DefaultAdaptiveSpecConfig()
	multiCfg := model.DefaultMultiStrategyConfig()
	return model.NewMultiStrategyDrafter(
		model.NewOnlineSuffixDrafter(suffixCfg),
		nil,
		model.NewAdaptiveSpecController(ctrlCfg),
		multiCfg,
	)
}

func newProxyPlanner(cfg Config, model string, baseURLs []string) (agent.Planner, error) {
	if len(baseURLs) == 1 {
		_, dialURL := parseReplicaEntry(baseURLs[0])
		return newConfiguredHTTPPlanner(cfg, model, dialURL)
	}
	replicas := make([]PlannerReplica, 0, len(baseURLs))
	for _, base := range baseURLs {
		name, dialURL := parseReplicaEntry(base)
		if name == "" {
			name = deriveReplicaName(dialURL)
		}
		p, err := newConfiguredHTTPPlanner(cfg, model, dialURL)
		if err != nil {
			return nil, err
		}
		replicas = append(replicas, PlannerReplica{
			Name:     name,
			Planner:  p,
			Endpoint: dialURL,
		})
	}
	router, err := NewReplicaDispatch(model, replicas)
	if err != nil {
		return nil, err
	}
	router.Hedge = cfg.HedgePolicy
	if envEnabled("FAK_GATEWAY_CACHE_AWARE_ROUTING") {
		router.WithCacheAwareRouting(SkewThreshold{})
	}
	if envEnabled("FAK_GATEWAY_POWER_OF_K_ROUTING") {
		if _, err := router.WithPowerOfKPolicy(DefaultPowerOfKConfig()); err != nil {
			return nil, err
		}
	}
	fm, err := buildReplicaMembership(replicas, model)
	if err != nil {
		return nil, err
	}
	router.fleet = fm
	return router, nil
}

func replicaDispatchOf(p agent.Planner) *ReplicaDispatch {
	switch v := p.(type) {
	case *ReplicaDispatch:
		return v
	case *DualPlanner:
		if rr, ok := v.Proxy().(*ReplicaDispatch); ok {
			return rr
		}
	}
	return nil
}

func newConfiguredHTTPPlanner(cfg Config, model, dialURL string) (*agent.HTTPPlanner, error) {
	p, err := agent.NewProviderHTTPPlanner(cfg.Provider, dialURL, model, cfg.APIKey)
	if err != nil {
		return nil, err
	}
	p.APIKeyFunc = cfg.APIKeyFunc
	p.AccountFailoverFunc = cfg.AccountFailoverFunc
	p.TransientTargetFunc = cfg.TransientTargetFunc
	p.ExtraHeaders = cloneConfigHeaders(cfg.ExtraHeaders)
	p.ExtraHeadersFunc = cfg.ExtraHeadersFunc
	p.ForceResponsesStream = cfg.ForceResponsesStream
	p.StreamProgressTimeout = cfg.StreamProgressTimeout
	p.StreamSoftProgressTimeout = cfg.StreamSoftProgressTimeout
	p.LlamaSlotAffinity = cfg.LlamaSlotAffinity
	p.LlamaSoftSlot = cfg.LlamaSoftSlot
	p.LlamaSoftSlotPolicy = cfg.LlamaSoftSlotPolicy
	wrapUpstreamObserver(p.Client, cfg.UpstreamResponseObserver, cfg.UpstreamTransportErrorObserver, cfg.UpstreamFailureObserver)
	return p, nil
}

func cloneConfigHeaders(in map[string]string) map[string]string {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string]string, len(in))
	for k, v := range in {
		if strings.TrimSpace(k) != "" {
			out[k] = v
		}
	}
	return out
}
