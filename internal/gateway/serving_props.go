package gateway

import (
	"net/http"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/cacheobs"
)

const (
	servingPropsSchema = "fak.props.v1"
	servingSlotsSchema = "fak.slots.v1"

	servingSlotsScope = "process-lifetime total over served in-kernel turns; not a per-request counter"

	servingSlotModel = "single shared resident radix KV prefix serving all concurrent sequences; not one slot per request"
)

type servingPropsGenerationSettings struct {
	NCtx int `json:"n_ctx,omitempty"`
}

type servingPropsWire struct {
	TotalSlots *int `json:"total_slots,omitempty"`
	// TotalSlotsSource names the field the cap was read from.
	TotalSlotsSource string `json:"fak_total_slots_source,omitempty"`

	AdmissionTokenBudget       *int   `json:"admission_token_budget,omitempty"`
	AdmissionTokenBudgetSource string `json:"admission_token_budget_source,omitempty"`
	AdmissionPreallocTokens    *int   `json:"admission_prealloc_tokens,omitempty"`

	DefaultGenerationSettings servingPropsGenerationSettings `json:"default_generation_settings"`

	BuildInfo  string `json:"build_info"`
	ModelAlias string `json:"model_alias,omitempty"`

	EndpointSlots   bool `json:"endpoint_slots"`
	EndpointMetrics bool `json:"endpoint_metrics"`

	Schema  string `json:"fak_schema"`
	Planner string `json:"fak_planner"`
	Engine  string `json:"fak_engine,omitempty"`

	RunningRequests    *int     `json:"fak_running_requests,omitempty"`
	WaitingRequests    *int     `json:"fak_waiting_requests,omitempty"`
	PrefixCacheHitRate *float64 `json:"fak_prefix_cache_hit_rate,omitempty"`
	InKernelModel      bool     `json:"fak_in_kernel_model"`
}

type servingSlotWire struct {
	ID                     int    `json:"id"`
	NCtx                   *int   `json:"n_ctx,omitempty"`
	IsProcessing           bool   `json:"is_processing"`
	NPromptTokens          uint64 `json:"n_prompt_tokens"`
	NPromptTokensProcessed uint64 `json:"n_prompt_tokens_processed"`
	NPromptTokensCache     uint64 `json:"n_prompt_tokens_cache"`

	// Scope / SlotModel / Source are the disclosures.
	Scope     string            `json:"fak_scope"`
	SlotModel string            `json:"fak_slot_model"`
	Source    map[string]string `json:"fak_source"`
	// InKernelModel separates "nothing feeds the tap here" from "idle".
	InKernelModel bool    `json:"fak_in_kernel_model"`
	Turns         uint64  `json:"fak_kv_prefix_turns_total"`
	ReuseRatio    float64 `json:"fak_kv_prefix_reuse_ratio"`
}

func (s *Server) handleProps(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	writeJSON(w, http.StatusOK, s.servingProps())
}

func (s *Server) servingProps() servingPropsWire {
	out := servingPropsWire{
		DefaultGenerationSettings: servingPropsGenerationSettings{
			NCtx: inKernelContextWindow(s.planner),
		},
		BuildInfo:       s.servingPropsBuildInfo(),
		ModelAlias:      strings.TrimSpace(s.model),
		EndpointSlots:   s.servingRouteServed("/slots"),
		EndpointMetrics: s.servingRouteServed("/metrics"),
		Schema:          servingPropsSchema,
		Planner:         plannerKind(s.planner),
		Engine:          strings.TrimSpace(s.engineID),
		InKernelModel:   plannerKind(s.planner) == "inkernel",
	}

	s.admissionMu.RLock()
	admission := s.admissionCtl
	s.admissionMu.RUnlock()
	if admission != nil {
		policy := admission.Policy()
		if maxSeqs := policy.MaxNumSeqs; maxSeqs > 0 {
			total := maxSeqs
			out.TotalSlots = &total
			out.TotalSlotsSource = "gateway AdmissionPolicy.MaxNumSeqs (sequence-count cap, not the effective concurrency; admission_token_budget is the binding bound)"
		}
		if budget := policy.TokenBudget; budget > 0 {
			out.AdmissionTokenBudget = &budget
			out.AdmissionTokenBudgetSource = admission.TokenBudgetProvenance()
		}
		prealloc := policy.preallocCeiling()
		out.AdmissionPreallocTokens = &prealloc
		st := admission.Stats()
		running, waiting := int(st.Running), int(st.Waiting)
		out.RunningRequests = &running
		out.WaitingRequests = &waiting
	}

	kv := cacheobs.Default.Snapshot()
	if kv.Turns > 0 {
		hit := kv.ReuseRatio
		out.PrefixCacheHitRate = &hit
	}
	return out
}

func (s *Server) servingPropsBuildInfo() string {
	vdso := false
	if s.k != nil {
		vdso = s.k.VDSOEnabled()
	}
	return strings.Join([]string{
		"fak/" + servingPropsOr(s.version, "unknown"),
		"engine=" + servingPropsOr(s.engineID, "unknown"),
		"planner=" + plannerKind(s.planner),
		"model=" + servingPropsOr(s.model, "unknown"),
		"vdso=" + strconv.FormatBool(vdso),
	}, " ")
}

func (s *Server) servingRouteServed(pattern string) bool {
	for _, rt := range s.routeTable() {
		if rt.pattern == pattern {
			return true
		}
	}
	return false
}

func (s *Server) handleSlots(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	writeJSON(w, http.StatusOK, s.servingSlots())
}

func (s *Server) servingSlots() []servingSlotWire {
	kv := cacheobs.Default.Snapshot()
	slot := servingSlotWire{
		ID:                     0,
		IsProcessing:           kv.Turns > 0,
		NPromptTokens:          kv.PromptTokens,
		NPromptTokensProcessed: kv.PromptTokens,
		NPromptTokensCache:     kv.ReusedTokens,
		Scope:                  servingSlotsScope,
		SlotModel:              servingSlotModel,
		InKernelModel:          plannerKind(s.planner) == "inkernel",
		Turns:                  kv.Turns,
		ReuseRatio:             kv.ReuseRatio,
		Source: map[string]string{
			"n_prompt_tokens":           "fak_gateway_kv_prefix_prompt_tokens_total",
			"n_prompt_tokens_processed": "fak_gateway_kv_prefix_prompt_tokens_total",
			"n_prompt_tokens_cache":     "fak_gateway_kv_prefix_reused_tokens_total",
			"fak_kv_prefix_turns_total": "fak_gateway_kv_prefix_turns_total",
		},
	}
	if nctx := inKernelContextWindow(s.planner); nctx > 0 {
		slot.NCtx = &nctx
	}
	return []servingSlotWire{slot}
}

func servingPropsOr(v, fallback string) string {
	if v = strings.TrimSpace(v); v != "" {
		return v
	}
	return fallback
}
