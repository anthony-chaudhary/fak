package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/mathx"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

type PerAspectRouterConfig struct {
	Roster                    *modelroute.Roster
	Manifest                  *modelroute.Manifest
	Candidates                []modelroute.Candidate
	Bounds                    modelroute.EscalationBounds
	DefaultClass              modelroute.WorkClass
	MinFailuresBeforeEscalate int
	MaxSameRungRetries        int
	Planners                  map[string]agent.Planner
	LocalFleetModels          []string
	AutoRetryInRequest        bool
	EvaluateHTTPAttempt       func(req AspectRouteRequest, dec AspectRouteDecision, status int, hdr http.Header, body []byte) modelroute.AttemptResult
}

type AspectRouteRequest struct {
	WorkItemID string
	Subject    modelroute.Subject
	Serving    modelroute.ServingReport
	OnBoxOnly  bool
}

type AspectRouteDecision struct {
	Subject          modelroute.Subject
	ManifestDecision modelroute.Decision
	Classification   modelroute.Classification
	Placement        modelroute.Placement
	Escalated        bool
	PriorEscalations int
	Attempts         int
}

type WorkItemEscalationState struct {
	WorkItemID           string
	Attempts             int
	UnderpoweredFailures int
	SameRungRetries      int
	PriorEscalations     int
	MinZone              modelroute.PlacementZone
	LastPlacement        modelroute.Placement
	LastVerdict          modelroute.EscalationVerdict
	Exhausted            bool
	ExhaustedReason      string
}

type AspectAttemptRecord struct {
	Attempt   int
	Decision  AspectRouteDecision
	Result    modelroute.AttemptResult
	Verdict   modelroute.EscalationVerdict
	Duration  time.Duration
	CallError error
}

type AspectExecutionResult struct {
	FinalDecision AspectRouteDecision
	FinalVerdict  modelroute.EscalationVerdict
	Attempts      []AspectAttemptRecord
}

type AspectChatResult struct {
	Execution  AspectExecutionResult
	Completion *agent.Completion
}

type AspectAttemptFunc func(ctx context.Context, decision AspectRouteDecision) (modelroute.AttemptResult, error)

type workItemRouteState struct {
	attempts             int
	underpoweredFailures int
	sameRungRetries      int
	priorEscalations     int
	minZone              modelroute.PlacementZone
	lastPlacement        modelroute.Placement
	lastVerdict          modelroute.EscalationVerdict
	exhausted            bool
	exhaustedReason      string
	onBoxOnly            bool
}

type PerAspectRouter struct {
	mu                        sync.Mutex
	roster                    *modelroute.Roster
	manifest                  *modelroute.Manifest
	candidates                []modelroute.Candidate
	bounds                    modelroute.EscalationBounds
	defaultClass              modelroute.WorkClass
	minFailuresBeforeEscalate int
	maxSameRungRetries        int
	planners                  map[string]agent.Planner
	httpPlanners              map[string]*agent.HTTPPlanner
	localFleetModels          map[string]bool
	autoRetryInRequest        bool
	evaluateHTTP              func(req AspectRouteRequest, dec AspectRouteDecision, status int, hdr http.Header, body []byte) modelroute.AttemptResult
	items                     map[string]*workItemRouteState
}

func NewPerAspectRouter(cfg PerAspectRouterConfig) (*PerAspectRouter, error) {
	if cfg.Roster == nil {
		return nil, ErrPerAspectNoRoster
	}
	if err := cfg.Roster.Validate(); err != nil {
		return nil, fmt.Errorf("gateway: per-aspect router roster: %w", err)
	}
	if cfg.Manifest != nil {
		if err := cfg.Manifest.Validate(); err != nil {
			return nil, fmt.Errorf("gateway: per-aspect router manifest: %w", err)
		}
	}
	if len(cfg.Candidates) == 0 {
		return nil, ErrPerAspectNoCandidates
	}
	for _, cand := range cfg.Candidates {
		if strings.TrimSpace(cand.Model) == "" {
			return nil, errors.New("gateway: per-aspect router candidate has empty model id")
		}
		if _, err := cfg.Roster.Resolve(cand.Model); err != nil {
			return nil, fmt.Errorf("gateway: per-aspect router candidate %q: %w", cand.Model, err)
		}
	}
	defaultClass := cfg.DefaultClass
	if defaultClass == "" {
		defaultClass = modelroute.ClassRoutine
	}
	minFail := cfg.MinFailuresBeforeEscalate
	if minFail <= 0 {
		minFail = 1
	}
	maxSame := cfg.MaxSameRungRetries
	if maxSame <= 0 {
		maxSame = 1
	}
	planners := make(map[string]agent.Planner, len(cfg.Planners))
	for k, v := range cfg.Planners {
		if v != nil {
			planners[k] = v
		}
	}
	localFleet := make(map[string]bool, len(cfg.LocalFleetModels))
	for _, m := range cfg.LocalFleetModels {
		if trimmed := strings.TrimSpace(m); trimmed != "" {
			localFleet[trimmed] = true
		}
	}
	return &PerAspectRouter{
		roster:                    cfg.Roster,
		manifest:                  cfg.Manifest,
		candidates:                append([]modelroute.Candidate(nil), cfg.Candidates...),
		bounds:                    cfg.Bounds,
		defaultClass:              defaultClass,
		minFailuresBeforeEscalate: minFail,
		maxSameRungRetries:        maxSame,
		planners:                  planners,
		httpPlanners:              make(map[string]*agent.HTTPPlanner),
		localFleetModels:          localFleet,
		autoRetryInRequest:        cfg.AutoRetryInRequest,
		evaluateHTTP:              cfg.EvaluateHTTPAttempt,
		items:                     make(map[string]*workItemRouteState),
	}, nil
}

func (r *PerAspectRouter) State(workItemID string) (WorkItemEscalationState, bool) {
	if r == nil || strings.TrimSpace(workItemID) == "" {
		return WorkItemEscalationState{}, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	st, ok := r.items[strings.TrimSpace(workItemID)]
	if !ok {
		return WorkItemEscalationState{}, false
	}
	return WorkItemEscalationState{
		WorkItemID:           strings.TrimSpace(workItemID),
		Attempts:             st.attempts,
		UnderpoweredFailures: st.underpoweredFailures,
		SameRungRetries:      st.sameRungRetries,
		PriorEscalations:     st.priorEscalations,
		MinZone:              st.minZone,
		LastPlacement:        st.lastPlacement,
		LastVerdict:          st.lastVerdict,
		Exhausted:            st.exhausted,
		ExhaustedReason:      st.exhaustedReason,
	}, true
}

func (r *PerAspectRouter) ResetWorkItem(workItemID string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.items, strings.TrimSpace(workItemID))
}

func (r *PerAspectRouter) RouteSubject(_ context.Context, req AspectRouteRequest) (AspectRouteDecision, error) {
	if r == nil || r.roster == nil {
		return AspectRouteDecision{}, ErrPerAspectNoRoster
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	itemKey := strings.TrimSpace(req.WorkItemID)
	var st *workItemRouteState
	if itemKey != "" {
		st = r.ensureItemLocked(itemKey)
		if st.exhausted {
			return AspectRouteDecision{}, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, st.exhaustedReason)
		}
	}

	onBoxOnly := req.OnBoxOnly || isSensitiveRoutingLabels(req.Subject.Labels) || (st != nil && st.onBoxOnly)
	if st != nil && onBoxOnly {
		st.onBoxOnly = true
	}
	bounds := r.effectiveBoundsLocked(onBoxOnly)

	subj, manifestDec := r.prepareSubjectLocked(req.Subject)
	minZone := modelroute.ZoneDevice
	maxZone := modelroute.PlacementZone("")
	if st != nil && st.minZone.Valid() {
		minZone = st.minZone
		if bounds.Ceiling.Valid() {
			maxZone = bounds.Ceiling
		}
	}
	if onBoxOnly {
		maxZone = modelroute.ZoneDevice
	}
	if maxZone.Valid() && minZone.Rank() > maxZone.Rank() {
		if st != nil {
			st.exhausted = true
			st.exhaustedReason = modelroute.ReasonAtCeiling
		}
		return AspectRouteDecision{}, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, modelroute.ReasonAtCeiling)
	}

	cands := r.filterCandidatesLocked(minZone, maxZone, manifestDec)
	if len(cands) == 0 {
		reason := modelroute.ReasonNoZoneCanServe
		if maxZone.Valid() {
			reason = modelroute.ReasonAtCeiling
		}
		if st != nil {
			st.exhausted = true
			st.exhaustedReason = reason
		}
		return AspectRouteDecision{}, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, reason)
	}

	placement, cls, err := r.placeWithServingLocked(subj, cands, req.Serving)
	if err != nil {
		return AspectRouteDecision{}, err
	}
	if onBoxOnly && placement.Target.Remote() {
		return AspectRouteDecision{}, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, modelroute.ReasonAtCeiling)
	}

	dec := AspectRouteDecision{
		Subject:          subj,
		ManifestDecision: manifestDec,
		Classification:   cls,
		Placement:        placement,
	}
	if st != nil {
		st.lastPlacement = placement
		if !st.minZone.Valid() {
			st.minZone = placement.Zone
		}
		dec.Escalated = st.priorEscalations > 0
		dec.PriorEscalations = st.priorEscalations
		dec.Attempts = st.attempts
	}
	return dec, nil
}

func (r *PerAspectRouter) AfterAttempt(_ context.Context, workItemID string, placement modelroute.Placement, res modelroute.AttemptResult) (modelroute.EscalationVerdict, *AspectRouteDecision, error) {
	if r == nil || r.roster == nil {
		return modelroute.EscalationVerdict{Action: modelroute.ActionStop, Reason: modelroute.ReasonUnplacedAttempt}, nil, ErrPerAspectNoRoster
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	itemKey := strings.TrimSpace(workItemID)
	var st *workItemRouteState
	priorEsc := 0
	sameRungRetries := 0
	onBoxOnly := false
	if itemKey != "" {
		st = r.ensureItemLocked(itemKey)
		st.attempts++
		priorEsc = st.priorEscalations
		sameRungRetries = st.sameRungRetries
		onBoxOnly = st.onBoxOnly
	}
	bounds := r.effectiveBoundsLocked(onBoxOnly)

	if res.Succeeded {
		if st != nil {
			st.underpoweredFailures = 0
			st.sameRungRetries = 0
		}
		verdict := modelroute.AfterAttempt(placement, res, bounds, priorEsc)
		if st != nil {
			st.lastVerdict = verdict
		}
		return verdict, nil, nil
	}

	if res.Fail == modelroute.FailUnderpowered {
		underFailures := 1
		if st != nil {
			st.underpoweredFailures++
			underFailures = st.underpoweredFailures
		}
		if underFailures < r.minFailuresBeforeEscalate {
			if sameRungRetries >= r.maxSameRungRetries {
				verdict := modelroute.EscalationVerdict{Action: modelroute.ActionStop, From: placement.Zone, Reason: modelroute.ReasonBudgetSpent}
				r.markExhaustedLocked(st, verdict)
				return verdict, nil, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, verdict.Reason)
			}
			if st != nil {
				st.sameRungRetries++
			}
			verdict := modelroute.EscalationVerdict{
				Action: modelroute.ActionRetrySameRung,
				From:   placement.Zone,
				Reason: "awaiting-multi-turn-failure-threshold",
			}
			if st != nil {
				st.lastVerdict = verdict
			}
			nextDec := AspectRouteDecision{
				Placement:        placement,
				Escalated:        priorEsc > 0,
				PriorEscalations: priorEsc,
			}
			if st != nil {
				nextDec.Attempts = st.attempts
			}
			return verdict, &nextDec, nil
		}
	}

	verdict := modelroute.AfterAttempt(placement, res, bounds, priorEsc)
	switch verdict.Action {
	case modelroute.ActionRetrySameRung:
		if sameRungRetries >= r.maxSameRungRetries {
			stop := modelroute.EscalationVerdict{Action: modelroute.ActionStop, From: placement.Zone, Reason: verdict.Reason}
			r.markExhaustedLocked(st, stop)
			return stop, nil, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, stop.Reason)
		}
		if st != nil {
			st.sameRungRetries++
			st.lastVerdict = verdict
		}
		nextDec := AspectRouteDecision{
			Placement:        placement,
			Escalated:        priorEsc > 0,
			PriorEscalations: priorEsc,
		}
		if st != nil {
			nextDec.Attempts = st.attempts
		}
		return verdict, &nextDec, nil

	case modelroute.ActionEscalate:
		maxZone := bounds.Ceiling
		if onBoxOnly {
			maxZone = modelroute.ZoneDevice
		}
		if !maxZone.Valid() || verdict.To.Rank() > maxZone.Rank() {
			stop := modelroute.EscalationVerdict{Action: modelroute.ActionStop, From: placement.Zone, Reason: modelroute.ReasonAtCeiling}
			r.markExhaustedLocked(st, stop)
			return stop, nil, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, stop.Reason)
		}
		cands := r.filterCandidatesLocked(verdict.To, maxZone, modelroute.Decision{})
		if len(cands) == 0 {
			stop := modelroute.EscalationVerdict{Action: modelroute.ActionStop, From: placement.Zone, Reason: modelroute.ReasonAtCeiling}
			r.markExhaustedLocked(st, stop)
			return stop, nil, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, stop.Reason)
		}
		escSubj := modelroute.Subject{
			Aspect: modelroute.AspectStep,
			Labels: map[string]string{modelroute.ClassLabel: string(r.defaultClass)},
		}
		if onBoxOnly {
			escSubj.Labels["sensitivity"] = "tenant"
		}
		nextPlacement, cls, err := r.roster.PlaceSubject(escSubj, cands)
		if err != nil || nextPlacement.Zone.Rank() > maxZone.Rank() || (onBoxOnly && nextPlacement.Target.Remote()) {
			stop := modelroute.EscalationVerdict{Action: modelroute.ActionStop, From: placement.Zone, Reason: modelroute.ReasonAtCeiling}
			r.markExhaustedLocked(st, stop)
			return stop, nil, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, stop.Reason)
		}
		if st != nil {
			st.priorEscalations++
			st.underpoweredFailures = 0
			st.sameRungRetries = 0
			st.minZone = nextPlacement.Zone
			st.lastPlacement = nextPlacement
			st.lastVerdict = verdict
		}
		nextDec := &AspectRouteDecision{
			Subject:          escSubj,
			Classification:   cls,
			Placement:        nextPlacement,
			Escalated:        true,
			PriorEscalations: priorEsc + 1,
		}
		if st != nil {
			nextDec.Attempts = st.attempts
		}
		return verdict, nextDec, nil

	default:
		r.markExhaustedLocked(st, verdict)
		return verdict, nil, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, verdict.Reason)
	}
}

func (r *PerAspectRouter) Execute(ctx context.Context, req AspectRouteRequest, fn AspectAttemptFunc) (AspectExecutionResult, error) {
	if fn == nil {
		return AspectExecutionResult{}, errors.New("gateway: per-aspect execute requires attempt callback")
	}
	dec, err := r.RouteSubject(ctx, req)
	if err != nil {
		return AspectExecutionResult{}, err
	}
	var out AspectExecutionResult
	maxLoop := 1 + r.maxSameRungRetries + mathx.MaxInt(r.bounds.MaxAttempts, 0) + 2
	for i := 0; i < maxLoop; i++ {
		began := time.Now()
		res, callErr := fn(ctx, dec)
		verdict, nextDec, escErr := r.AfterAttempt(ctx, req.WorkItemID, dec.Placement, res)
		out.Attempts = append(out.Attempts, AspectAttemptRecord{
			Attempt:   i + 1,
			Decision:  dec,
			Result:    res,
			Verdict:   verdict,
			Duration:  time.Since(began),
			CallError: callErr,
		})
		out.FinalDecision = dec
		out.FinalVerdict = verdict
		if verdict.Action == modelroute.ActionAccept || verdict.Action == modelroute.ActionVerifyFirst {
			return out, nil
		}
		if escErr != nil || nextDec == nil {
			if escErr != nil {
				return out, escErr
			}
			return out, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, verdict.Reason)
		}
		nextDec.Subject = dec.Subject
		dec = *nextDec
	}
	return out, fmt.Errorf("%w: %s", ErrPerAspectEscalationExhausted, modelroute.ReasonBudgetSpent)
}

func (r *PerAspectRouter) DispatchChat(ctx context.Context, req AspectRouteRequest, messages []agent.Message, tools []agent.ToolDef, eval func(*agent.Completion, error) modelroute.AttemptResult, opts ...agent.SampleOpt) (AspectChatResult, error) {
	var finalComp *agent.Completion
	execRes, err := r.Execute(ctx, req, func(callCtx context.Context, dec AspectRouteDecision) (modelroute.AttemptResult, error) {
		planner, wireModel, perr := r.plannerForPlacement(dec.Placement)
		if perr != nil {
			return modelroute.AttemptResult{Fail: modelroute.FailWorkItem}, perr
		}
		callOpts := append([]agent.SampleOpt(nil), opts...)
		if wireModel != "" {
			callOpts = append(callOpts, agent.WithModel(wireModel))
		}
		comp, cerr := planner.Complete(callCtx, messages, tools, callOpts...)
		if cerr == nil && comp != nil {
			finalComp = comp
		}
		if eval != nil {
			return eval(comp, cerr), cerr
		}
		return defaultCompletionAttemptResult(comp, cerr), cerr
	})
	return AspectChatResult{Execution: execRes, Completion: finalComp}, err
}

func (r *PerAspectRouter) WrapHandler(srv *Server) http.Handler {
	inner := srv.Handler()
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if r == nil || srv == nil {
			inner.ServeHTTP(w, req)
			return
		}
		switch {
		case req.Method == http.MethodPost && (req.URL.Path == "/v1/chat/completions" || req.URL.Path == "/v1/messages"):
			r.serveAspectChatHTTP(w, req, srv, inner)
		case req.Method == http.MethodPost && req.URL.Path == "/v1/fak/syscall":
			srv.withAuth(http.HandlerFunc(func(aw http.ResponseWriter, ar *http.Request) {
				r.serveAspectSyscallHTTP(aw, ar, srv)
			})).ServeHTTP(w, req)
		default:
			inner.ServeHTTP(w, req)
		}
	})
}

func (r *PerAspectRouter) serveAspectChatHTTP(w http.ResponseWriter, req *http.Request, srv *Server, inner http.Handler) {
	rawBody, err := io.ReadAll(http.MaxBytesReader(w, req.Body, maxTranscriptBody))
	if err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return
	}
	var chatReq ChatRequest
	if err := json.Unmarshal(rawBody, &chatReq); err != nil {
		fwd := req.Clone(req.Context())
		fwd.Body = io.NopCloser(bytes.NewReader(rawBody))
		inner.ServeHTTP(w, fwd)
		return
	}
	aspect := aspectFromHTTPRequest(req, chatReq)
	workItem := workItemFromHTTPRequest(req, "")
	routeReq := r.buildHTTPSubjectRequest(req, aspect, workItem, chatReq.Messages, chatReq.Tools)

	dec, err := r.RouteSubject(req.Context(), routeReq)
	if err != nil {
		r.writeExhaustedHTTP(w, workItem, aspect, err)
		return
	}

	maxAttempts := 1
	if r.autoRetryInRequest {
		maxAttempts = 1 + r.maxSameRungRetries + mathx.MaxInt(r.bounds.MaxAttempts, 0) + 1
	}
	for i := 0; i < maxAttempts; i++ {
		if srv.metrics != nil && r.manifest != nil {
			srv.metrics.observeRouteDecision(r.manifest.Version, dec.ManifestDecision, 0)
		}
		targetModel := dec.Placement.Model
		if dec.Placement.Zone == modelroute.ZoneDevice && r.isLocalFleetModel(dec.Placement.Model) && srv.FleetRouter() != nil {
			targetModel = srv.model
		}
		fwdBody := rewriteJSONModel(rawBody, targetModel)
		fwd := req.Clone(req.Context())
		fwd.Body = io.NopCloser(bytes.NewReader(fwdBody))
		fwd.ContentLength = int64(len(fwdBody))

		rec := httptest.NewRecorder()
		inner.ServeHTTP(rec, fwd)

		res := r.evalHTTP(routeReq, dec, rec.Code, rec.Header(), rec.Body.Bytes())
		verdict, nextDec, escErr := r.AfterAttempt(req.Context(), workItem, dec.Placement, res)
		if r.autoRetryInRequest && escErr == nil && nextDec != nil &&
			(verdict.Action == modelroute.ActionRetrySameRung || verdict.Action == modelroute.ActionEscalate) {
			nextDec.Subject = dec.Subject
			nextDec.ManifestDecision = dec.ManifestDecision
			dec = *nextDec
			continue
		}
		if r.autoRetryInRequest && escErr != nil && !res.Succeeded && verdict.Action == modelroute.ActionStop {
			r.writeStopHeaders(w, aspect, dec, verdict)
			writeErrCode(w, http.StatusServiceUnavailable, "escalation_bounds_exhausted", escErr.Error())
			return
		}
		copyResponseHeaders(w.Header(), rec.Header())
		r.writeStopHeaders(w, aspect, dec, verdict)
		w.WriteHeader(rec.Code)
		_, _ = w.Write(rec.Body.Bytes())
		return
	}
	r.writeExhaustedHTTP(w, workItem, aspect, ErrPerAspectEscalationExhausted)
}

func (r *PerAspectRouter) serveAspectSyscallHTTP(w http.ResponseWriter, req *http.Request, srv *Server) {
	scReq, ok := srv.decodeSyscall(w, req)
	if !ok {
		return
	}
	aspect := aspectFromHeaderOrDefault(req, modelroute.AspectToolCall)
	workItem := workItemFromHTTPRequest(req, scReq.TraceID)
	labels := map[string]string{
		"read_only": boolLabel(scReq.ReadOnly),
	}
	if p := principalFor(req, scReq.Principal); p != "" {
		labels["tenant"] = p
	}
	if sens := strings.TrimSpace(req.Header.Get(HeaderFakSensitivity)); sens != "" {
		labels["sensitivity"] = sens
	}
	if wc := strings.TrimSpace(req.Header.Get(HeaderFakWorkClass)); wc != "" {
		labels[modelroute.ClassLabel] = wc
	}
	routeReq := AspectRouteRequest{
		WorkItemID: workItem,
		OnBoxOnly:  isSensitiveRoutingLabels(labels),
		Subject: modelroute.Subject{
			Aspect:     aspect,
			Tool:       scReq.Tool,
			Complexity: parseComplexityHeader(req.Header.Get(HeaderFakComplexity)),
			Labels:     labels,
		},
	}

	dec, err := r.RouteSubject(req.Context(), routeReq)
	if err != nil {
		r.writeExhaustedHTTP(w, workItem, aspect, err)
		return
	}

	ctx := WithPrincipal(req.Context(), principalFor(req, scReq.Principal))
	maxAttempts := 1
	if r.autoRetryInRequest {
		maxAttempts = 1 + r.maxSameRungRetries + mathx.MaxInt(r.bounds.MaxAttempts, 0) + 1
	}
	for i := 0; i < maxAttempts; i++ {
		if srv.metrics != nil && r.manifest != nil {
			srv.metrics.observeRouteDecision(r.manifest.Version, dec.ManifestDecision, 0)
		}
		tc, berr := srv.buildCall(ctx, scReq.Tool, rawArgs(scReq.Arguments), scReq.ReadOnly, scReq.Witness, scReq.TraceID)
		if berr != nil {
			writeErr(w, http.StatusBadRequest, berr.Error())
			return
		}
		if dec.Placement.Target.Account != "" && nativeToolName(tc.Tool) == "" && !isExecCommandRequest(tc) {
			tc.Engine = dec.Placement.Target.EngineRoute()
		}
		if sens := labels["sensitivity"]; sens != "" {
			tc.Meta["sensitivity"] = sens
		}
		resEnv, wv := r.executeKernelSyscall(ctx, srv, tc)
		body, _ := json.Marshal(SyscallResponse{Verdict: wv, Result: resEnv, TraceID: tc.TraceID})
		status := http.StatusOK
		if wv.Kind == "DENY" {
			status = http.StatusForbidden
		}
		attemptRes := r.evalHTTP(routeReq, dec, status, nil, body)
		if !attemptRes.Succeeded && wv.Kind == "DENY" {
			attemptRes = modelroute.AttemptResult{Fail: modelroute.FailRefused}
		}
		verdict, nextDec, escErr := r.AfterAttempt(ctx, workItem, dec.Placement, attemptRes)
		if r.autoRetryInRequest && escErr == nil && nextDec != nil &&
			(verdict.Action == modelroute.ActionRetrySameRung || verdict.Action == modelroute.ActionEscalate) {
			nextDec.Subject = dec.Subject
			nextDec.ManifestDecision = dec.ManifestDecision
			dec = *nextDec
			continue
		}
		if r.autoRetryInRequest && escErr != nil && !attemptRes.Succeeded && verdict.Action == modelroute.ActionStop && wv.Kind != "DENY" {
			r.writeStopHeaders(w, aspect, dec, verdict)
			writeErrCode(w, http.StatusServiceUnavailable, "escalation_bounds_exhausted", escErr.Error())
			return
		}
		r.writeStopHeaders(w, aspect, dec, verdict)
		writeJSON(w, http.StatusOK, SyscallResponse{Verdict: wv, Result: resEnv, TraceID: tc.TraceID})
		return
	}
	r.writeExhaustedHTTP(w, workItem, aspect, ErrPerAspectEscalationExhausted)
}

func (r *PerAspectRouter) executeKernelSyscall(ctx context.Context, srv *Server, tc *abi.ToolCall) (*ResultEnvelope, WireVerdict) {
	abRes, v := srv.k.Syscall(ctx, tc)
	wv := renderVerdict(v, resultMeta(abRes))
	var env *ResultEnvelope
	if abRes != nil {
		env = &ResultEnvelope{
			Status:  statusName(abRes.Status),
			Content: string(resolveBytes(ctx, abRes.Payload)),
			Meta:    abRes.Meta,
		}
		if env.Meta == nil {
			env.Meta = map[string]string{}
		}
	}
	return env, wv
}

func (r *PerAspectRouter) ensureItemLocked(itemKey string) *workItemRouteState {
	if r.items == nil {
		r.items = make(map[string]*workItemRouteState)
	}
	st, ok := r.items[itemKey]
	if !ok {
		st = &workItemRouteState{}
		r.items[itemKey] = st
	}
	return st
}

func (r *PerAspectRouter) markExhaustedLocked(st *workItemRouteState, verdict modelroute.EscalationVerdict) {
	if st == nil {
		return
	}
	st.exhausted = true
	st.exhaustedReason = verdict.Reason
	st.lastVerdict = verdict
}

func (r *PerAspectRouter) effectiveBoundsLocked(onBoxOnly bool) modelroute.EscalationBounds {
	b := r.bounds
	if onBoxOnly {
		b.Ceiling = modelroute.ZoneDevice
	}
	return b
}

func (r *PerAspectRouter) prepareSubjectLocked(in modelroute.Subject) (modelroute.Subject, modelroute.Decision) {
	subj := in
	labels := make(map[string]string, len(in.Labels)+1)
	for k, v := range in.Labels {
		labels[k] = v
	}
	subj.Labels = labels
	if subj.Aspect == "" {
		if subj.Tool != "" {
			subj.Aspect = modelroute.AspectToolCall
		} else {
			subj.Aspect = modelroute.AspectRequest
		}
	}
	var manifestDec modelroute.Decision
	if r.manifest != nil {
		manifestDec = r.manifest.Route(subj)
	}
	if _, hasExplicit := subj.Labels[modelroute.ClassLabel]; !hasExplicit {
		if manifestDec.Matched {
			if cls, ok := r.workClassForManifestPlanLocked(manifestDec.Plan.Primary()); ok {
				subj.Labels[modelroute.ClassLabel] = string(cls)
			}
		}
	}
	if _, hasExplicit := subj.Labels[modelroute.ClassLabel]; !hasExplicit && subj.Aspect != modelroute.AspectScout {
		switch subj.Complexity {
		case modelroute.ComplexityHigh:
			subj.Labels[modelroute.ClassLabel] = string(modelroute.ClassNormalImpl)
		case modelroute.ComplexityMedium:
			subj.Labels[modelroute.ClassLabel] = string(modelroute.ClassNormalImpl)
		default:
			subj.Labels[modelroute.ClassLabel] = string(r.defaultClass)
		}
	}
	return subj, manifestDec
}

func (r *PerAspectRouter) workClassForManifestPlanLocked(modelID string) (modelroute.WorkClass, bool) {
	for _, c := range r.candidates {
		if c.Model != modelID {
			continue
		}
		switch c.Capability {
		case modelroute.TierT0:
			return modelroute.ClassUltraHard, true
		case modelroute.TierT1:
			return modelroute.ClassNormalImpl, true
		case modelroute.TierT2:
			return modelroute.ClassRoutine, true
		}
	}
	return "", false
}

func (r *PerAspectRouter) filterCandidatesLocked(minZone, maxZone modelroute.PlacementZone, dec modelroute.Decision) []modelroute.Candidate {
	preferred := ""
	if dec.Matched {
		preferred = dec.Plan.Primary()
	}
	var front, rest []modelroute.Candidate
	for _, c := range r.candidates {
		t, err := r.roster.Resolve(c.Model)
		if err != nil {
			continue
		}
		z := t.Zone()
		if minZone.Valid() && z.Rank() < minZone.Rank() {
			continue
		}
		if maxZone.Valid() && z.Rank() > maxZone.Rank() {
			continue
		}
		if preferred != "" && c.Model == preferred {
			front = append(front, c)
		} else {
			rest = append(rest, c)
		}
	}
	return append(front, rest...)
}

func (r *PerAspectRouter) placeWithServingLocked(subj modelroute.Subject, cands []modelroute.Candidate, serving modelroute.ServingReport) (modelroute.Placement, modelroute.Classification, error) {
	if len(serving.Covers) == 0 && len(serving.Models) == 0 {
		return r.roster.PlaceSubject(subj, cands)
	}
	return r.roster.PlaceSubjectWithServing(subj, cands, serving)
}

func (r *PerAspectRouter) plannerForPlacement(p modelroute.Placement) (agent.Planner, string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if pl, ok := r.planners[p.Model]; ok && pl != nil {
		return pl, p.Target.UpstreamModel, nil
	}
	cacheKey := p.Target.Account + "\x00" + p.Target.BaseURL + "\x00" + p.Target.UpstreamModel
	if hp, ok := r.httpPlanners[cacheKey]; ok {
		return hp, p.Target.UpstreamModel, nil
	}
	provider := string(p.Target.Kind)
	switch p.Target.Kind {
	case modelroute.KindLocal, modelroute.KindFleet, modelroute.KindDeepSeek, modelroute.KindOpenRouter:
		provider = string(agent.ProviderOpenAI)
	}
	cred := ""
	if p.Target.CredEnv != "" {
		cred = os.Getenv(p.Target.CredEnv)
		if strings.TrimSpace(cred) == "" {
			return nil, "", fmt.Errorf("gateway: per-aspect route account %q credential env %q is empty", p.Target.Account, p.Target.CredEnv)
		}
	}
	hp, err := agent.NewProviderHTTPPlanner(provider, p.Target.BaseURL, p.Target.UpstreamModel, cred)
	if err != nil {
		return nil, "", fmt.Errorf("gateway: per-aspect route planner %q: %w", p.Target.Account, err)
	}
	if authScheme, ok := agent.ParseAnthropicAuthScheme(p.Target.AuthScheme); ok {
		hp.AnthropicAuthScheme = authScheme
	}
	r.httpPlanners[cacheKey] = hp
	return hp, p.Target.UpstreamModel, nil
}

func (r *PerAspectRouter) isLocalFleetModel(model string) bool {
	return r.localFleetModels[model]
}

func (r *PerAspectRouter) evalHTTP(req AspectRouteRequest, dec AspectRouteDecision, status int, hdr http.Header, body []byte) modelroute.AttemptResult {
	if r.evaluateHTTP != nil {
		return r.evaluateHTTP(req, dec, status, hdr, body)
	}
	return defaultHTTPAttemptResult(status, body)
}

func defaultHTTPAttemptResult(status int, body []byte) modelroute.AttemptResult {
	switch {
	case status == http.StatusForbidden:
		return modelroute.AttemptResult{Fail: modelroute.FailRefused}
	case status == http.StatusBadRequest:
		return modelroute.AttemptResult{Fail: modelroute.FailWorkItem}
	case status == http.StatusUnprocessableEntity:
		return modelroute.AttemptResult{Fail: modelroute.FailUnderpowered}
	case status >= 500 || status == http.StatusTooManyRequests || status == http.StatusRequestTimeout:
		return modelroute.AttemptResult{Fail: modelroute.FailTransport}
	case status >= 200 && status < 300:
		if strings.Contains(string(body), `"status":"ERROR"`) {
			return modelroute.AttemptResult{Fail: modelroute.FailUnderpowered}
		}
		return modelroute.AttemptResult{Succeeded: true, Verify: modelroute.VerifyWitness}
	default:
		return modelroute.AttemptResult{Fail: modelroute.FailUnclassified}
	}
}

func defaultCompletionAttemptResult(comp *agent.Completion, err error) modelroute.AttemptResult {
	if err != nil {
		if IsHaltException(err) {
			return modelroute.AttemptResult{Fail: modelroute.FailRefused}
		}
		return modelroute.AttemptResult{Fail: modelroute.FailTransport}
	}
	if comp == nil || (strings.TrimSpace(comp.Message.Content) == "" && len(comp.Message.ToolCalls) == 0) {
		return modelroute.AttemptResult{Fail: modelroute.FailUnderpowered}
	}
	return modelroute.AttemptResult{Succeeded: true, Verify: modelroute.VerifyWitness}
}

func (r *PerAspectRouter) buildHTTPSubjectRequest(req *http.Request, aspect modelroute.Aspect, workItem string, messages []agent.Message, tools []agent.ToolDef) AspectRouteRequest {
	labels := map[string]string{}
	if p := principalFromContext(req.Context()); p != "" {
		labels["tenant"] = p
	} else if p := strings.TrimSpace(req.Header.Get("X-Fak-Principal")); p != "" {
		labels["tenant"] = p
	}
	if sens := strings.TrimSpace(req.Header.Get(HeaderFakSensitivity)); sens != "" {
		labels["sensitivity"] = sens
	}
	if wc := strings.TrimSpace(req.Header.Get(HeaderFakWorkClass)); wc != "" {
		labels[modelroute.ClassLabel] = wc
	}
	toolName := strings.TrimSpace(req.Header.Get(HeaderFakTool))
	if toolName == "" && len(tools) == 1 {
		toolName = tools[0].Function.Name
	}
	return AspectRouteRequest{
		WorkItemID: workItem,
		OnBoxOnly:  isSensitiveRoutingLabels(labels),
		Subject: modelroute.Subject{
			Aspect:       aspect,
			Tool:         toolName,
			PromptTokens: estimateMessageContentTokens(messages),
			Complexity:   parseComplexityHeader(req.Header.Get(HeaderFakComplexity)),
			Labels:       labels,
		},
	}
}

func (r *PerAspectRouter) writeExhaustedHTTP(w http.ResponseWriter, workItem string, aspect modelroute.Aspect, err error) {
	if st, ok := r.State(workItem); ok {
		w.Header().Set(HeaderFakRouteAspect, string(aspect))
		w.Header().Set(HeaderFakEscalationAct, string(modelroute.ActionStop))
		if st.ExhaustedReason != "" {
			w.Header().Set(HeaderFakEscalationWhy, st.ExhaustedReason)
		}
		w.Header().Set(HeaderFakPriorEscalation, strconv.Itoa(st.PriorEscalations))
	}
	writeErrCode(w, http.StatusServiceUnavailable, "escalation_bounds_exhausted", err.Error())
}

func (r *PerAspectRouter) writeStopHeaders(w http.ResponseWriter, aspect modelroute.Aspect, dec AspectRouteDecision, verdict modelroute.EscalationVerdict) {
	h := w.Header()
	h.Set(HeaderFakRouteAspect, string(aspect))
	h.Set(HeaderFakRouteModel, dec.Placement.Model)
	h.Set(HeaderFakRouteZone, string(dec.Placement.Zone))
	h.Set(HeaderFakRouteEscalated, boolLabel(dec.Escalated))
	h.Set(HeaderFakEscalationAct, string(verdict.Action))
	h.Set(HeaderFakEscalationWhy, verdict.Reason)
	h.Set(HeaderFakPriorEscalation, strconv.Itoa(dec.PriorEscalations))
}

func isSensitiveRoutingLabels(labels map[string]string) bool {
	if len(labels) == 0 {
		return false
	}
	s := strings.TrimSpace(strings.ToLower(labels["sensitivity"]))
	if s == "" {
		s = strings.TrimSpace(strings.ToLower(labels["data_sensitivity"]))
	}
	return s != "" && s != "public" && s != "none"
}

func aspectFromHTTPRequest(req *http.Request, chat ChatRequest) modelroute.Aspect {
	if raw := strings.TrimSpace(req.Header.Get(HeaderFakAspect)); raw != "" {
		return modelroute.Aspect(strings.ToLower(raw))
	}
	if len(chat.Tools) > 0 {
		return modelroute.AspectToolCall
	}
	for _, m := range chat.Messages {
		if m.Role == agent.RoleTool || len(m.ToolCalls) > 0 {
			return modelroute.AspectToolCall
		}
	}
	return modelroute.AspectRequest
}

func aspectFromHeaderOrDefault(req *http.Request, def modelroute.Aspect) modelroute.Aspect {
	if raw := strings.TrimSpace(req.Header.Get(HeaderFakAspect)); raw != "" {
		return modelroute.Aspect(strings.ToLower(raw))
	}
	return def
}

func workItemFromHTTPRequest(req *http.Request, fallback string) string {
	for _, h := range []string{HeaderFakWorkItem, "X-Session-ID", "X-Trace-Id"} {
		if v := strings.TrimSpace(req.Header.Get(h)); v != "" {
			return v
		}
	}
	return strings.TrimSpace(fallback)
}

func parseComplexityHeader(raw string) modelroute.Complexity {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case string(modelroute.ComplexityLow):
		return modelroute.ComplexityLow
	case string(modelroute.ComplexityMedium):
		return modelroute.ComplexityMedium
	case string(modelroute.ComplexityHigh):
		return modelroute.ComplexityHigh
	default:
		return modelroute.ComplexityAny
	}
}

func rewriteJSONModel(raw []byte, model string) []byte {
	if model == "" {
		return raw
	}
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil || payload == nil {
		return raw
	}
	payload["model"] = model
	out, err := json.Marshal(payload)
	if err != nil {
		return raw
	}
	return out
}

func copyResponseHeaders(dst, src http.Header) {
	for k, vals := range src {
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}
