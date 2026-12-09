package gateway

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/binstamp"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/sessionctl"
)

type codexServiceTier struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description"`
}

func codexServiceTierCatalog(rows []map[string]string) []codexServiceTier {
	catalog := make([]codexServiceTier, 0, len(rows))
	for _, row := range rows {
		mode := strings.TrimSpace(row["mode"])
		id := strings.TrimSpace(row["wire_value"])
		if id == "" {
			id = mode
		}
		name := strings.ReplaceAll(mode, "_", " ")
		if name == "" {
			name = id
		}
		if name != "" {
			name = strings.ToUpper(name[:1]) + name[1:]
		}
		catalog = append(catalog, codexServiceTier{
			ID:          id,
			Name:        name,
			Description: name + " service tier",
		})
	}
	return catalog
}

func modelCatalogRow(id, owner string, contextWindow int, kvDtype string) map[string]any {
	row := map[string]any{"id": id, "object": "model", "owned_by": owner}
	if contextWindow > 0 {
		row["context_length"] = contextWindow
		row["context_window"] = contextWindow
	}
	if kv := strings.TrimSpace(kvDtype); kv != "" {
		row["kv_dtype"] = kv
	}
	return row
}

func (s *Server) catalogContextWindow(model string, planner agent.Planner) int {
	if w := inKernelContextWindow(planner); w > 0 {
		return w
	}
	if snap, ok := s.serveStatusSnapshot(); ok && snap.MaxCtx > 0 {
		return snap.MaxCtx
	}
	return s.upstreamWindowFor(model)
}

func (s *Server) catalogKVDtype() string {
	if snap, ok := s.serveStatusSnapshot(); ok {
		return strings.TrimSpace(snap.KVDtype)
	}
	return ""
}

type contextWindowPlanner interface {
	ContextWindow() int
}

func inKernelContextWindow(planner agent.Planner) int {
	p, ok := planner.(contextWindowPlanner)
	if !ok || p == nil {
		return 0
	}
	return p.ContextWindow()
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	data := []map[string]any{modelCatalogRow(s.model, "fak", s.catalogContextWindow(s.model, s.planner), s.catalogKVDtype())}
	if d, ok := s.planner.(*DualPlanner); ok {
		data = append(data, modelCatalogRow(d.LocalModelID(), "fak", inKernelContextWindow(d.Local()), ""))
	}
	if s.roster != nil {
		seen := make(map[string]struct{}, len(data)+len(s.roster.Bindings))
		for _, item := range data {
			seen[item["id"].(string)] = struct{}{}
		}
		for _, binding := range s.roster.Bindings {
			id := strings.TrimSpace(binding.Model)
			if id == "" {
				continue
			}
			if _, ok := seen[id]; ok {
				continue
			}
			seen[id] = struct{}{}
			data = append(data, modelCatalogRow(id, "fak-route-accounts", s.rosterAdvertisedWindow(id), ""))
		}
		sort.Slice(data, func(i, j int) bool {
			return data[i]["id"].(string) < data[j]["id"].(string)
		})
	}
	tiers, tierRows := []string{}, []map[string]string{}
	if contract, ok := modelroute.LookupProviderContract("openai"); ok {
		tiers, tierRows = modelroute.SupportedServiceTierMetadata(contract)
	}
	tierCatalog := codexServiceTierCatalog(tierRows)
	codexModels := make([]map[string]any, 0, len(data))
	for _, row := range data {
		id := strings.TrimSpace(fmt.Sprint(row["id"]))
		if id == "" {
			continue
		}
		catalogRow := map[string]any{
			"slug":                    id,
			"display_name":            id,
			"description":             "fak gateway model",
			"base_instructions":       "",
			"default_reasoning_level": "medium",
			"supported_reasoning_levels": []map[string]string{
				{"effort": "low", "description": "Light reasoning"},
				{"effort": "medium", "description": "Default reasoning"},
				{"effort": "high", "description": "Deep reasoning"},
			},
			"shell_type":                       "shell_command",
			"visibility":                       "list",
			"supported_in_api":                 true,
			"supports_reasoning_summaries":     false,
			"support_verbosity":                false,
			"default_reasoning_summary":        "none",
			"default_verbosity":                "low",
			"apply_patch_tool_type":            "freeform",
			"web_search_tool_type":             "text_and_image",
			"truncation_policy":                map[string]any{"mode": "tokens", "limit": 10000},
			"supports_parallel_tool_calls":     true,
			"supports_image_detail_original":   false,
			"comp_hash":                        "fak",
			"effective_context_window_percent": 95,
			"experimental_supported_tools":     []string{},
			"input_modalities":                 []string{"text"},
			"supports_search_tool":             false,
			"use_responses_lite":               false,
			"priority":                         0,
			"additional_speed_tiers":           tiers,
			"service_tiers":                    tierCatalog,
			"availability_nux":                 nil,
		}
		if contextWindow, ok := row["context_length"].(int); ok && contextWindow > 0 {
			catalogRow["context_window"] = contextWindow
			catalogRow["max_context_window"] = contextWindow
		}
		codexModels = append(codexModels, catalogRow)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
		"models": codexModels,
	})
}

func (s *Server) ownsSessionLoop() bool {
	return s.native
}

func (s *Server) handleFakSessionGET(w http.ResponseWriter, r *http.Request, traceID, verb string) {
	if verb == "subscribe" {
		s.handleFakSessionSubscribe(w, r, traceID)
		return
	}
	if s.handleSessionViewVerb(w, r, traceID, verb) ||
		s.handleSessionTokensVerb(w, r, traceID, verb) ||
		s.handleFakSessionClient(w, r, traceID, verb) {
		return
	}
	if verb != "" {
		writeErr(w, http.StatusMethodNotAllowed, "use GET /v1/fak/session/{trace_id}")
		return
	}
	if s.observeSession == nil {
		if s.table != nil {
			writeJSON(w, http.StatusOK, s.enrichSessionState(toGatewaySessionState(s.table.Get(traceID))))
			return
		}
		if s.activity != nil && s.activity.hasObserved(traceID) {
			writeJSON(w, http.StatusOK, s.enrichSessionState(SessionState{TraceID: traceID, Run: "running"}))
			return
		}
		writeErr(w, http.StatusNotFound, "session observe is not configured")
		return
	}
	writeJSON(w, http.StatusOK, s.enrichSessionState(s.observeSession(r.Context(), traceID)))
}

func (s *Server) handleFakSessionSteer(w http.ResponseWriter, r *http.Request, traceID, verb string, principal Principal) {
	if s.steerSession == nil {
		writeErr(w, http.StatusNotFound, "session steer is not configured")
		return
	}
	var sr SteerRequest
	if !decodeRequestBody(w, r, &sr) {
		return
	}
	if strings.TrimSpace(sr.Text) == "" {
		writeErr(w, http.StatusBadRequest, "steer text is required")
		return
	}
	class, classOK := sr.steerClass()
	if !classOK {
		writeErr(w, http.StatusBadRequest, "steer class must be one of now|next|later")
		return
	}
	querying := sr.querying()
	if !s.ownsSessionLoop() {
		writeErrCode(w, http.StatusConflict, "steer_no_owned_loop",
			"STEER_NO_OWNED_LOOP: this serve process forwards proxy turns and owns no agent loop to "+
				"drain the steer; a steer is applied only by a native owned loop (start the gateway with "+
				"--native, which runs agent.RunArm and drains the steer bus each turn), or hand the input "+
				"to the harness that owns this session's turn loop")
		return
	}
	if reason, held := screenSteerText(sr.Text); held {
		writeErrCode(w, http.StatusUnprocessableEntity, "steer_quarantined",
			"STEER_QUARANTINED: the append tripped the context screen ("+reason+
				"); it is held as a quarantine stub and never reaches the loop")
		return
	}
	s.journalControlPrincipal(ControlPlaneEvent{TraceID: traceID, Verb: verb, Principal: principal})
	if err := s.steerSession(r.Context(), traceID, stampedSteerPrincipal(principal, sr.Principal), sr.Text); err != nil {
		writeErr(w, http.StatusUnprocessableEntity, "steer refused: "+err.Error())
		return
	}
	s.logf("gateway: session %s steer accepted (class=%s querying=%v, %d bytes)", traceID, class, querying, len(sr.Text))
	writeJSON(w, http.StatusAccepted, map[string]any{
		"trace_id": traceID,
		"steered":  true,
		"class":    class.String(),
		"querying": querying,
	})
}

func (s *Server) handleFakSessionRedirect(w http.ResponseWriter, r *http.Request, traceID, verb string, principal Principal) {
	var req RedirectRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	op := sessionctl.Redirect{
		ObjectiveID: req.ObjectiveID,
		Goal:        req.Goal,
		Witness:     req.Witness,
	}
	if ref := op.Validate(); ref != nil {
		writeErrCode(w, http.StatusBadRequest, string(ref.Reason), ref.Error())
		return
	}
	if s.redirectSession != nil {
		if err := s.redirectSession(r.Context(), traceID, req); err != nil {
			var ref *sessionctl.RedirectRefusal
			if errors.As(err, &ref) {
				status := http.StatusUnprocessableEntity
				switch ref.Reason {
				case sessionctl.RedirectMalformed:
					status = http.StatusBadRequest
				case sessionctl.RedirectNoRedirectableState:
					status = http.StatusConflict
				}
				writeErrCode(w, status, string(ref.Reason), ref.Error())
				return
			}
			writeErr(w, http.StatusUnprocessableEntity, "redirect refused: "+err.Error())
			return
		}
		s.journalControlPrincipal(ControlPlaneEvent{TraceID: traceID, Verb: verb, Principal: principal})
		s.logf("gateway: session %s redirect accepted", traceID)
		writeJSON(w, http.StatusAccepted, sessionctl.RedirectReceipt{
			TraceID:     traceID,
			Redirected:  true,
			Pending:     sessionctl.RedirectPendingLen(traceID),
			ObjectiveID: strings.TrimSpace(req.ObjectiveID),
			Goal:        strings.TrimSpace(req.Goal),
			Witness:     strings.TrimSpace(req.Witness),
		})
		return
	}
	receipt, ref := sessionctl.SubmitRedirect(traceID, op)
	if ref != nil {
		status := http.StatusUnprocessableEntity
		switch ref.Reason {
		case sessionctl.RedirectMalformed:
			status = http.StatusBadRequest
		case sessionctl.RedirectNoRedirectableState:
			status = http.StatusConflict
		}
		writeErrCode(w, status, string(ref.Reason), ref.Error())
		return
	}
	s.journalControlPrincipal(ControlPlaneEvent{TraceID: traceID, Verb: verb, Principal: principal})
	s.logf("gateway: session %s redirect accepted (pending=%d)", traceID, receipt.Pending)
	writeJSON(w, http.StatusAccepted, receipt)
}

func (s *Server) handleFakSessionAddConstraint(w http.ResponseWriter, r *http.Request, traceID, verb string, principal Principal) {
	var req AddConstraintRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	op := sessionctl.Constraint{
		Kind:   sessionctl.ConstraintKind(strings.TrimSpace(req.Kind)),
		Tool:   req.Tool,
		Rule:   req.Rule,
		Lane:   req.Lane,
		Reason: req.Reason,
	}
	if ref := op.Validate(); ref != nil {
		writeErrCode(w, http.StatusBadRequest, string(ref.Reason), ref.Error())
		return
	}
	if s.addConstraintSession != nil {
		if err := s.addConstraintSession(r.Context(), traceID, req); err != nil {
			var ref *sessionctl.ConstraintRefusal
			if errors.As(err, &ref) {
				status := http.StatusUnprocessableEntity
				switch ref.Reason {
				case sessionctl.ConstraintMalformed:
					status = http.StatusBadRequest
				case sessionctl.ConstraintWidens:
					status = http.StatusConflict
				}
				writeErrCode(w, status, string(ref.Reason), ref.Error())
				return
			}
			writeErr(w, http.StatusUnprocessableEntity, "add-constraint refused: "+err.Error())
			return
		}
		s.journalControlPrincipal(ControlPlaneEvent{TraceID: traceID, Verb: verb, Principal: principal})
		s.logf("gateway: session %s add-constraint accepted (%s)", traceID, op.Kind)
		writeJSON(w, http.StatusAccepted, sessionctl.ConstraintReceipt{
			TraceID:     traceID,
			Constrained: true,
			Pending:     sessionctl.ConstraintPendingLen(traceID),
			Kind:        op.Kind,
			Tool:        strings.TrimSpace(op.Tool),
			Rule:        strings.TrimSpace(op.Rule),
			Lane:        strings.TrimSpace(op.Lane),
			Reason:      strings.TrimSpace(op.Reason),
		})
		return
	}
	receipt, ref := sessionctl.SubmitConstraint(traceID, op)
	if ref != nil {
		status := http.StatusUnprocessableEntity
		switch ref.Reason {
		case sessionctl.ConstraintMalformed:
			status = http.StatusBadRequest
		case sessionctl.ConstraintWidens:
			status = http.StatusConflict
		}
		writeErrCode(w, status, string(ref.Reason), ref.Error())
		return
	}
	s.journalControlPrincipal(ControlPlaneEvent{TraceID: traceID, Verb: verb, Principal: principal})
	s.logf("gateway: session %s add-constraint accepted (%s, pending=%d)", traceID, receipt.Kind, receipt.Pending)
	writeJSON(w, http.StatusAccepted, receipt)
}

func (s *Server) handleFakSessionControl(w http.ResponseWriter, r *http.Request, traceID, verb string, principal Principal) {
	if s.controlSession == nil && s.table == nil {
		writeErr(w, http.StatusNotFound, "session control is not configured")
		return
	}
	var req SessionControlRequest
	if r.Body != nil {
		if err := decodeJSON(w, r, &req); err != nil && !errors.Is(err, io.EOF) {
			writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
			return
		}
	}

	var runStr string
	switch verb {
	case "pause":
		runStr = "paused"
	case "resume":
		runStr = "running"
	case "throttle":
		runStr = "throttled"
	case "stop":
		runStr = "stopped"
	}

	if s.controlSession != nil {
		st, ok, err := s.controlSession(r.Context(), traceID, verb, req)
		if err != nil && runStr != "" {
			reqCopy := req
			reqCopy.Run = runStr
			st, ok, err = s.controlSession(r.Context(), traceID, "run", reqCopy)
		}
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		if !ok {
			writeErr(w, http.StatusConflict, "session control refused (terminal or stale rev)")
			return
		}
		s.journalControlPrincipal(ControlPlaneEvent{TraceID: traceID, Verb: verb, Principal: principal})
		s.logf("gateway: session %s %s -> rev %d (%s)", traceID, verb, st.Rev, st.Run)
		writeJSON(w, http.StatusOK, st)
		return
	}

	if s.table != nil {
		if runStr == "" && verb == "run" {
			runStr = req.Run
		}
		if runStr == "" {
			writeErr(w, http.StatusBadRequest, fmt.Sprintf("unknown verb %q", verb))
			return
		}
		run, parsed := session.ParseRunState(runStr)
		if !parsed {
			writeErr(w, http.StatusBadRequest, fmt.Sprintf("unknown run-state %q", runStr))
			return
		}
		var st session.State
		var ok bool
		if req.IfRev > 0 {
			cur := s.table.Get(traceID)
			cur.Run = run
			if run == session.Running {
				cur.Reason = ""
			} else {
				cur.Reason = req.Reason
			}
			st, ok = s.table.CompareAndSet(traceID, req.IfRev, cur)
		} else {
			st, ok = s.table.Transition(traceID, run, req.Reason)
		}
		if !ok {
			writeErr(w, http.StatusConflict, "session control refused (terminal or stale rev)")
			return
		}
		s.journalControlPrincipal(ControlPlaneEvent{TraceID: traceID, Verb: verb, Principal: principal})
		gwSt := toGatewaySessionState(st)
		s.logf("gateway: session %s %s -> rev %d (%s)", traceID, verb, gwSt.Rev, gwSt.Run)
		writeJSON(w, http.StatusOK, gwSt)
	}
}

func (s *Server) handleFakSession(w http.ResponseWriter, r *http.Request) {
	traceID, verb, ok := requirePathIDVerb(w, r, "/v1/fak/session/", "trace_id is required")
	if !ok {
		return
	}
	if s.foreignTraceRefused(r, traceID) {
		writeErr(w, http.StatusNotFound, "session not found")
		return
	}

	switch r.Method {
	case http.MethodGet:
		s.handleFakSessionGET(w, r, traceID, verb)
	case http.MethodPost:
		if verb == "" {
			writeErr(w, http.StatusBadRequest, "control verb is required: POST /v1/fak/session/{trace_id}/{run|pause|resume|throttle|stop|budget|pace|priority|wall|throughput}")
			return
		}
		principal := kernelPrincipal(r)
		if controlVerbConsumesAuthority(verb) && !principal.IsHuman() {
			s.journalControlPrincipal(ControlPlaneEvent{
				TraceID:   traceID,
				Verb:      verb,
				Principal: principal,
				Refused:   true,
				Reason:    ReasonPrincipalNotHuman,
			})
			writeErrCode(w, http.StatusForbidden, "principal_not_human",
				ReasonPrincipalNotHuman+": the "+verb+" verb consumes user authority and arrived under the "+
					string(principal)+" principal; a relayed message, a webhook delivery, or a scheduled task "+
					"cannot spend the operator's authority — re-issue it from the human control wire")
			return
		}
		if s.handleTeleportVerb(w, r, traceID, verb) ||
			s.handleSessionCheckpointVerb(w, r, traceID, verb) ||
			s.handleSessionViewVerb(w, r, traceID, verb) ||
			s.handleSessionTokensVerb(w, r, traceID, verb) ||
			s.handleFakSessionClient(w, r, traceID, verb) {
			return
		}
		if verb == "steer" {
			s.handleFakSessionSteer(w, r, traceID, verb, principal)
			return
		}
		if verb == "redirect" {
			s.handleFakSessionRedirect(w, r, traceID, verb, principal)
			return
		}
		if verb == "add-constraint" {
			s.handleFakSessionAddConstraint(w, r, traceID, verb, principal)
			return
		}
		s.handleFakSessionControl(w, r, traceID, verb, principal)
	default:
		writeErr(w, http.StatusMethodNotAllowed, "use GET or POST")
	}
}

func (s *Server) probeDeepHealth(ctx context.Context, health map[string]any) {
	probe, ok := s.planner.(interface {
		ProbeReachability(context.Context) (int, error)
	})
	if !ok {
		health["provider_reachability"] = map[string]any{"evaluated": false, "reason": "planner has no external provider hop"}
		return
	}
	status, err := probe.ProbeReachability(ctx)
	reach := map[string]any{"evaluated": true, "status": status}
	if err != nil {
		health["ok"] = false
		reach["ok"] = false
		reach["error"] = err.Error()
	} else {
		reach["ok"] = true
	}
	health["provider_reachability"] = reach
}

func (s *Server) appendWarmupHealth(health map[string]any) {
	if reason, msg, failed := s.warmup.failure(); failed {
		health["ok"] = false
		health["warmup_failed"] = true
		failure := map[string]any{"reason": reason}
		if msg != "" {
			failure["message"] = msg
		}
		if site, ok := s.warmup.failureSite(); ok {
			failure["forward_site"] = site
		}
		health["warmup_failure"] = failure
	} else if s.warmup.pending() {
		health["ok"] = false
		health["warmup_pending"] = true
	} else if ttr, ok := s.warmup.ready(); ok {
		health["time_to_ready_ms"] = ttr.Milliseconds()
	}

	if blocked, status, reason := s.agentWarm.admit(); blocked {
		health["ok"] = false
		aw := map[string]any{"status": status, "pending": true}
		if reason != "" {
			aw["reason"] = reason
		}
		if _, _, receipt, _ := s.agentWarm.snapshot(); receipt != nil {
			aw["identity"] = receipt.Identity
			aw["restored_tokens"] = receipt.RestoredTokens
			aw["requested_tokens"] = receipt.RequestedTokens
		}
		health["agent_warm"] = aw
	} else if status, reason, receipt, configured := s.agentWarm.snapshot(); configured {
		aw := map[string]any{"status": status}
		if reason != "" {
			aw["reason"] = reason
		}
		if receipt != nil {
			aw["identity"] = receipt.Identity
			aw["restored_tokens"] = receipt.RestoredTokens
			aw["requested_tokens"] = receipt.RequestedTokens
			aw["source_tier"] = string(receipt.SourceTier)
			aw["prefilled_tokens"] = receipt.PrefilledTokens
			if receipt.Disk != nil {
				aw["disk"] = receipt.Disk
			}
		}
		health["agent_warm"] = aw
	}
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	planner := plannerKind(s.planner)
	health := map[string]any{
		"ok":      true,
		"engine":  s.engineID,
		"model":   s.model,
		"planner": planner,
		"axes": map[string]any{
			"engine":  "dispatch-capability (abi engine fak_syscall dispatches to; not a serving mode)",
			"planner": "serving-mode (the /v1/chat/completions backend that answers /v1/*)",
		},
		"serving": servingModeVerdict(planner),
	}
	if commit := strings.TrimSpace(binstamp.Self().Revision); commit != "" {
		health["engine_commit"] = commit
	}
	if r.URL.Query().Get("deep") == "1" {
		s.probeDeepHealth(r.Context(), health)
	}
	if len(s.nativeCodeCatalog) > 0 {
		tools := make([]string, 0, len(s.nativeCodeCatalog))
		for _, def := range s.nativeCodeCatalog {
			tools = append(tools, def.Function.Name)
		}
		health["native_code_workspace"] = map[string]any{"armed": true, "tools": tools}
	}
	if s.inKernelModelButChatIsMock {
		health["in_kernel_model_but_chat_is_mock"] = true
	}
	if ep := s.executionPolicy.Load(); ep != nil {
		health["execution_policy"] = ep
	}
	if fusions := computeFusionsHealth(); fusions != nil {
		health["compute_fusions"] = fusions
	}
	if kind, sample, bad := s.startupDecode.degenerate(); bad {
		health["ok"] = false
		health["degenerate_decode"] = map[string]any{
			"kind":   kind,
			"sample": sample,
		}
	}
	s.appendWarmupHealth(health)
	if route, msg, age, failed := s.servedFailure.recent(time.Now()); failed {
		health["ok"] = false
		health["recent_served_failure"] = map[string]any{
			"route":          route,
			"error":          msg,
			"age_seconds":    int(age / time.Second),
			"window_seconds": int(servedFailureWindow / time.Second),
		}
	}
	if sat := s.sessionSaturationNow(r.Context()); sat.Bounded {
		health["session_saturation"] = sat
	}
	if rep, ok := s.planner.(agent.WeightResidencyReporter); ok {
		if wr, ok := rep.WeightResidency(); ok {
			health["resident_weights"] = wr
		}
	}
	if rep, ok := s.planner.(agent.PagedPrefixReporter); ok {
		if pp, ok := rep.PagedPrefixTelemetry(); ok {
			health["paged_prefix"] = pp
		}
	}
	if !healthOK(health) {
		w.Header().Set("Retry-After", "1")
		writeJSON(w, http.StatusServiceUnavailable, health)
		return
	}
	writeJSON(w, http.StatusOK, health)
}

func servingModeVerdict(planner string) map[string]any {
	switch planner {
	case "proxy", "replica", "inkernel", "dual":
		return map[string]any{"real_model_output": true, "source": "planner", "mode": planner}
	case "mock":
		return map[string]any{"real_model_output": false, "source": "planner", "mode": planner, "reason": "scripted offline mock — not model output"}
	default:
		return map[string]any{"real_model_output": false, "source": "planner", "mode": planner, "reason": "unrecognized planner — refusing to report real"}
	}
}

func healthOK(health map[string]any) bool {
	ok, isBool := health["ok"].(bool)
	return isBool && ok
}
