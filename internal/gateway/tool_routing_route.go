package gateway

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/modelroute"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

func (s *Server) routeDecision(tool string, readOnly bool, meta map[string]string) (modelroute.Decision, bool) {
	if s.route == nil {
		return modelroute.Decision{}, false
	}
	return s.route.Route(modelroute.Subject{
		Aspect: modelroute.AspectToolCall,
		Tool:   tool,
		Labels: routeLabels(readOnly, meta),
	}), true
}

func (s *Server) routeEngineWithContext(ctx context.Context, tool string, readOnly bool, meta map[string]string) (string, error) {
	began := time.Now()
	d, ok := s.routeDecision(tool, readOnly, meta)
	if !ok {
		return "", nil
	}
	s.metrics.observeRouteDecision(s.routeManifestVersion(), d, time.Since(began))
	if d.Plan.IsEnsemble() {
		FeatureActivationTrackerFromContext(ctx).RecordActivation(FeatureRouteManifest, FeatureOutcomeUsed)
		return "", nil
	}
	route, err := s.resolveRoute(d.Plan.Primary(), meta[vdso.MetaPrincipal])
	if err == nil && d.Plan.Primary() != "" {
		FeatureActivationTrackerFromContext(ctx).RecordActivation(FeatureRouteManifest, FeatureOutcomeUsed)
	}
	return route, err
}

func (s *Server) resolveRoute(modelID, principal string) (string, error) {
	if s.roster == nil || modelID == "" {
		return modelID, nil
	}
	t, err := s.roster.Resolve(modelID)
	if err != nil {
		return "", fmt.Errorf("gateway: route accounts: %w (fix the roster binding for %q or set a default account; no silent fallback)", err, modelID)
	}
	if !t.Admits(principal) {
		who := principal
		if strings.TrimSpace(who) == "" {
			who = "<unattributed>"
		}
		return "", fmt.Errorf("gateway: route accounts: principal %s is not admitted to account %q (routed model %q): that account's principals allowlist scopes it to another tenant (#5332) — add this principal to the account, or bind its key to an account it is provisioned for", who, t.Account, modelID)
	}
	return t.EngineRoute(), nil
}

func (s *Server) routeAccount(tool string, readOnly bool, meta map[string]string) (modelroute.Target, bool) {
	if s.roster == nil {
		return modelroute.Target{}, false
	}
	d, ok := s.routeDecision(tool, readOnly, meta)
	if !ok || d.Plan.IsEnsemble() {
		return modelroute.Target{}, false
	}
	prim := d.Plan.Primary()
	if prim == "" {
		return modelroute.Target{}, false
	}
	t, err := s.roster.Resolve(prim)
	if err != nil {
		return modelroute.Target{}, false
	}
	return t, true
}

func (s *Server) recordRouteAccount(env *ResultEnvelope, tool string, readOnly bool, meta map[string]string) {
	if env == nil {
		return
	}
	t, ok := s.routeAccount(tool, readOnly, meta)
	if !ok {
		return
	}
	if env.Meta == nil {
		env.Meta = map[string]string{}
	}
	env.Meta["route_account"] = t.Account
	env.Meta["route_kind"] = string(t.Kind)
	env.Meta["route_upstream"] = t.UpstreamModel
	env.Meta["route_engine"] = t.EngineRoute()
	if t.CredEnv != "" {
		env.Meta["route_cred_env"] = t.CredEnv // the env-var NAME, never its value
	}
}

func (s *Server) routeManifestVersion() string {
	if s.route != nil {
		if mf := s.route.Manifest(); mf != nil && mf.Version != "" {
			return mf.Version
		}
	}
	return modelroute.Version
}

func (s *Server) ensemblePlan(tool string, readOnly bool, meta map[string]string) (modelroute.Plan, bool) {
	d, ok := s.routeDecision(tool, readOnly, meta)
	if !ok || !d.Plan.IsEnsemble() {
		return modelroute.Plan{}, false
	}
	return d.Plan, true
}

func routeLabels(readOnly bool, meta map[string]string) map[string]string {
	labels := map[string]string{"read_only": boolLabel(readOnly)}
	if meta != nil {
		sens := meta["sensitivity"]
		if sens == "" {
			sens = meta["data_sensitivity"]
		}
		if sens != "" {
			labels["sensitivity"] = sens
		}
		if p := meta[vdso.MetaPrincipal]; p != "" {
			labels["tenant"] = p
		}
	}
	return labels
}

func boolLabel(b bool) string {
	if b {
		return "true"
	}
	return "false"
}
