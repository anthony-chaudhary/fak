package gateway

import (
	"net/http"
	"strings"
)

const authScopeHeader = "X-Fak-Auth-Scope"

const (
	authScopeRead  = "read"
	authScopeWrite = "write"
)

const (
	scopeRouteClassObservation         = "observation"
	scopeRouteClassObservationRequests = "observation_requests"
	scopeRouteClassAdmin               = "admin"
	scopeRouteClassOther               = "other"
)

// authScopeClaim is one parsed X-Fak-Auth-Scope header value.
type authScopeClaim struct {
	scope    string
	declared bool
}

// authScopeVerdict is the scope/verb/route-class matrix outcome for one request.
type authScopeVerdict struct {
	allowed    bool
	scope      string
	routeClass string
}

func parseAuthScope(r *http.Request) authScopeClaim {
	raw := strings.TrimSpace(r.Header.Get(authScopeHeader))
	if raw == "" {
		return authScopeClaim{}
	}
	if strings.EqualFold(raw, authScopeWrite) {
		return authScopeClaim{scope: authScopeWrite, declared: true}
	}
	return authScopeClaim{scope: authScopeRead, declared: true}
}

func scopeRouteClass(path string) string {
	switch {
	case strings.HasPrefix(path, "/v1/admin"):
		return scopeRouteClassAdmin
	case path == "/v1/fak/observation":
		return scopeRouteClassObservation
	case path == "/v1/fak/observation/requests":
		return scopeRouteClassObservationRequests
	default:
		return scopeRouteClassOther
	}
}

func evaluateAuthScope(scope, method, path string) authScopeVerdict {
	routeClass := scopeRouteClass(path)
	if routeClass == scopeRouteClassAdmin && scope != authScopeWrite {
		return authScopeVerdict{scope: scope, routeClass: routeClass}
	}
	if scope == authScopeWrite || method == http.MethodGet || method == http.MethodHead {
		return authScopeVerdict{allowed: true}
	}
	return authScopeVerdict{scope: scope, routeClass: routeClass}
}

func writeScopeForbidden(w http.ResponseWriter, scope, method string) {
	writeJSON(w, http.StatusForbidden, map[string]string{
		"error":  "scope_forbidden",
		"scope":  scope,
		"method": method,
	})
}

func (s *Server) enforceAuthScope(w http.ResponseWriter, r *http.Request) bool {
	claim := parseAuthScope(r)
	if !claim.declared {
		return true
	}
	verdict := evaluateAuthScope(claim.scope, r.Method, r.URL.Path)
	if verdict.allowed {
		return true
	}
	s.metrics.observeScopeRefusal(verdict.scope, verdict.routeClass)
	writeScopeForbidden(w, verdict.scope, r.Method)
	return false
}
