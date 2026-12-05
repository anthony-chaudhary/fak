package gateway

import (
	"crypto/sha256"
	"crypto/subtle"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/gatewayauth"
)

func (s *Server) withAuth(next http.Handler) http.Handler {
	want := sha256.Sum256([]byte(s.requireKey))
	wantRead := sha256.Sum256([]byte(s.readBearer))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !s.enforceAuthScope(w, r) {
			return
		}
		if requiresRequestOutcomeAuth(r) || ((s.requireKey != "" || s.keyset != nil) && !s.authExempt(r)) {
			tok, ok := gatewayCredential(r)
			got := sha256.Sum256([]byte(tok))
			authed := ok && s.requireKey != "" && subtle.ConstantTimeCompare(got[:], want[:]) == 1
			principal := ""
			if ok {
				if p, sc, matched := s.keyset.lookupScoped(tok); matched {
					authed = true
					principal = p
					if sc&keyScopeAdmin == 0 && operatorPlaneRoute(r.URL.Path) {
						writeScopeForbidden(w, sc.token(), r.Method)
						return
					}
				}
			}
			if !authed && s.readBearer != "" && ok && readScopedPath(r) {
				authed = subtle.ConstantTimeCompare(got[:], wantRead[:]) == 1
			}
			if !authed {
				writeAuthError(w, r, ok)
				return
			}
			if principal != "" {
				r = r.WithContext(WithPrincipal(r.Context(), principal))
			}
		} else if s.keyset != nil {
			if tok, ok := gatewayCredential(r); ok {
				if p, _, matched := s.keyset.lookupScoped(tok); matched {
					r = r.WithContext(WithPrincipal(r.Context(), p))
				}
			}
		}
		if p := principalFromContext(r.Context()); p != "" && operatorObservationPath(r.URL.Path) {
			s.logf("gateway: tenant %q refused operator-scoped route %s", p, r.URL.Path)
			writeErr(w, http.StatusForbidden, "operator-scoped route: tenant keys cannot read "+r.URL.Path+"; use the operator or metrics bearer")
			return
		}
		if s.startup.childStartupPending() && strings.HasPrefix(r.URL.Path, "/v1/") && !strings.HasPrefix(r.URL.Path, "/v1/fak/") {
			s.MarkChildUsable(time.Now())
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) authExempt(r *http.Request) bool {
	if isControlDirectivePath(r.URL.Path) {
		return false
	}
	if r.URL.Path == gatewayauth.KeyProofPath {
		return true
	}
	if r.URL.Path == "/healthz" || r.URL.Path == "/readyz" {
		return true
	}
	if requestViaProxy(r) {
		return false
	}
	if s.allowLAN && requestFromLAN(r) {
		return true
	}
	if (r.URL.Path == "/" || r.URL.Path == "/a2a/v1/agent-card") && requestFromLoopback(r) {
		return true
	}
	if readScopedPath(r) {
		return requestFromLoopback(r)
	}
	if s.richDashboards != nil && s.richDashboards.proxyGrafana && requestFromLoopback(r) {
		prefix := s.richDashboards.proxyPrefix
		if prefix == "" {
			prefix = "/grafana"
		}
		prefix = "/" + strings.Trim(prefix, "/")
		if r.URL.Path == prefix || strings.HasPrefix(r.URL.Path, prefix+"/") {
			return true
		}
	}
	return false
}

var proxyHeaders = []string{
	"CF-Connecting-IP", "CF-Ray", "CF-Visitor",
	"X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto",
	"X-Real-IP", "Forwarded", "True-Client-IP",
}

func requestViaProxy(r *http.Request) bool {
	for _, h := range proxyHeaders {
		if _, ok := r.Header[http.CanonicalHeaderKey(h)]; ok {
			return true
		}
	}
	return false
}

func requestFromLAN(r *http.Request) bool {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		host = r.RemoteAddr
	}
	host = strings.Trim(host, "[]")
	if zone := strings.IndexByte(host, '%'); zone >= 0 {
		host = host[:zone]
	}
	ip := net.ParseIP(host)
	return ip != nil && (ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast())
}

func readScopedPath(r *http.Request) bool {
	switch r.URL.Path {
	case "/v1/fak/features/proof", "/metrics", "/debug/vars", "/v1/fak/observation", "/v1/fak/observation/requests", "/v1/fak/observation/engine", "/v1/fak/perf/recent", "/v1/fak/perf/phases", "/v1/fak/arms", "/v1/fak/arms/traffic",
		"/props", "/slots", "/v1/serve/status":
		return true
	}
	return false
}

func operatorObservationPath(path string) bool {
	switch path {
	case "/metrics", "/debug/vars", "/v1/fak/observation", "/v1/fak/observation/requests", "/v1/fak/observation/engine", "/slots":
		return true
	}
	return false
}

func requestFromLoopback(r *http.Request) bool {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		host = r.RemoteAddr
	}
	host = strings.Trim(host, "[]")
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func gatewayCredential(r *http.Request) (string, bool) {
	if tok, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer "); ok {
		return tok, true
	}
	if k := r.Header.Get("X-Api-Key"); k != "" {
		return k, true
	}
	if isControlDirectivePath(r.URL.Path) {
		return "", false
	}
	if g := r.Header.Get("X-Goog-Api-Key"); g != "" {
		return g, true
	}
	if q := r.URL.Query().Get("key"); q != "" {
		return q, true
	}
	return "", false
}
