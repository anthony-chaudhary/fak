package gateway

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"net/http"
	"strings"
)

type mcpAuthenticatedLaunchKey struct{}

func (s *Server) handleAuthenticatedMCPHTTP(w http.ResponseWriter, r *http.Request) {
	ctx := s.authenticateMCPSession(r.Context(), r.Header.Get("X-Fak-MCP-Session"))
	if s.mcpAgentID != "" {
		if !authenticatedMCPLaunch(ctx) {
			writeErr(w, http.StatusUnauthorized, "MCP launch authentication required")
			return
		}
		ctx = WithPrincipal(ctx, s.mcpAgentID)
		r = r.Clone(ctx)
		r.Header.Set(inboundPrincipalHeader, string(PrincipalSelfModel))
	}
	s.handleMCPHTTP(w, r.WithContext(ctx))
}

func (s *Server) authenticateMCPSession(ctx context.Context, authorization string) context.Context {
	if s == nil || !s.mcpSessionAuthEnabled {
		return ctx
	}
	token, ok := strings.CutPrefix(authorization, "Bearer ")
	if !ok || token == "" {
		return ctx
	}
	got := sha256.Sum256([]byte(token))
	if subtle.ConstantTimeCompare(got[:], s.mcpSessionBearerDigest[:]) != 1 {
		return ctx
	}
	return context.WithValue(ctx, mcpAuthenticatedLaunchKey{}, true)
}

func authenticatedMCPLaunch(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	authenticated, _ := ctx.Value(mcpAuthenticatedLaunchKey{}).(bool)
	return authenticated
}
