package gateway

import (
	"context"
	"net/http"
	"strconv"
	"strings"
)

const (
	// SessionDepthHeader carries the caller's explicit subagent depth (non-negative integer).
	SessionDepthHeader = "X-Fak-Session-Depth"
	// ParentSessionHeader identifies the parent session when a subagent omits SessionDepthHeader.
	ParentSessionHeader = "X-Fak-Parent-Session-Id"
	TaskIDHeader        = "X-Fak-Task-Id"
	ParentTaskHeader    = "X-Fak-Parent-Task-Id"
)

// subagent_depth.go — the gateway-side half of the subagent fan-out depth cap
// (issue #12631, HTTP boundary wired in #14534; the policy rule is
// internal/policy/subagent_depth.go). The rule itself is policy-bound and lives in
// internal/policy; what was missing is the SESSION-DEPTH carrier at the adjudication
// seam: the proxy sees only a stream of tool_use calls, not the spawn tree, so a
// child at depth N could propose another `task` call and nothing at the seam said
// "stop". This file adds that carrier and extracts it on the HTTP served-request
// boundary.
//
// The carrier is a context value, the same shape as WithPrincipal (tool_routing.go):
// a host embedding the gateway stamps the depth of the session whose turn it is
// adjudicating, or beginServedRequest derives it from X-Fak-Session-Depth /
// X-Fak-Parent-Session-Id on inbound HTTP requests, and adjudicateProposed
// (adjudicate_proposed.go) reads it back to evaluate SubagentDepthRule.AdmitChildOf.
// Absent value => depth 0 (the root), so the default deployment — which stamps
// nothing — behaves exactly as before: a root coordinator may spawn a child, and
// that child's own turn is stamped depth 1.

// sessionDepthContextKey scopes the session-depth value. A struct key (not a
// string) so no unrelated context value can collide with it.
type sessionDepthContextKey struct{}

// WithSessionDepth returns a context carrying the caller's session depth, where the
// root session is 0 and a subagent it spawns is 1. A negative depth is normalized to
// 0 (the root) rather than refused: the depth carrier is descriptive provenance, and
// the actual cap decision is made — and fail-closed — by AdmitChildOf at the seam.
// Exported so a host embedding the gateway can stamp the depth from its own spawn
// tree before calling the adjudication surface (mirrors WithPrincipal).
func WithSessionDepth(ctx context.Context, depth int) context.Context {
	if depth < 0 {
		depth = 0
	}
	return context.WithValue(ctx, sessionDepthContextKey{}, depth)
}

// sessionDepthFrom returns the request-scoped session depth, or 0 (the root) if none
// was stamped. Safe on a nil context.
func sessionDepthFrom(ctx context.Context) int {
	if ctx == nil {
		return 0
	}
	depth, _ := ctx.Value(sessionDepthContextKey{}).(int)
	if depth < 0 {
		return 0
	}
	return depth
}

// sessionDepthFromRequest extracts the caller's session depth from HTTP headers:
// if X-Fak-Session-Depth parses as a non-negative integer d, return d;
// else if X-Fak-Parent-Session-Id is non-empty, return 1; else return 0.
func sessionDepthFromRequest(r *http.Request) int {
	if r == nil {
		return 0
	}
	if raw := strings.TrimSpace(r.Header.Get(SessionDepthHeader)); raw != "" {
		if d, err := strconv.Atoi(raw); err == nil && d >= 0 {
			return d
		}
	}
	if strings.TrimSpace(r.Header.Get(ParentSessionHeader)) != "" || strings.TrimSpace(r.Header.Get(ParentTaskHeader)) != "" {
		return 1
	}
	return 0
}

// withSessionDepthFromRequest binds the request's HTTP-derived session depth onto
// ctx without downgrading a higher depth already stamped in-process via
// WithSessionDepth.
func withSessionDepthFromRequest(ctx context.Context, r *http.Request) context.Context {
	reqDepth := sessionDepthFromRequest(r)
	if prev := sessionDepthFrom(ctx); prev > reqDepth {
		return ctx
	}
	return WithSessionDepth(ctx, reqDepth)
}
