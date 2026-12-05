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

type sessionDepthContextKey struct{}

func WithSessionDepth(ctx context.Context, depth int) context.Context {
	if depth < 0 {
		depth = 0
	}
	return context.WithValue(ctx, sessionDepthContextKey{}, depth)
}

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

func withSessionDepthFromRequest(ctx context.Context, r *http.Request) context.Context {
	reqDepth := sessionDepthFromRequest(r)
	if prev := sessionDepthFrom(ctx); prev > reqDepth {
		return ctx
	}
	return WithSessionDepth(ctx, reqDepth)
}
