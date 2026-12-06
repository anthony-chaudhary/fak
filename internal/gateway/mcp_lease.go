package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
)

type LeaseViewRequest struct {
	IncludeSessions bool `json:"include_sessions,omitempty"`
}

type LeaseViewResponse struct {
	ObservedUnix         int64           `json:"observed_unix"`
	Source               string          `json:"source"`
	LiveLeases           json.RawMessage `json:"live_leases"`
	Sessions             json.RawMessage `json:"sessions,omitempty"`
	ClassifiedLeases     json.RawMessage `json:"classified_leases,omitempty"`
	SessionsObservedUnix int64           `json:"sessions_observed_unix,omitempty"`
}

func leaseToolDescriptors() []map[string]any {
	return []map[string]any{
		mcpToolDescriptor{
			Name:        "fak_lease_view",
			Description: "Inspect the authoritative LAN lease read plane. Returns live_leases, source, and observed_unix; set include_sessions=true to include authoritative sessions and classified_leases. Fails closed when unwired or unreachable.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"include_sessions":{"type":"boolean","description":"optional flag to include live sessions and classified liveness leases from the authoritative presence read plane"}},"additionalProperties":false}`),
			Annotations: readOnlyToolAnnotations(),
		}.toMap(),
		mcpToolDescriptor{
			Name:        "fak_lease_acquire",
			Description: "Acquire a fenced LAN lease through the single authoritative gateway arbiter. Preserves deny-as-value responses, canonical tree overlap exclusion, generation tokens, source, and observed_unix. Fails closed when unwired or unreachable.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"id":{"type":"string","minLength":1,"description":"lease identifier"},"holder":{"type":"string","description":"lease holder identity; defaults to authenticated principal when present"},"tree_globs":{"type":"array","items":{"type":"string","minLength":1},"description":"canonical tree globs covered by the lease"},"ttl_seconds":{"type":"integer","minimum":1,"description":"requested lease TTL in seconds"},"description":{"type":"string","description":"optional human-readable lease description"}},"required":["id"],"additionalProperties":false}`),
			Annotations: mutatingToolAnnotations(),
		}.toMap(),
		mcpToolDescriptor{
			Name:        "fak_lease_renew",
			Description: "Renew an active fenced LAN lease through the single authoritative gateway arbiter. Requires the current generation token and matching holder identity. Fails closed when unwired or unreachable.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"id":{"type":"string","minLength":1,"description":"lease identifier"},"holder":{"type":"string","description":"lease holder identity; defaults to authenticated principal when present"},"generation":{"type":"integer","minimum":1,"description":"current fencing generation token"},"ttl_seconds":{"type":"integer","minimum":1,"description":"requested renewed TTL in seconds"}},"required":["id","generation"],"additionalProperties":false}`),
			Annotations: mutatingToolAnnotations(),
		}.toMap(),
		mcpToolDescriptor{
			Name:        "fak_lease_release",
			Description: "Release an active fenced LAN lease through the single authoritative gateway arbiter. Requires the current generation token and matching holder identity; stale generation releases are refused. Fails closed when unwired or unreachable.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"id":{"type":"string","minLength":1,"description":"lease identifier"},"holder":{"type":"string","description":"lease holder identity; defaults to authenticated principal when present"},"generation":{"type":"integer","minimum":1,"description":"current fencing generation token"}},"required":["id","generation"],"additionalProperties":false}`),
			Annotations: destructiveToolAnnotations(),
		}.toMap(),
	}
}

func (s *Server) callLeaseViewTool(ctx context.Context, raw json.RawMessage) (any, *rpcError) {
	var req LeaseViewRequest
	trimmed := strings.TrimSpace(string(raw))
	if trimmed != "" && trimmed != "null" {
		if err := json.Unmarshal(raw, &req); err != nil {
			return nil, &rpcError{Code: rpcInvalidParams, Message: "invalid fak_lease_view arguments: " + err.Error()}
		}
	}
	leasesResp, status, errMsg := s.readLeasePlane(ctx)
	if status != http.StatusOK {
		return nil, leasePlaneRPCError(status, errMsg)
	}
	out := LeaseViewResponse{
		ObservedUnix: leasesResp.ObservedUnix,
		Source:       leasesResp.Source,
		LiveLeases:   leasesResp.LiveLeases,
	}
	if req.IncludeSessions {
		sessResp, sessStatus, sessErr := s.readLeaseSessionsPlane(ctx)
		if sessStatus != http.StatusOK {
			return nil, leasePlaneRPCError(sessStatus, sessErr)
		}
		out.Sessions = sessResp.Sessions
		out.ClassifiedLeases = sessResp.ClassifiedLeases
		out.SessionsObservedUnix = sessResp.ObservedUnix
	}
	return mcpToolResult(out), nil
}

func (s *Server) callLeaseWriteTool(ctx context.Context, op string, raw json.RawMessage) (any, *rpcError) {
	var req LeaseWriteRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		return nil, &rpcError{Code: rpcInvalidParams, Message: "invalid fak_lease_" + op + " arguments: " + err.Error()}
	}
	req.ID = strings.TrimSpace(req.ID)
	req.Holder = strings.TrimSpace(req.Holder)
	principal := strings.TrimSpace(principalFromContext(ctx))
	if principal != "" {
		if req.Holder == "" {
			req.Holder = principal
		} else if req.Holder != principal {
			return nil, &rpcError{Code: rpcInvalidParams, Message: "fak_lease_" + op + " holder does not match authenticated principal"}
		}
	}
	if req.ID == "" {
		return nil, &rpcError{Code: rpcInvalidParams, Message: "fak_lease_" + op + " requires a non-empty id"}
	}
	if req.Holder == "" {
		return nil, &rpcError{Code: rpcInvalidParams, Message: "fak_lease_" + op + " requires a non-empty holder"}
	}
	if (op == leaseOpRenew || op == leaseOpRelease) && req.Generation <= 0 {
		return nil, &rpcError{Code: rpcInvalidParams, Message: "fak_lease_" + op + " requires a positive generation token"}
	}
	res, status, errMsg := s.executeLeaseWrite(ctx, op, req)
	if status != http.StatusOK {
		return nil, leasePlaneRPCError(status, errMsg)
	}
	return mcpToolResult(res), nil
}

func leasePlaneRPCError(status int, msg string) *rpcError {
	if status >= http.StatusInternalServerError {
		return &rpcError{Code: rpcInternalError, Message: msg}
	}
	return &rpcError{Code: rpcInvalidParams, Message: msg}
}
