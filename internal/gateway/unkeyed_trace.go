package gateway

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const UnkeyedPerConnectionTraceID = "unkeyed:per-connection"

const UnkeyedTracePrefix = "unkeyed-"

func IsUnkeyedTrace(trace string) bool {
	return strings.HasPrefix(trace, UnkeyedTracePrefix) && len(trace) > len(UnkeyedTracePrefix)
}

func (s *Server) headerlessTrace(r *http.Request) string {
	if s.DefaultTraceID() == UnkeyedPerConnectionTraceID {
		if trace := unkeyedConnectionTrace(r); trace != "" {
			return trace
		}
	}
	return s.traceFor("")
}

func unkeyedConnectionTrace(r *http.Request) string {
	if r == nil || strings.TrimSpace(r.RemoteAddr) == "" {
		return ""
	}
	sum := sha256.Sum256([]byte(r.RemoteAddr))
	return UnkeyedTracePrefix + hex.EncodeToString(sum[:8])
}

type unkeyedTraceGeneratedKey struct{}

func (s *Server) bindUnkeyedChatConversation(w http.ResponseWriter, r *http.Request, model string, tools []agent.ToolDef, messages []agent.Message) {
	if s == nil || r == nil || s.DefaultTraceID() != UnkeyedPerConnectionTraceID ||
		r.Context().Value(unkeyedTraceGeneratedKey{}) != true {
		return
	}
	end := 0
	for i, message := range messages {
		if message.Role == agent.RoleUser {
			end = i + 1
			break
		}
	}
	if end == 0 {
		return
	}
	if model == "" {
		model = s.model
	}
	identity := struct {
		Version   string          `json:"version"`
		Principal string          `json:"principal"`
		Model     string          `json:"model"`
		Tools     []agent.ToolDef `json:"tools,omitempty"`
		Root      []agent.Message `json:"root"`
	}{"unkeyed-chat-v1", principalFromContext(r.Context()), model, tools, messages[:end]}
	encoded, err := json.Marshal(identity)
	if err != nil {
		return // no new body reader or alternate decode path
	}
	sum := sha256.Sum256(encoded)
	s.useHTTPTrace(w, r, UnkeyedTracePrefix+"conversation-"+hex.EncodeToString(sum[:]))
}
