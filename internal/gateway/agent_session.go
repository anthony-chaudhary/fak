package gateway

import (
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"sort"
	"strings"
)

// Apache-2.0 attribution: derived from ai-dynamo/dynamo
// lib/llm/src/protocols/agents.rs:11-109@403ead2f65ef30941e4a6e848915caf24a64ff69
// and lib/kv-router/src/services/selection/affinity.rs:28-50@403ead2f65ef30941e4a6e848915caf24a64ff69.

type AgentSession struct {
	SessionID       string
	ParentSessionID string
	Source          string
	GroupKey        string
	Final           string
}

const (
	agentSessionMaxValues     = 64
	agentSessionMaxValueBytes = 16384
	agentSessionMaxTotalBytes = 32768
)

func deriveAgentSession(h http.Header) AgentSession {
	if h == nil {
		return AgentSession{}
	}
	keys := make([]string, 0, len(h))
	for k := range h {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	values := make(map[string]string, len(h))
	inspected := 0
	total := 0
	for _, k := range keys {
		if inspected >= agentSessionMaxValues || total >= agentSessionMaxTotalBytes {
			break
		}
		for _, raw := range h[k] {
			if inspected >= agentSessionMaxValues || total >= agentSessionMaxTotalBytes {
				break
			}
			if len(raw) > agentSessionMaxValueBytes {
				continue
			}
			total += len(raw)
			inspected++
			s := strings.TrimSpace(raw)
			if s == "" {
				continue
			}
			key := strings.ToLower(k)
			if _, ok := values[key]; !ok {
				values[key] = s
			}
		}
	}

	if s := values["x-session-id"]; s != "" {
		return AgentSession{SessionID: s, Source: "x-session-id", Final: s}
	}

	if agentID := values["x-claude-code-agent-id"]; agentID != "" {
		parent := values["x-claude-code-session-id"]
		if parent == "" {
			parent = values["x-claude-code-root-session-id"]
		}
		return finalizeAgentSession(agentID, parent, "claude-code")
	}
	if sessionID := values["x-claude-code-session-id"]; sessionID != "" {
		return finalizeAgentSession(sessionID, "", "claude-code")
	}

	if threadID := values["x-codex-thread-id"]; threadID != "" {
		return finalizeAgentSession(threadID, values["x-codex-parent-thread-id"], "codex")
	}

	return AgentSession{}
}

func finalizeAgentSession(sessionID, parent, source string) AgentSession {
	if parent == sessionID {
		parent = ""
	}
	out := AgentSession{SessionID: sessionID, ParentSessionID: parent, Source: source, Final: sessionID}
	if parent != "" {
		sum := sha256.Sum256([]byte(parent))
		out.GroupKey = "subagent:" + hex.EncodeToString(sum[:])
	}
	return out
}
