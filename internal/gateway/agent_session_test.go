package gateway

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"strings"
	"testing"
)

func TestDeriveAgentSessionHeaders(t *testing.T) {
	sha := func(s string) string {
		sum := sha256.Sum256([]byte(s))
		return hex.EncodeToString(sum[:])
	}
	big := strings.Repeat("a", 12000)
	tests := []struct {
		name    string
		headers map[string]string
		want    AgentSession
	}{
		{
			name:    "claude root",
			headers: map[string]string{"X-Claude-Code-Agent-Id": "agent-1"},
			want:    AgentSession{SessionID: "agent-1", Source: "claude-code", Final: "agent-1"},
		},
		{
			name:    "claude child",
			headers: map[string]string{"X-Claude-Code-Agent-Id": "agent-1", "X-Claude-Code-Session-Id": "sess-1"},
			want:    AgentSession{SessionID: "agent-1", ParentSessionID: "sess-1", Source: "claude-code", GroupKey: "subagent:" + sha("sess-1"), Final: "agent-1"},
		},
		{
			name:    "claude child via root session",
			headers: map[string]string{"X-Claude-Code-Agent-Id": "agent-1", "X-Claude-Code-Root-Session-Id": "root-1"},
			want:    AgentSession{SessionID: "agent-1", ParentSessionID: "root-1", Source: "claude-code", GroupKey: "subagent:" + sha("root-1"), Final: "agent-1"},
		},
		{
			name:    "claude session only",
			headers: map[string]string{"X-Claude-Code-Session-Id": "sess-1"},
			want:    AgentSession{SessionID: "sess-1", Source: "claude-code", Final: "sess-1"},
		},
		{
			name:    "codex root",
			headers: map[string]string{"X-Codex-Thread-Id": "thread-1"},
			want:    AgentSession{SessionID: "thread-1", Source: "codex", Final: "thread-1"},
		},
		{
			name:    "codex child",
			headers: map[string]string{"X-Codex-Thread-Id": "thread-1", "X-Codex-Parent-Thread-Id": "parent-1"},
			want:    AgentSession{SessionID: "thread-1", ParentSessionID: "parent-1", Source: "codex", GroupKey: "subagent:" + sha("parent-1"), Final: "thread-1"},
		},
		{
			name:    "opencode via x-session-id",
			headers: map[string]string{"X-Session-ID": "sess-opencode"},
			want:    AgentSession{SessionID: "sess-opencode", Source: "x-session-id", Final: "sess-opencode"},
		},
		{
			name:    "self-parent dropped",
			headers: map[string]string{"X-Claude-Code-Agent-Id": "agent-1", "X-Claude-Code-Session-Id": "agent-1"},
			want:    AgentSession{SessionID: "agent-1", Source: "claude-code", Final: "agent-1"},
		},
		{
			name:    "empty headers",
			headers: map[string]string{},
			want:    AgentSession{},
		},
		{
			name:    "whitespace-only headers",
			headers: map[string]string{"X-Session-ID": "   ", "X-Codex-Thread-Id": "\t\n"},
			want:    AgentSession{},
		},
		{
			name:    "oversized value ignored",
			headers: map[string]string{"X-Session-ID": strings.Repeat("b", 16385)},
			want:    AgentSession{},
		},
		{
			name:    "total byte budget stops inspection",
			headers: map[string]string{"X-A-01": big, "X-A-02": big, "X-A-03": big, "X-Session-ID": "sess-1"},
			want:    AgentSession{},
		},
		{
			name: "value count budget stops inspection",
			headers: func() map[string]string {
				m := map[string]string{}
				for i := 0; i < 64; i++ {
					m[fmt.Sprintf("X-A-%02d", i)] = "v"
				}
				m["X-Session-ID"] = "sess-1"
				return m
			}(),
			want: AgentSession{},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := http.Header{}
			for k, v := range tc.headers {
				h.Set(k, v)
			}
			if got := deriveAgentSession(h); got != tc.want {
				t.Fatalf("deriveAgentSession = %+v, want %+v", got, tc.want)
			}
		})
	}

	t.Run("group key deterministic", func(t *testing.T) {
		h := http.Header{}
		h.Set("X-Codex-Thread-Id", "thread-1")
		h.Set("X-Codex-Parent-Thread-Id", "parent-1")
		got := deriveAgentSession(h)
		want := "subagent:" + sha("parent-1")
		if got.GroupKey != want {
			t.Fatalf("GroupKey = %q, want %q", got.GroupKey, want)
		}
		if !strings.HasPrefix(got.GroupKey, "subagent:") || len(got.GroupKey) != len("subagent:")+64 {
			t.Fatalf("GroupKey = %q, want subagent:<64 hex>", got.GroupKey)
		}
	})

	t.Run("extractAffinityKey precedence and fallback", func(t *testing.T) {
		r, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
		r.Header.Set("X-Session-ID", "header-sess")
		r.Header.Set("X-Codex-Thread-Id", "thread-1")
		if got := extractAffinityKey(r, ""); got != "header-sess" {
			t.Fatalf("extractAffinityKey = %q, want header-sess", got)
		}
		if got := extractAffinityKey(r, "explicit-sess"); got != "explicit-sess" {
			t.Fatalf("extractAffinityKey explicit = %q, want explicit-sess", got)
		}
		r2, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
		r2.Header.Set("X-Codex-Thread-Id", "thread-2")
		if got := extractAffinityKey(r2, ""); got != "thread-2" {
			t.Fatalf("extractAffinityKey fallback = %q, want thread-2", got)
		}
		if got := extractAffinityKey(nil, ""); got != "" {
			t.Fatalf("extractAffinityKey nil = %q, want empty", got)
		}
	})
}
