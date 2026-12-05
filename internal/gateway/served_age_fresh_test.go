package gateway

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

func TestCacheAgeLabel(t *testing.T) {
	cases := []struct {
		name    string
		meta    map[string]string
		wantLbl string
		wantOK  bool
	}{
		{"seconds", map[string]string{"age_ms": "45000"}, "45s", true},
		{"minutes", map[string]string{"age_ms": "180000"}, "3m", true},
		{"hours", map[string]string{"age_ms": "7200000"}, "2h", true},
		{"zero", map[string]string{"age_ms": "0"}, "0s", true},
		{"no-age-key (tier-1/3)", map[string]string{"tier": "1"}, "", false},
		{"nil meta", nil, "", false},
		{"garbage", map[string]string{"age_ms": "abc"}, "", false},
		{"negative", map[string]string{"age_ms": "-5"}, "", false},
	}
	for _, c := range cases {
		got, ok := cacheAgeLabel(c.meta)
		if ok != c.wantOK || got != c.wantLbl {
			t.Errorf("%s: cacheAgeLabel(%v) = (%q,%v), want (%q,%v)", c.name, c.meta, got, ok, c.wantLbl, c.wantOK)
		}
	}
}

func TestServedToolLineRendersAgeAndFreshHint(t *testing.T) {
	withAge := servedToolLine("get_doc", []byte(`{"x":1}`), map[string]string{"age_ms": "180000"})
	if !strings.Contains(withAge, "~3m old") {
		t.Errorf("tier-2 line missing age: %q", withAge)
	}
	if !strings.Contains(withAge, fakFreshMarker) {
		t.Errorf("tier-2 line must advertise the force-fresh marker %q: %q", fakFreshMarker, withAge)
	}

	noAge := servedToolLine("calculate", []byte(`{"sum":2}`), map[string]string{"tier": "1"})
	if strings.Contains(noAge, "old") || strings.Contains(noAge, fakFreshMarker) {
		t.Errorf("tier-1 line must carry no age/fresh clause: %q", noAge)
	}
	if !strings.Contains(noAge, "served from cache") {
		t.Errorf("tier-1 line should still say served from cache: %q", noAge)
	}
}

func TestCallRequestsFresh(t *testing.T) {
	cases := []struct {
		args string
		want bool
	}{
		{`{"_fak_fresh":true}`, true},
		{`{"id":"x","_fak_fresh":true}`, true},
		{`{"_fak_fresh":false}`, false},
		{`{"id":"x"}`, false},
		{``, false},
		{`not json`, false},
		{`{"_fak_fresh":"true"}`, false}, // a string, not the bool — must not trip
	}
	for _, c := range cases {
		if got := callRequestsFresh(c.args); got != c.want {
			t.Errorf("callRequestsFresh(%q) = %v, want %v", c.args, got, c.want)
		}
	}
}

func TestForceFreshBypassesServedInline(t *testing.T) {
	srv, _ := newSharingServer(t, vdso.Global)
	const tool = "get_doc"
	warmServedRead(t, srv, tool, `{"id":"x"}`) // fills tier-2

	plain := proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "c1", Type: "function", Function: agent.Func{Name: tool, Arguments: `{"id":"x"}`}},
	})
	if tu, _ := countToolUse(plain); tu != 0 {
		t.Fatalf("plain re-read should be served inline (0 tool_use), got %d", tu)
	}

	fresh := proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "c2", Type: "function", Function: agent.Func{Name: tool, Arguments: `{"id":"x","_fak_fresh":true}`}},
	})
	tu, _ := countToolUse(fresh)
	if tu != 1 {
		t.Fatalf("force-fresh re-read must survive as a tool_use the client runs, got %d tool_use", tu)
	}
	if fresh.StopReason != "tool_use" {
		t.Fatalf("force-fresh turn stop_reason=%q, want tool_use (a call survived)", fresh.StopReason)
	}
}
