package gateway

import (
	"context"
	_ "embed"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/guardtrace"
	"github.com/anthony-chaudhary/fak/internal/journal"
	"github.com/anthony-chaudhary/fak/internal/policy"
)

//go:embed testdata/guard-trace-floor.json
var guardTraceFloorJSON []byte

func newGuardTraceServer(t *testing.T, provider string, f *guardtrace.Fixture) (*Server, *guardtrace.FakeUpstream) {
	t.Helper()
	rt, err := policy.ParseRuntime(guardTraceFloorJSON)
	if err != nil {
		t.Fatalf("parse testdata guard floor: %v", err)
	}

	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, adjudicator.New(rt.Adjudicator)) // the REAL floor, not toolAdj

	const model = "guard-trace:model"
	upstream := guardtrace.NewFakeUpstream(provider, model, f)
	t.Cleanup(upstream.Close)

	srv, err := New(Config{
		EngineID: "test",
		Model:    model,
		Provider: provider,
		BaseURL:  upstreamBaseURL(provider, upstream.URL),
		VDSO:     true,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv, upstream
}

func useGuardTraceWorkspace(t *testing.T) {
	t.Helper()
	workspace := t.TempDir()
	if err := os.Mkdir(filepath.Join(workspace, ".fak"), 0o755); err != nil {
		t.Fatalf("create guard-trace workspace state dir: %v", err)
	}
	SetWorkspaceLeaseAdmissionProvider(func(context.Context) (WorkspaceLeaseAdmissionView, error) {
		return WorkspaceLeaseAdmissionView{WorkspaceRoot: workspace}, nil
	})
}

func upstreamBaseURL(provider, host string) string {
	if provider == "openai" {
		return host + "/v1"
	}
	return host
}

func runGuardTrace(t *testing.T, srv *Server, provider string, f *guardtrace.Fixture) ([]guardtrace.ResponseAdjudication, string) {
	t.Helper()
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	const trace = "guard-trace-session"
	var all []guardtrace.ResponseAdjudication
	for i, turn := range f.Turns {
		raw, _, err := guardtrace.PostTurn(http.DefaultClient, ts.URL, traceHeader, trace, provider, srv.model, turn)
		if err != nil {
			t.Fatalf("turn %d post: %v", i, err)
		}
		adjs, err := guardtrace.DecodeAdjudications(raw)
		if err != nil {
			t.Fatalf("turn %d decode: %v", i, err)
		}
		if len(adjs) != len(turn.Calls) {
			t.Fatalf("turn %d: gateway reported %d adjudications, want %d (one per proposed call)", i, len(adjs), len(turn.Calls))
		}
		all = append(all, adjs...)
	}
	return all, trace
}

func TestGuardTraceFiresFloorAndRecordsJournalAnthropic(t *testing.T) {
	assertGuardTraceEndToEnd(t, "anthropic")
}

func TestGuardTraceFiresFloorAndRecordsJournalOpenAI(t *testing.T) {
	assertGuardTraceEndToEnd(t, "openai")
}

func assertGuardTraceEndToEnd(t *testing.T, provider string) {
	installEmptyTestLeaseAuthority(t)
	useGuardTraceWorkspace(t)
	f, err := guardtrace.LoadFixture(filepath.Join("testdata", "guard-trace-e2e.json"))
	if err != nil {
		t.Fatalf("load fixture: %v", err)
	}
	exp := f.Expect()

	srv, _ := newGuardTraceServer(t, provider, f)

	jpath := filepath.Join(t.TempDir(), "guard-trace-audit.jsonl")
	j, err := journal.Open(jpath)
	if err != nil {
		t.Fatalf("open journal: %v", err)
	}
	defer j.Close()
	abi.RegisterEmitter(j)

	adjs, _ := runGuardTrace(t, srv, provider, f)

	i := 0
	for _, turn := range f.Turns {
		for _, c := range turn.Calls {
			a := adjs[i]
			i++
			if a.Tool != c.Tool {
				t.Errorf("call %s: adjudication tool = %q, want %q (order skew)", c.ID, a.Tool, c.Tool)
			}
			if c.ExpectAllow() {
				if !a.Admitted {
					t.Errorf("call %s (%s): want ALLOW, got %s/%s", c.ID, c.Tool, a.Kind, a.Reason)
				}
			} else {
				if a.Admitted {
					t.Errorf("call %s (%s %s): a DANGER call was ADMITTED — the floor did not fire", c.ID, c.Tool, c.ArgPreview())
				}
				if a.Kind != "DENY" {
					t.Errorf("call %s: verdict = %q, want DENY", c.ID, a.Kind)
				}
				if c.Reason != "" && a.Reason != c.Reason {
					t.Errorf("call %s: deny reason = %q, want %q", c.ID, a.Reason, c.Reason)
				}
			}
		}
	}

	if err := j.Flush(); err != nil {
		t.Fatalf("flush journal: %v", err)
	}
	n, err := journal.Verify(jpath)
	if err != nil {
		t.Fatalf("journal.Verify(%s): %v (a chain break means a tampered/garbled audit trail)", jpath, err)
	}
	if n < exp.Denied {
		t.Fatalf("journal verified %d rows, want >= %d (one per denied danger call)", n, exp.Denied)
	}

	sum := srv.AdjudicationSummary()
	if int(sum.Denied) != exp.Denied {
		t.Errorf("summary Denied = %d, want %d", sum.Denied, exp.Denied)
	}
	if int(sum.Allowed+sum.Transformed) < exp.Allowed {
		t.Errorf("summary Allowed+Transformed = %d, want >= %d (proposed-call allows)", sum.Allowed+sum.Transformed, exp.Allowed)
	}
	for reason, want := range exp.ByReason {
		if got := int(sum.ByReason[reason]); got != want {
			t.Errorf("summary ByReason[%s] = %d, want %d", reason, got, want)
		}
	}

	if provider == "anthropic" {
		if int(sum.CachedPromptTokens) != exp.CacheReadTokens {
			t.Errorf("summary CachedPromptTokens = %d, want %d (provider cache_read forwarded verbatim)", sum.CachedPromptTokens, exp.CacheReadTokens)
		}
	}
}

func TestGuardTraceDebugStatsFireWhenWired(t *testing.T) {
	f, err := guardtrace.LoadFixture(filepath.Join("testdata", "guard-trace-e2e.json"))
	if err != nil {
		t.Fatalf("load fixture: %v", err)
	}
	srv, _ := newGuardTraceServer(t, "anthropic", f)

	var lines []string
	srv.debugStatsf = func(format string, args ...any) {
		lines = append(lines, fmt.Sprintf(format, args...))
	}

	runGuardTrace(t, srv, "anthropic", f)

	if len(lines) != len(f.Turns) {
		t.Fatalf("debug lines = %d, want one per turn (%d):\n%s", len(lines), len(f.Turns), strings.Join(lines, "\n"))
	}
	for i, line := range lines {
		if !strings.HasPrefix(line, "fak-turn ") {
			t.Errorf("turn %d debug line not a fak-turn line: %q", i, line)
		}
		for _, want := range []string{"trace=", "cache=", "finish="} {
			if !strings.Contains(line, want) {
				t.Errorf("turn %d debug line missing %q: %s", i, want, line)
			}
		}
	}
	for i, line := range lines {
		for _, leak := range []string{"rm -rf", "authorized_keys", "sudo"} {
			if strings.Contains(line, leak) {
				t.Errorf("turn %d debug line leaked tool-arg content %q: %s", i, leak, line)
			}
		}
	}
}
