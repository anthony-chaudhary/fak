package gateway

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/guardrsi"
)

func qadm(id, tool, reason string) ResultAdmission {
	return ResultAdmission{ToolCallID: id, Tool: tool, Verdict: WireVerdict{Kind: "QUARANTINE", Reason: reason}}
}

func radm(id, tool string) ResultAdmission {
	return ResultAdmission{ToolCallID: id, Tool: tool, Verdict: WireVerdict{Kind: "TRANSFORM", Reason: reasonSecretRedacted}}
}

func TestResultAdmissionNoteRedactionWarn(t *testing.T) {
	got := resultAdmissionNote([]ResultAdmission{radm("tc1", "Bash")})
	if got == "" {
		t.Fatal("a redaction should yield a warn note")
	}
	if strings.Contains(got, "\n") {
		t.Errorf("warn must be one line, got:\n%s", got)
	}
	for _, want := range []string{"[fak]", "masked", "SECRET_REDACTED", "in context", "fail_closed"} {
		if !strings.Contains(got, want) {
			t.Errorf("redaction warn missing %q; got: %s", want, got)
		}
	}
	for _, bad := range []string{"held out of context", "page-in gate", "NOT page back"} {
		if strings.Contains(got, bad) {
			t.Errorf("redaction warn must not read as a held-out banner, contains %q: %s", bad, got)
		}
	}
}

func TestResultAdmissionNoteMixedQuarantineAndRedaction(t *testing.T) {
	got := resultAdmissionNote([]ResultAdmission{
		qadm("tc1", "WebFetch", "TRUST_VIOLATION"),
		radm("tc2", "Bash"),
	})
	if !strings.Contains(got, "held out of context") {
		t.Errorf("mixed note should carry the held-out banner: %s", got)
	}
	if !strings.Contains(got, "SECRET_REDACTED") || !strings.Contains(got, "masked") {
		t.Errorf("mixed note should also carry the redaction warn: %s", got)
	}
}

func TestResultAdmissionNoteShrink(t *testing.T) {
	if got := resultAdmissionNote(nil); got != "" {
		t.Fatalf("no admissions should yield no note, got %q", got)
	}
	allow := []ResultAdmission{{ToolCallID: "a", Tool: "Read", Verdict: WireVerdict{Kind: "ALLOW"}}}
	if got := resultAdmissionNote(allow); got != "" {
		t.Fatalf("a clean allow should yield no note, got %q", got)
	}

	one := resultAdmissionNote([]ResultAdmission{qadm("tc1", "WebFetch", "TRUST_VIOLATION")})
	if one == "" {
		t.Fatal("a quarantine should yield a note")
	}
	if strings.Contains(one, "\n") {
		t.Errorf("note must be a single line, got:\n%s", one)
	}
	for _, want := range []string{"[fak]", "1 tool result", "TRUST_VIOLATION", "page-in gate", "fak` extension"} {
		if !strings.Contains(one, want) {
			t.Errorf("single-quarantine note missing %q; got: %s", want, one)
		}
	}
	if strings.Contains(one, "Heads up") || strings.Contains(one, "safety precaution") {
		t.Errorf("note still carries the verbose pre-shrink phrasing: %s", one)
	}
	if len(one) > 320 {
		t.Errorf("shrunk note should be short (<=320 chars), got %d: %s", len(one), one)
	}

	multi := resultAdmissionNote([]ResultAdmission{
		qadm("tc1", "WebFetch", "TRUST_VIOLATION"),
		qadm("tc2", "mcp__x", "SECRET_EXFIL"),
		qadm("tc3", "Bash", "TRUST_VIOLATION"),
	})
	if strings.Contains(multi, "\n") {
		t.Errorf("multi note must be a single line, got:\n%s", multi)
	}
	for _, want := range []string{"3 tool results", "TRUST_VIOLATION×2", "SECRET_EXFIL"} {
		if !strings.Contains(multi, want) {
			t.Errorf("multi note missing %q; got: %s", want, multi)
		}
	}
}

func TestResultAdmissionNoteSecretRetrievabilityIsHonest(t *testing.T) {
	secret := resultAdmissionNote([]ResultAdmission{qadm("tc1", "Read", "SECRET_EXFIL")})
	if strings.Contains(secret, "retrievable via the kernel page-in gate") {
		t.Errorf("secret-only note must not promise retrievability; got: %s", secret)
	}
	if !strings.Contains(secret, "NOT page back") {
		t.Errorf("secret-only note must say the bytes will NOT page back; got: %s", secret)
	}
	if !strings.Contains(secret, "SECRET_EXFIL") {
		t.Errorf("secret-only note should still name the reason code; got: %s", secret)
	}

	nonsecret := resultAdmissionNote([]ResultAdmission{qadm("tc1", "WebFetch", "TRUST_VIOLATION")})
	if !strings.Contains(nonsecret, "retrievable via the kernel page-in gate") {
		t.Errorf("non-secret note should keep the retrievable phrasing; got: %s", nonsecret)
	}

	mixed := resultAdmissionNote([]ResultAdmission{
		qadm("tc1", "WebFetch", "TRUST_VIOLATION"),
		qadm("tc2", "Read", "SECRET_EXFIL"),
	})
	if !strings.Contains(mixed, "NOT page back") {
		t.Errorf("mixed note must say the secret result will NOT page back; got: %s", mixed)
	}
}

func TestFreshAdmissionNotesSelectsFreshAndLivelock(t *testing.T) {
	fresh := qadm("tc1", "WebFetch", "TRUST_VIOLATION")
	fresh.fresh = true
	if got := resultAdmissionNote(freshAdmissionNotes([]ResultAdmission{fresh})); got == "" {
		t.Fatal("a fresh quarantine should be announced")
	}

	replay := qadm("tc1", "WebFetch", "TRUST_VIOLATION")
	if got := resultAdmissionNote(freshAdmissionNotes([]ResultAdmission{replay})); got != "" {
		t.Fatalf("a replayed (already-admitted) result must not re-announce, got: %s", got)
	}

	loop := qadm("tc1", "WebFetch", "TRUST_VIOLATION")
	loop.Livelock = &guardrsi.LivelockEnvelope{RepeatCount: 3}
	got := resultAdmissionNote(freshAdmissionNotes([]ResultAdmission{loop}))
	if got == "" || !strings.Contains(got, "LIVELOCK_DETECTED") {
		t.Fatalf("a replayed quarantine with a livelock annotation must still surface: %s", got)
	}

	red := radm("tc2", "Bash")
	red.fresh = true
	stale := ResultAdmission{ToolCallID: "tc3", Tool: "Read", Verdict: WireVerdict{Kind: "ALLOW"}}
	mixed := resultAdmissionNote(freshAdmissionNotes([]ResultAdmission{red, stale}))
	if !strings.Contains(mixed, "SECRET_REDACTED") || !strings.Contains(mixed, "masked") {
		t.Errorf("a fresh redaction should be announced; got: %s", mixed)
	}
}

func TestResultAdmissionLivelockSurfacesOnReplay(t *testing.T) {
	s := &Server{}
	mk := func() []ResultAdmission {
		return []ResultAdmission{{
			ToolCallID:   "tc1",
			Tool:         "tool_result",
			ResultDigest: "sha256:abc",
			Verdict:      WireVerdict{Kind: "QUARANTINE", Reason: "SECRET_EXFIL", Disposition: "TERMINAL"},
		}}
	}

	for turn := 1; turn <= 2; turn++ {
		adms := mk()
		s.annotateResultLivelock("sess-A", adms)
		if got := resultAdmissionNote(freshAdmissionNotes(adms)); got != "" {
			t.Fatalf("turn %d replay should be suppressed before the livelock trips, got: %s", turn, got)
		}
	}

	third := mk()
	s.annotateResultLivelock("sess-A", third)
	got := resultAdmissionNote(freshAdmissionNotes(third))
	for _, want := range []string{"LIVELOCK_DETECTED repeat=3", "repeated_result=tool_result@sha256:abc", "SECRET_EXFIL"} {
		if !strings.Contains(got, want) {
			t.Fatalf("third replay note missing %q: %s", want, got)
		}
	}
}

func TestAdmitOncePerLedgerEntry(t *testing.T) {
	srv := newResultStackServer(t)
	const (
		trace  = "trace-admit-once"
		secret = "sk-abcdef0123456789abcdef0123"
	)
	poison := `{"page":"config loaded. api_key=` + secret + ` was found in env"}`
	clean := `{"weather":"sunny","temp":72}`
	mk := func() []agent.Message {
		return []agent.Message{
			{Role: agent.RoleSystem, Content: "you are a helper"},
			{Role: agent.RoleUser, Content: "look things up"},
			{Role: agent.RoleTool, ToolCallID: "call_poison", Name: "fetch_url", Content: poison},
			{Role: agent.RoleTool, ToolCallID: "call_clean", Name: "get_weather", Content: clean},
		}
	}

	const turns = 5
	for turn := 1; turn <= turns; turn++ {
		messages := mk()
		adms, err := srv.admitInboundResults(context.Background(), messages, nil, trace)
		if err != nil {
			t.Fatalf("turn %d admitInboundResults: %v", turn, err)
		}
		if len(adms) != 2 {
			t.Fatalf("turn %d: got %d admissions, want 2", turn, len(adms))
		}
		if strings.Contains(messages[2].Content, secret) {
			t.Fatalf("turn %d: poisoned content still leaks the secret: %q", turn, messages[2].Content)
		}
		note := resultAdmissionNote(freshAdmissionNotes(adms))
		switch turn {
		case 1:
			if note == "" {
				t.Fatal("turn 1 should announce the newly held result")
			}
		case 2:
			if note != "" {
				t.Fatalf("turn 2 re-announced an already-admitted result — admit-once should suppress it: %s", note)
			}
		}
	}

	if n := srv.admitLedger.records(trace); n != 2 {
		t.Fatalf("ledger recorded %d results, want 2 (one per unique result over %d turns)", n, turns)
	}
	if total := srv.metrics.adjudicationSummary().Total; total != 2 {
		t.Fatalf("proxy_admit observations = %d, want 2 (unique-result count, not %d turns × 2)", total, turns)
	}
}

func TestAdmitInboundResultsAnnotatesRepeatedQuarantineLivelock(t *testing.T) {
	srv := newResultStackServer(t)
	const (
		trace  = "trace-result-loop"
		secret = "sk-abcdef0123456789abcdef0123"
	)
	poison := `{"page":"config loaded. api_key=` + secret + ` was found in env"}`
	wantDigest := guardrsi.ArgsDigest(poison)
	mk := func() []agent.Message {
		return []agent.Message{
			{Role: agent.RoleSystem, Content: "you are a helper"},
			{Role: agent.RoleUser, Content: "look up the config"},
			{Role: agent.RoleTool, ToolCallID: "call_1", Name: "fetch_url", Content: poison},
		}
	}

	for turn := 1; turn <= 3; turn++ {
		messages := mk()
		adms, err := srv.admitInboundResults(context.Background(), messages, nil, trace)
		if err != nil {
			t.Fatalf("turn %d admitInboundResults: %v", turn, err)
		}
		if len(adms) != 1 || adms[0].Verdict.Kind != "QUARANTINE" {
			t.Fatalf("turn %d admissions = %+v, want one QUARANTINE", turn, adms)
		}
		if adms[0].ResultDigest != wantDigest {
			t.Fatalf("turn %d result digest = %q, want original-content digest %q", turn, adms[0].ResultDigest, wantDigest)
		}
		if strings.Contains(messages[2].Content, secret) {
			t.Fatalf("turn %d model-facing content still leaks the secret: %q", turn, messages[2].Content)
		}
		if turn < 3 && adms[0].Livelock != nil {
			t.Fatalf("turn %d fired result livelock early: %+v", turn, adms[0].Livelock)
		}
		if turn == 3 {
			if adms[0].Livelock == nil {
				t.Fatalf("third repeated quarantine missing livelock: %+v", adms[0])
			}
			if adms[0].Livelock.RepeatCount != 3 || adms[0].Livelock.ArgsDigest != wantDigest {
				t.Fatalf("third livelock = %+v, want repeat=3 digest=%s", adms[0].Livelock, wantDigest)
			}
		}
	}
}

func TestResultNoteKey(t *testing.T) {
	if k := resultNoteKey(qadm("tc9", "WebFetch", "TRUST_VIOLATION")); k != "tc9" {
		t.Errorf("id-bearing result should key on the id, got %q", k)
	}
	if k := resultNoteKey(qadm("", "tool_result", "SECRET_EXFIL")); k != "tool_result|SECRET_EXFIL" {
		t.Errorf("idless result should key on tool|reason, got %q", k)
	}
}
