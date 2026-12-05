package gateway

import (
	"strings"
	"testing"
	"time"
)

func TestScrubForbiddenDetail_RedactsSecretsKeepsReason(t *testing.T) {
	body := `{"error":{"type":"permission_error","message":"key sk-ant-oat01-abcdefgh12345678 not entitled"}}`
	got := scrubForbiddenDetail(body)
	if got == "" {
		t.Fatal("a non-empty body must scrub to a non-empty detail")
	}
	if strings.Contains(got, "sk-ant-oat01-abcdefgh12345678") {
		t.Fatalf("scrubbed detail must not contain the raw token: %q", got)
	}
	if !strings.Contains(got, "permission_error") {
		t.Fatalf("scrubbed detail should keep the denial KIND: %q", got)
	}
}

func TestScrubForbiddenDetail_RedactsBearerAndEntropy(t *testing.T) {
	if got := scrubForbiddenDetail("Authorization: Bearer abcdEFGH1234ijklMNOP5678"); strings.Contains(got, "abcdEFGH1234ijklMNOP5678") {
		t.Fatalf("a Bearer token must be redacted: %q", got)
	}
	if got := scrubForbiddenDetail("   "); got != "" {
		t.Fatalf("a whitespace-only body must scrub to empty, got %q", got)
	}
}

func TestScrubForbiddenDetail_Bounded(t *testing.T) {
	long := strings.Repeat("denied ", 200) // ~1400 chars of harmless words
	got := scrubForbiddenDetail(long)
	if len(got) > forbiddenDetailMax+len("…") {
		t.Fatalf("scrubbed detail must be bounded to ~%d, got %d", forbiddenDetailMax, len(got))
	}
}

func TestRecordForbiddenDetail_SurfacesScrubbedAndKeepsPrevious(t *testing.T) {
	m := newGatewayMetrics(time.Unix(0, 0))
	m.recordForbiddenDetail(`{"error":{"type":"permission_error"}}`)
	if got := m.debugUpstreamVars().LastForbiddenDetail; !strings.Contains(got, "permission_error") {
		t.Fatalf("recorded detail should surface on /debug/vars, got %q", got)
	}
	m.recordForbiddenDetail("")
	if got := m.debugUpstreamVars().LastForbiddenDetail; !strings.Contains(got, "permission_error") {
		t.Fatalf("a blank 403 body must not erase the previous detail, got %q", got)
	}
}
