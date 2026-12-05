package gateway

import (
	"strings"
	"testing"
)

func piiRadm(id, tool string) ResultAdmission {
	return ResultAdmission{ToolCallID: id, Tool: tool, Verdict: WireVerdict{Kind: "TRANSFORM", Reason: reasonPIIRedacted}}
}

func TestResultAdmissionNotePIIRedactionWarn(t *testing.T) {
	got := resultAdmissionNote([]ResultAdmission{piiRadm("tc1", "read_webpage")})
	if got == "" {
		t.Fatal("a PII redaction should yield a warn note")
	}
	if strings.Contains(got, "\n") {
		t.Errorf("warn must be one line, got:\n%s", got)
	}
	for _, want := range []string{"[fak]", "masked", "PII_REDACTED", "in context", "fail_closed"} {
		if !strings.Contains(got, want) {
			t.Errorf("PII redaction warn missing %q; got: %s", want, got)
		}
	}
	for _, bad := range []string{"held out of context", "page-in gate", "NOT page back"} {
		if strings.Contains(got, bad) {
			t.Errorf("PII redaction warn must not read as a held-out banner, contains %q: %s", bad, got)
		}
	}
}

func TestResultAdmissionNotePIIExfilBanner(t *testing.T) {
	got := resultAdmissionNote([]ResultAdmission{qadm("tc1", "read_webpage", "PII_EXFIL")})
	if got == "" {
		t.Fatal("a PII_EXFIL quarantine should yield a note")
	}
	if !strings.Contains(got, "held out of context") || !strings.Contains(got, "PII_EXFIL") {
		t.Errorf("PII_EXFIL note should carry the held-out banner naming the reason; got: %s", got)
	}
}

func TestResultAdmissionNoteMixedSecretAndPIIRedaction(t *testing.T) {
	got := resultAdmissionNote([]ResultAdmission{
		radm("tc1", "Bash"),
		piiRadm("tc2", "read_webpage"),
	})
	if !strings.Contains(got, "SECRET_REDACTED") {
		t.Errorf("mixed redaction note should carry the secret warn: %s", got)
	}
	if !strings.Contains(got, "PII_REDACTED") {
		t.Errorf("mixed redaction note should carry the PII warn: %s", got)
	}
	if strings.Contains(got, "held out of context") {
		t.Errorf("a redaction-only turn must not read as held-out: %s", got)
	}
}
