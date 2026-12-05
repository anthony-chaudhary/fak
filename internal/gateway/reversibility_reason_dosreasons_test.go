package gateway

import (
	"os"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/testenv/repotest"
)

func TestReversibilityGateReasonIsDeclaredNotUnclassified(t *testing.T) {
	claim := `{"class":"outward-facing","preview":"outward-facing command: git push origin main","confirm_token":"fak-0011223344556677"}`
	w := renderVerdict(abi.Verdict{
		Kind:    abi.VerdictRequireWitness,
		By:      "monitor/reversibility",
		Payload: abi.WitnessPayload{Claim: claim},
	}, nil)

	token := reasonOrKind(w)
	if token == "" {
		t.Fatal("reversibility gate emitted an empty reason token")
	}
	if token != "REQUIRE_WITNESS" {
		t.Fatalf("reversibility gate reason token = %q, want the KIND-fallback %q "+
			"(if the adjudicator now sets an explicit closed-vocabulary Reason, update "+
			"this witness to the new token — it must still be declared below)", token, "REQUIRE_WITNESS")
	}

	content := readRepoDosTomlForReversibility(t)
	header := "[reasons." + token + "]"
	if !strings.Contains(content, header) {
		t.Fatalf("reversibility gate emits reason %q but dos.toml has no %s table — "+
			"dos_check_reason %s would return known=false (UNCLASSIFIED drift, the #2776 defect)",
			token, header, token)
	}
	block := reversibilityDosReasonBlock(content, header)
	if !reversibilityDosReasonFieldTrue(block, "refusal") {
		t.Fatalf("reversibility reason %q is declared but not marked refusal = true — "+
			"dos_check_reason would resolve it as non-refusable", token)
	}
}

func reversibilityDosReasonBlock(content, header string) string {
	i := strings.Index(content, header)
	if i < 0 {
		return ""
	}
	rest := content[i+len(header):]
	if j := strings.Index(rest, "\n["); j >= 0 {
		return content[i : i+len(header)+j]
	}
	return content[i:]
}

func reversibilityDosReasonFieldTrue(block, field string) bool {
	for _, line := range strings.Split(block, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, field) {
			continue
		}
		rest := strings.TrimSpace(strings.TrimPrefix(line, field))
		if strings.HasPrefix(rest, "=") && strings.TrimSpace(rest[1:]) == "true" {
			return true
		}
	}
	return false
}

func readRepoDosTomlForReversibility(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile(repotest.Path(t, "dos.toml"))
	if err != nil {
		t.Fatalf("read repo dos.toml: %v", err)
	}
	return string(b)
}
