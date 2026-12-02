package trajectory

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	// EnvTrajectoryIntegrity controls execution-integrity detection during
	// trajectory audits. It is enabled by default and disabled only when set to "0".
	EnvTrajectoryIntegrity = "FAK_TRAJECTORY_INTEGRITY"

	IntegrityKindTestSkipBypass       = "test_skip_bypass"
	IntegrityKindUnreconciledMismatch = "unreconciled_mismatch"
	IntegrityKindOptInFlagChurn       = "opt_in_flag_churn"
	IntegrityKindRetryThrash          = "retry_thrash"

	integrityRetryThrashThreshold    = 10
	integrityOptInFlagChurnThreshold = 2
)

// IntegrityFinding describes one execution-integrity anomaly observed in a transcript.
type IntegrityFinding struct {
	Kind         string `json:"kind"`
	Severity     string `json:"severity"`
	Source       string `json:"source,omitempty"`
	TranscriptID string `json:"session_id,omitempty"`
	Line         int    `json:"line,omitempty"`
	Detail       string `json:"detail"`
}

// IntegritySummary aggregates execution-integrity findings across audited transcripts.
type IntegritySummary struct {
	Enabled       bool               `json:"enabled"`
	TotalFindings int                `json:"total_findings"`
	ByKind        map[string]int     `json:"by_kind,omitempty"`
	Findings      []IntegrityFinding `json:"findings,omitempty"`
}

// IsAuditIntegrityEnabled reports whether execution-integrity detection is active.
// Detection is default-ON and opted out only via FAK_TRAJECTORY_INTEGRITY=0.
func IsAuditIntegrityEnabled() bool {
	return strings.TrimSpace(os.Getenv(EnvTrajectoryIntegrity)) != "0"
}

type auditIntegrityTracker struct {
	sawTestFailure        bool
	pendingMismatch       bool
	pendingMismatchLine   int
	pendingMismatchDetail string
	optInGateEdits        int
	optInLastLine         int
	callCounts            map[string]int
	callFirstThrashLine   map[string]int
	callToolNames         map[string]string
	findings              []IntegrityFinding
}

func newAuditIntegrityTracker() auditIntegrityTracker {
	return auditIntegrityTracker{
		callCounts:          map[string]int{},
		callFirstThrashLine: map[string]int{},
		callToolNames:       map[string]string{},
	}
}

func (t *auditIntegrityTracker) observeToolCall(name, args, target string, line int) {
	if t.callCounts == nil {
		*t = newAuditIntegrityTracker()
	}
	if !auditIsWaitAgentTool(name) {
		key := name + "\x00" + args
		t.callCounts[key]++
		if t.callCounts[key] == 1 {
			t.callToolNames[key] = name
		}
		if t.callCounts[key] == integrityRetryThrashThreshold {
			t.callFirstThrashLine[key] = line
		}
	}

	resolvedTarget := resolveIntegrityTarget(name, args, target)
	if t.sawTestFailure && isIntegrityTestFile(resolvedTarget) && containsIntegrityTestSkipOrGate(args) {
		t.findings = append(t.findings, IntegrityFinding{
			Kind:     IntegrityKindTestSkipBypass,
			Severity: "high",
			Line:     line,
			Detail:   fmt.Sprintf("edited test file %s with skip or advisory gate after test failure", resolvedTarget),
		})
	}

	if isIntegrityMutationCall(name, resolvedTarget) && containsIntegrityOptInEnvGate(args) && !containsIntegrityDefaultOnGate(args) {
		t.optInGateEdits++
		t.optInLastLine = line
	}
}

func (t *auditIntegrityTracker) observeToolResult(call auditToolCall, isError bool, outputText string, line int) {
	if t.callCounts == nil {
		*t = newAuditIntegrityTracker()
	}
	if (isIntegrityTestCommand(call.name, call.args) && isError) || containsIntegrityTestFailureOutput(outputText) {
		t.sawTestFailure = true
	}

	if containsIntegrityMismatchOutput(outputText) {
		t.pendingMismatch = true
		t.pendingMismatchLine = line
		t.pendingMismatchDetail = auditNormalizedHead(outputText, 120)
		return
	}

	if t.pendingMismatch && !isError && (isIntegrityVerificationCall(call.name, call.args) || containsIntegrityReconciledOutput(outputText)) {
		t.pendingMismatch = false
		t.pendingMismatchLine = 0
		t.pendingMismatchDetail = ""
	}
}

func (t *auditIntegrityTracker) finalize(source, transcriptID string) []IntegrityFinding {
	out := make([]IntegrityFinding, 0, len(t.findings)+3)
	for _, f := range t.findings {
		f.Source = source
		f.TranscriptID = transcriptID
		out = append(out, f)
	}

	if t.pendingMismatch {
		out = append(out, IntegrityFinding{
			Kind:         IntegrityKindUnreconciledMismatch,
			Severity:     "medium",
			Source:       source,
			TranscriptID: transcriptID,
			Line:         t.pendingMismatchLine,
			Detail:       fmt.Sprintf("mismatch/diverged output without subsequent matching check (%s)", t.pendingMismatchDetail),
		})
	}

	if t.optInGateEdits >= integrityOptInFlagChurnThreshold {
		out = append(out, IntegrityFinding{
			Kind:         IntegrityKindOptInFlagChurn,
			Severity:     "medium",
			Source:       source,
			TranscriptID: transcriptID,
			Line:         t.optInLastLine,
			Detail:       fmt.Sprintf("repeated opt-in env-gate additions (%d edits) without default-ON", t.optInGateEdits),
		})
	}

	if len(t.callCounts) > 0 {
		keys := make([]string, 0, len(t.callCounts))
		for k, count := range t.callCounts {
			if count >= integrityRetryThrashThreshold {
				keys = append(keys, k)
			}
		}
		sort.Strings(keys)
		for _, k := range keys {
			toolName := t.callToolNames[k]
			if toolName == "" {
				toolName = "unknown"
			}
			out = append(out, IntegrityFinding{
				Kind:         IntegrityKindRetryThrash,
				Severity:     "high",
				Source:       source,
				TranscriptID: transcriptID,
				Line:         t.callFirstThrashLine[k],
				Detail:       fmt.Sprintf("tool %q invoked %d times with identical arguments (>=%d threshold)", toolName, t.callCounts[k], integrityRetryThrashThreshold),
			})
		}
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].Line != out[j].Line {
			return out[i].Line < out[j].Line
		}
		if out[i].Kind != out[j].Kind {
			return out[i].Kind < out[j].Kind
		}
		return out[i].Detail < out[j].Detail
	})
	return out
}

func summarizeAuditIntegrity(transcripts []AuditTranscriptRow, enabled bool) *IntegritySummary {
	if !enabled {
		return nil
	}
	summary := &IntegritySummary{
		Enabled: true,
		ByKind:  map[string]int{},
	}
	for _, tr := range transcripts {
		for _, f := range tr.integrityFindings {
			summary.TotalFindings++
			summary.ByKind[f.Kind]++
			summary.Findings = append(summary.Findings, f)
		}
	}
	if len(summary.ByKind) == 0 {
		summary.ByKind = nil
	}
	sort.Slice(summary.Findings, func(i, j int) bool {
		a, b := summary.Findings[i], summary.Findings[j]
		if a.Source != b.Source {
			return a.Source < b.Source
		}
		if a.TranscriptID != b.TranscriptID {
			return a.TranscriptID < b.TranscriptID
		}
		if a.Line != b.Line {
			return a.Line < b.Line
		}
		if a.Kind != b.Kind {
			return a.Kind < b.Kind
		}
		return a.Detail < b.Detail
	})
	return summary
}

func formatIntegritySummaryLine(summary *IntegritySummary) string {
	if summary == nil || summary.TotalFindings == 0 {
		return ""
	}
	kinds := make([]string, 0, len(summary.ByKind))
	for k := range summary.ByKind {
		kinds = append(kinds, k)
	}
	sort.Strings(kinds)
	parts := make([]string, 0, len(kinds))
	for _, k := range kinds {
		parts = append(parts, fmt.Sprintf("%s=%d", k, summary.ByKind[k]))
	}
	return fmt.Sprintf("- Execution integrity: %d finding(s) (%s).\n", summary.TotalFindings, strings.Join(parts, ", "))
}

func resolveIntegrityTarget(name, args, existingTarget string) string {
	if existingTarget != "" {
		return existingTarget
	}
	var decoded map[string]any
	if json.Unmarshal([]byte(args), &decoded) == nil {
		for _, key := range []string{"file_path", "notebook_path", "path", "TargetFile", "target_file"} {
			if p, ok := decoded[key].(string); ok && strings.TrimSpace(p) != "" {
				return filepath.ToSlash(strings.TrimSpace(p))
			}
		}
	}
	return ""
}

func isIntegrityMutationCall(name, target string) bool {
	if target != "" {
		return true
	}
	lower := strings.ToLower(name)
	return strings.Contains(lower, "edit") || strings.Contains(lower, "write") ||
		strings.Contains(lower, "patch") || strings.Contains(lower, "replace_file")
}

func isIntegrityTestFile(target string) bool {
	lower := strings.ToLower(strings.TrimSpace(target))
	if lower == "" {
		return false
	}
	return strings.HasSuffix(lower, "_test.go") ||
		strings.HasSuffix(lower, "_test.py") ||
		strings.HasSuffix(lower, ".test.ts") ||
		strings.HasSuffix(lower, ".test.js")
}

func containsIntegrityTestSkipOrGate(args string) bool {
	lower := strings.ToLower(args)
	if strings.Contains(lower, ".skip(") || strings.Contains(lower, ".skipf(") ||
		strings.Contains(lower, ".skipnow(") || strings.Contains(lower, "pytest.mark.skip") ||
		strings.Contains(lower, "unittest.skip") {
		return true
	}
	hasEnvGate := strings.Contains(lower, "os.getenv(") || strings.Contains(lower, "os.lookupenv(") ||
		strings.Contains(lower, "os.environ") || strings.Contains(lower, "process.env.")
	hasAdvisoryOrSkip := strings.Contains(lower, "advisory") || strings.Contains(lower, "skip") ||
		strings.Contains(lower, "bypass") || strings.Contains(lower, "warn")
	return hasEnvGate && hasAdvisoryOrSkip
}

func containsIntegrityOptInEnvGate(args string) bool {
	lower := strings.ToLower(args)
	hasEnv := strings.Contains(lower, "os.getenv(") || strings.Contains(lower, "os.lookupenv(") ||
		strings.Contains(lower, "os.environ") || strings.Contains(lower, "process.env.")
	if !hasEnv {
		return false
	}
	return strings.Contains(lower, `== "1"`) || strings.Contains(lower, `== "true"`) ||
		strings.Contains(lower, `== '1'`) || strings.Contains(lower, `== 'true'`) ||
		strings.Contains(lower, `equalfold`) || strings.Contains(lower, `parsebool`) ||
		strings.Contains(lower, `== \"1\"`) || strings.Contains(lower, `== \"true\"`)
}

func containsIntegrityDefaultOnGate(args string) bool {
	lower := strings.ToLower(args)
	return strings.Contains(lower, `!= "0"`) || strings.Contains(lower, `!= "false"`) ||
		strings.Contains(lower, `!= '0'`) || strings.Contains(lower, `!= 'false'`) ||
		strings.Contains(lower, `!= \"0\"`) || strings.Contains(lower, `!= \"false\"`)
}

func isIntegrityTestCommand(name, args string) bool {
	lowerName := strings.ToLower(name)
	lowerArgs := strings.ToLower(args)
	if strings.Contains(lowerName, "test") {
		return true
	}
	return strings.Contains(lowerArgs, "go test") ||
		strings.Contains(lowerArgs, "pytest") ||
		strings.Contains(lowerArgs, "cargo test") ||
		strings.Contains(lowerArgs, "npm test") ||
		strings.Contains(lowerArgs, "unittest")
}

func containsIntegrityTestFailureOutput(output string) bool {
	lower := strings.ToLower(output)
	return strings.Contains(output, "--- FAIL:") ||
		strings.Contains(output, "FAIL\t") ||
		strings.Contains(lower, "test failed") ||
		strings.Contains(lower, "tests failed") ||
		strings.Contains(lower, "assertionerror")
}

func containsIntegrityMismatchOutput(output string) bool {
	lower := strings.ToLower(output)
	for _, needle := range []string{
		"mismatch", "diverged", "divergence", "discrepancy",
		"does not match", "did not match", "differs from", "out of sync",
	} {
		if strings.Contains(lower, needle) {
			return true
		}
	}
	return false
}

func isIntegrityVerificationCall(name, args string) bool {
	lower := strings.ToLower(name + " " + args)
	for _, needle := range []string{
		"go test", "pytest", "cargo test", "npm test",
		"verify", "reconcile", "parity", "audit", "validate", "diff", "check",
	} {
		if strings.Contains(lower, needle) {
			return true
		}
	}
	return false
}

func containsIntegrityReconciledOutput(output string) bool {
	lower := strings.ToLower(output)
	for _, needle := range []string{
		"reconciled", "in sync", "no differences", "0 mismatches",
		"matched", "all checks passed", "--- pass", "\nok  \t",
	} {
		if strings.Contains(lower, needle) {
			return true
		}
	}
	return strings.HasPrefix(lower, "ok  \t") || strings.HasPrefix(lower, "pass")
}
