package gateway

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
)

func TestTamperRecoveryRenderVerdictPopulatesTargetAndRecovery(t *testing.T) {
	v := abi.Verdict{
		Kind:    abi.VerdictDeny,
		Reason:  adjudicator.ReasonTestTamperRefused,
		By:      "monitor",
		Payload: abi.WitnessPayload{Claim: "internal/foo/bar_test.go"},
		Meta: map[string]string{
			"rule":   "test_immunity",
			"target": "internal/foo/bar_test.go",
			"fix":    "Write new tests in a new *_test.go file.",
		},
	}
	w := renderVerdict(v, nil)
	if w.Reason != "TEST_TAMPER_REFUSED" {
		t.Fatalf("Reason = %q, want TEST_TAMPER_REFUSED", w.Reason)
	}
	if got := w.Detail["target"]; got != "internal/foo/bar_test.go" {
		t.Fatalf("Detail[target] = %q, want internal/foo/bar_test.go", got)
	}
	if got := w.Detail["recovery"]; got != RecoveryTestTamper {
		t.Fatalf("Detail[recovery] = %q, want %q", got, RecoveryTestTamper)
	}

	custom := v
	custom.Meta = map[string]string{
		"target":   "internal/foo/baz_test.go",
		"recovery": "CUSTOM_RECOVERY",
	}
	wc := renderVerdict(custom, nil)
	if got := wc.Detail["recovery"]; got != "CUSTOM_RECOVERY" {
		t.Fatalf("explicit Meta recovery = %q, want CUSTOM_RECOVERY", got)
	}
}

func TestTamperRecoveryMonitorNoteNamesTargetAndAlternative(t *testing.T) {
	adj := ToolAdjudication{
		Tool: "Edit",
		Verdict: renderVerdict(abi.Verdict{
			Kind:    abi.VerdictDeny,
			Reason:  adjudicator.ReasonTestTamperRefused,
			By:      "monitor",
			Payload: abi.WitnessPayload{Claim: "pkg/alpha/alpha_test.go"},
			Meta: map[string]string{
				"rule":   "test_immunity",
				"target": "pkg/alpha/alpha_test.go",
			},
		}, nil),
	}
	got, _ := renderRefusalNotes(adj)
	for _, want := range []string{
		"recovery=" + RecoveryTestTamper,
		"pkg/alpha/alpha_test.go",
		"Write",
		"test lane",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("renderRefusalNotes missing %q in:\n%s", want, got)
		}
	}
	for _, forbid := range []string{
		leaseRecoveryRestoreAuthority,
		RecoveryUseFileTools,
		leaseRecoveryInspectAdmission,
	} {
		if strings.Contains(got, forbid) {
			t.Errorf("renderRefusalNotes must omit %q in:\n%s", forbid, got)
		}
	}
}

func TestTamperRecoveryClaimFallbackWhenTargetUnset(t *testing.T) {
	adj := ToolAdjudication{
		Tool: "Edit",
		Verdict: WireVerdict{
			Kind:   "DENY",
			Reason: "TEST_TAMPER_REFUSED",
			By:     "monitor",
			Detail: map[string]string{
				"claim": "internal/beta/beta_test.go",
			},
		},
	}
	got, _ := renderRefusalNotes(adj)
	if !strings.Contains(got, "recovery="+RecoveryTestTamper) {
		t.Fatalf("missing typed recovery token in:\n%s", got)
	}
	if !strings.Contains(got, "internal/beta/beta_test.go") {
		t.Fatalf("missing claim fallback target in:\n%s", got)
	}
}

func TestTamperRecoveryLeaseAdmissionGuardNeverRoutesToLeaseRecovery(t *testing.T) {
	cases := []struct {
		name    string
		failure string
	}{
		{"authority_unavailable", string(leaseFailureLeaseAuthorityUnavailable)},
		{"unknown_footprint", string(leaseFailureUnknownFootprint)},
		{"empty_failure", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			adj := ToolAdjudication{
				Tool: "Edit",
				Verdict: WireVerdict{
					Kind:   "DENY",
					Reason: "TEST_TAMPER_REFUSED",
					By:     leaseAdmissionBy,
					Detail: map[string]string{
						"admission_failure": tc.failure,
						"target":            "internal/gamma/gamma_test.go",
					},
				},
			}
			if rem := defaultDenyOperatorRemedy(adj); rem != "" {
				t.Fatalf("defaultDenyOperatorRemedy(%s) = %q, want empty", tc.name, rem)
			}
			got, _ := renderRefusalNotes(adj)
			if !strings.Contains(got, "recovery="+RecoveryTestTamper) {
				t.Fatalf("missing %s in:\n%s", RecoveryTestTamper, got)
			}
			for _, forbid := range []string{
				leaseRecoveryRestoreAuthority,
				RecoveryUseFileTools,
				leaseRecoveryInspectAdmission,
			} {
				if strings.Contains(got, forbid) {
					t.Errorf("%s: refusal note must omit %q:\n%s", tc.name, forbid, got)
				}
			}
		})
	}
}
