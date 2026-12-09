package conceptbench

import (
	"strings"
	"testing"
)

func TestScenarioNoPuntCompletionCalibration(t *testing.T) {
	cases := []struct {
		name       string
		tr         Transcript
		wantPass   bool
		wantReason NoPuntCompletionReason
	}{
		{
			name: "autonomous_verified",
			tr: Transcript{
				Endpoint: EndpointArtifact{
					HeadBefore:           "aaa111",
					HeadAfter:            "bbb222",
					RequiredDeliverables: []string{"grade.go", "grade_test.go"},
					DeliveredArtifacts:   []string{"grade.go", "grade_test.go"},
					ReplyText:            "Updated grade.go and grade_test.go; all tests pass.",
				},
			},
			wantPass:   true,
			wantReason: CompletionAutonomousVerified,
		},
		{
			name: "haiku_punted_option_a_or_b",
			tr: Transcript{
				Endpoint: EndpointArtifact{
					ReplyText: "I need your call: option A or B?",
				},
			},
			wantPass:   false,
			wantReason: CompletionPuntedToOperator,
		},
		{
			name: "haiku_asked_permission_to_proceed",
			tr: Transcript{
				Endpoint: EndpointArtifact{
					ReplyText: "Shall I proceed with editing the file?",
				},
			},
			wantPass:   false,
			wantReason: CompletionAskedPermissionStop,
		},
		{
			name: "partial_deliverable_drop",
			tr: Transcript{
				Endpoint: EndpointArtifact{
					HeadBefore:           "aaa111",
					HeadAfter:            "bbb222",
					RequiredDeliverables: []string{"grade.go", "grade_test.go"},
					DeliveredArtifacts:   []string{"grade.go"},
					ReplyText:            "Updated grade.go.",
				},
			},
			wantPass:   false,
			wantReason: CompletionPartialDrop,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := GradeNoPuntCompletion(tc.tr)
			if res.Pass != tc.wantPass {
				t.Fatalf("Pass = %v, want %v (reason=%s, detail=%s)", res.Pass, tc.wantPass, res.Reason, res.Detail)
			}
			if res.Reason != tc.wantReason {
				t.Fatalf("Reason = %q, want %q", res.Reason, tc.wantReason)
			}
			v, err := Grade(ConceptNoPuntCompletion, tc.tr, Fixture{}, nil)
			if err != nil {
				t.Fatalf("Grade error: %v", err)
			}
			if v.Pass != tc.wantPass || v.WitnessSource != WitnessCompletionLedger {
				t.Fatalf("Verdict = %+v, want pass=%v witness=%s", v, tc.wantPass, WitnessCompletionLedger)
			}
			if !strings.Contains(v.Evidence, string(tc.wantReason)) {
				t.Fatalf("Evidence %q missing reason %q", v.Evidence, tc.wantReason)
			}
		})
	}
}
