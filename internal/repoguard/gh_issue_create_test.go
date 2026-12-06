package repoguard

import "testing"

func TestClassifyGhIssueCreateProcessCause(t *testing.T) {
	allow := []struct {
		name      string
		command   string
		bodyFiles map[string]string
	}{
		{
			name:    "valid inline body",
			command: "gh issue create --title \"fix(x): y\" --body \"Problem: z\n\nProcess cause: none\"",
		},
		{
			name:    "valid inline short -b with concurrency detail",
			command: "gh issue create -t \"fix(x): y\" -b \"Process cause: concurrency\nProcess cause detail: shared-state\"",
		},
		{
			name:      "valid body-file",
			command:   `gh issue create --title "fix(x): y" --body-file issue.md`,
			bodyFiles: map[string]string{"issue.md": "## Problem\nx\n\nProcess cause: harness-failure\n"},
		},
		{
			name:      "valid short -F=",
			command:   `gh issue create --title "fix(x): y" -F=issue.md`,
			bodyFiles: map[string]string{"issue.md": "Process cause: verification-gap\n"},
		},
		{
			name:    "non-create gh command ignored",
			command: `gh issue view 14602 --json state,title`,
		},
	}

	for _, tc := range allow {
		t.Run("allow/"+tc.name, func(t *testing.T) {
			if vs := ClassifyGhIssueCreate(tc.command, tc.bodyFiles); len(vs) != 0 {
				t.Fatalf("unexpected violations for %q: %+v", tc.command, vs)
			}
		})
	}

	deny := []struct {
		name      string
		command   string
		bodyFiles map[string]string
	}{
		{
			name:    "missing body and body-file",
			command: `gh issue create --title "fix(x): y"`,
		},
		{
			name:    "body missing process cause",
			command: `gh issue create --title "fix(x): y" --body "just a description"`,
		},
		{
			name:    "invalid process cause value",
			command: `gh issue create --title "fix(x): y" --body "Process cause: flaky-ci"`,
		},
		{
			name:    "concurrency missing detail",
			command: `gh issue create --title "fix(x): y" --body "Process cause: concurrency"`,
		},
		{
			name:    "stdin body-file",
			command: `gh issue create --title "fix(x): y" --body-file -`,
		},
		{
			name:      "body-file missing process cause",
			command:   `gh issue create --title "fix(x): y" --body-file bad.md`,
			bodyFiles: map[string]string{"bad.md": "no cause here\n"},
		},
		{
			name:    "unreadable body-file",
			command: `gh issue create --title "fix(x): y" --body-file missing.md`,
		},
	}

	for _, tc := range deny {
		t.Run("deny/"+tc.name, func(t *testing.T) {
			vs := ClassifyGhIssueCreate(tc.command, tc.bodyFiles)
			if len(vs) != 1 || vs[0].Reason != ReasonMissingProcessCause {
				t.Fatalf("got %+v, want 1 %s violation", vs, ReasonMissingProcessCause)
			}
			if DefaultSeverity(ReasonMissingProcessCause) != SeverityDeny {
				t.Fatalf("DefaultSeverity(%s) = %v, want SeverityDeny", ReasonMissingProcessCause, DefaultSeverity(ReasonMissingProcessCause))
			}
		})
	}
}
