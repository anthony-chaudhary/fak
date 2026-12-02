package claudeprofile

import (
	"slices"
	"testing"
)

// fak-test:runtime fast est=1ms
func TestStripPassthroughRemovesPermissionFlagsAndKeepsTheRest(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name     string
		args     []string
		wantRest []string
		wantMode string
		wantSkip bool
		wantFlag string
	}{
		{"none", []string{"-p", "hi"}, []string{"-p", "hi"}, "", false, ""},
		{"mode space", []string{"--permission-mode", "plan", "-p", "x"}, []string{"-p", "x"}, "plan", false, ""},
		{"mode equals", []string{"--permission-mode=dontAsk"}, nil, "dontAsk", false, ""},
		{"skip", []string{"--dangerously-skip-permissions", "--resume", "abc"}, []string{"--resume", "abc"}, "", true, "--dangerously-skip-permissions"},
		{"bypass mode", []string{"--permission-mode", "bypassPermissions"}, nil, "bypassPermissions", false, "--permission-mode bypassPermissions"},
		{"after double dash is untouched", []string{"-p", "--", "--dangerously-skip-permissions", "--permission-mode", "plan"}, []string{"-p", "--", "--dangerously-skip-permissions", "--permission-mode", "plan"}, "", false, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rest, pt, err := StripPassthrough(tc.args)
			if err != nil {
				t.Fatalf("err = %v", err)
			}
			if !slices.Equal(rest, tc.wantRest) {
				t.Fatalf("rest = %v, want %v", rest, tc.wantRest)
			}
			if pt.Mode != tc.wantMode || pt.Bypass != tc.wantSkip {
				t.Fatalf("passthrough = %+v", pt)
			}
			if pt.BypassFlag() != tc.wantFlag {
				t.Fatalf("BypassFlag = %q, want %q", pt.BypassFlag(), tc.wantFlag)
			}
		})
	}
}

// fak-test:runtime fast est=1ms
func TestStripPassthroughRejectsMissingModeValue(t *testing.T) {
	t.Parallel()
	for _, args := range [][]string{
		{"--permission-mode"},
		{"--permission-mode="},
		{"--permission-mode", " "},
	} {
		if _, _, err := StripPassthrough(args); err == nil {
			t.Fatalf("%v accepted without a value", args)
		}
	}
}
