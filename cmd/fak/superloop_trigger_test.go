package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/looptrigger"
)

func TestSuperloopTriggerJSON(t *testing.T) {
	var out, errout bytes.Buffer
	code := runSuperloop(&out, &errout, []string{"trigger", "--loop", "quality", "--observed-at", "2026-08-31T12:00:00Z", "--eligible", "3", "--oldest-age", "5h", "--source-age", "10s", "--max-source-age", "5m", "--capacity", "2", "--required-capacity", "1", "--since-last-run", "2h", "--cooldown", "1h", "--service-window", "4h", "--expected-value", "8", "--value-floor", "5", "--evidence", "issue:10352,lease:loops", "--json"})
	if code != 0 {
		t.Fatalf("code=%d err=%s", code, errout.String())
	}
	var r looptrigger.Receipt
	if e := json.Unmarshal(out.Bytes(), &r); e != nil {
		t.Fatal(e)
	}
	if r.Schema != looptrigger.Schema || r.Decision != looptrigger.Run || r.Reason != looptrigger.Deadline || r.Timing.State != "OVERDUE" {
		t.Fatalf("receipt=%+v", r)
	}
}

func TestSuperloopTriggerHumanIsReadOnlyDecision(t *testing.T) {
	var out, errout bytes.Buffer
	code := runSuperloop(&out, &errout, []string{"trigger", "--observed-at", "2026-08-31T12:00:00Z", "--eligible", "2", "--source-age", "1m", "--capacity", "1", "--since-last-run", "10m", "--cooldown", "1h", "--expected-value", "9", "--value-floor", "5"})
	if code != 0 {
		t.Fatalf("code=%d err=%s", code, errout.String())
	}
	for _, want := range []string{"super-loop DEFER", "COOLDOWN", "timing=EARLY"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("missing %q in %s", want, out.String())
		}
	}
}

func TestSuperloopTriggerAdversarialCLIInputs(t *testing.T) {
	cases := []struct {
		name string
		argv []string
	}{
		{"blank-loop", []string{"trigger", "--loop", "   "}},
		{"bad-observed-at", []string{"trigger", "--observed-at", "not-a-timestamp"}},
		{"negative-eligible", []string{"trigger", "--eligible", "-1"}},
		{"negative-overlap", []string{"trigger", "--overlap", "-2"}},
		{"negative-capacity", []string{"trigger", "--capacity", "-1"}},
		{"zero-required-capacity", []string{"trigger", "--required-capacity", "0"}},
		{"negative-duration", []string{"trigger", "--oldest-age", "-5s"}},
		{"blank-evidence-item", []string{"trigger", "--evidence", "issue:1,,lease:loops"}},
		{"nan-expected-value", []string{"trigger", "--expected-value", "NaN"}},
		{"unexpected-positional", []string{"trigger", "extra-arg"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out, errout bytes.Buffer
			code := runSuperloop(&out, &errout, tc.argv)
			if code != 2 {
				t.Fatalf("code=%d want 2; stdout=%q stderr=%q", code, out.String(), errout.String())
			}
			if out.Len() != 0 || errout.Len() == 0 {
				t.Fatalf("expected error on stderr only; stdout=%q stderr=%q", out.String(), errout.String())
			}
		})
	}
}

func TestSuperloopTriggerHelpMatchesCLIReference(t *testing.T) {
	var out, errout bytes.Buffer
	code := runSuperloop(&out, &errout, []string{"trigger", "--help"})
	if code != 0 {
		t.Fatalf("help code=%d stderr=%s", code, errout.String())
	}
	helpText := out.String()
	if !strings.Contains(helpText, "Usage: fak superloop trigger [flags]") {
		t.Fatalf("unexpected help header: %s", helpText)
	}

	helpFlagRe := regexp.MustCompile(`(?m)^\s*-([a-z0-9-]+)\b`)
	var helpFlags []string
	seenHelp := map[string]bool{}
	for _, m := range helpFlagRe.FindAllStringSubmatch(helpText, -1) {
		if !seenHelp[m[1]] {
			seenHelp[m[1]] = true
			helpFlags = append(helpFlags, m[1])
		}
	}
	sort.Strings(helpFlags)
	if len(helpFlags) < 15 {
		t.Fatalf("parsed too few --help flags (%d): %v", len(helpFlags), helpFlags)
	}

	docBytes, err := os.ReadFile(filepath.Join("..", "..", "docs", "cli-reference.md"))
	if err != nil {
		t.Fatal(err)
	}
	docText := string(docBytes)
	idx := strings.Index(docText, "## `fak superloop trigger`")
	if idx < 0 {
		t.Fatal("docs/cli-reference.md missing ## `fak superloop trigger` section")
	}
	section := docText[idx:]
	if nextIdx := strings.Index(section[4:], "\n## "); nextIdx >= 0 {
		section = section[:nextIdx+4]
	}
	if !strings.Contains(section, "Usage: fak superloop trigger [flags]") {
		t.Fatalf("CLI reference section missing usage line:\n%s", section)
	}

	docFlagRe := regexp.MustCompile("(?m)^- `-([a-z0-9-]+)\\b")
	var docFlags []string
	seenDoc := map[string]bool{}
	for _, m := range docFlagRe.FindAllStringSubmatch(section, -1) {
		if !seenDoc[m[1]] {
			seenDoc[m[1]] = true
			docFlags = append(docFlags, m[1])
		}
	}
	sort.Strings(docFlags)

	if strings.Join(helpFlags, ",") != strings.Join(docFlags, ",") {
		t.Fatalf("CLI reference flags %v != --help flags %v", docFlags, helpFlags)
	}
}
