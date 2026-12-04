package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/docappeal"
)

func TestRunDocAppealScore(t *testing.T) {
	t.Run("advisory_and_strict_modes", func(t *testing.T) {
		tmp := t.TempDir()
		dirty := "# Tool\n\nWe leverage seamless synergy.\n"
		if err := os.WriteFile(filepath.Join(tmp, "README.md"), []byte(dirty), 0o644); err != nil {
			t.Fatal(err)
		}
		var out, errBuf bytes.Buffer
		if code := runDocAppealScore(&out, &errBuf, []string{"--workspace", tmp, "--json"}); code != 0 {
			t.Fatalf("advisory exit = %d, want 0 (stderr: %s)", code, errBuf.String())
		}
		var payload docappeal.Payload
		if err := json.Unmarshal(out.Bytes(), &payload); err != nil {
			t.Fatalf("invalid JSON: %v\n%s", err, out.String())
		}
		if payload.OK || payload.Verdict != "ACTION" || payload.Doc == nil || payload.Doc.AppealDebt == 0 {
			t.Fatalf("unexpected payload: %+v", payload)
		}

		out.Reset()
		errBuf.Reset()
		if code := runDocAppealScore(&out, &errBuf, []string{"--workspace", tmp, "--strict"}); code != 1 {
			t.Fatalf("strict exit = %d, want 1", code)
		}
	})

	t.Run("markdown_and_missing_target", func(t *testing.T) {
		tmp := t.TempDir()
		clean := strings.Join([]string{
			"# Tool",
			"",
			"> Tool is a local proxy for agents.",
			"",
			"```bash",
			"fak up",
			"```",
			"",
			"## Guide",
			"",
			"You can run it today.",
		}, "\n")
		if err := os.WriteFile(filepath.Join(tmp, "README.md"), []byte(clean), 0o644); err != nil {
			t.Fatal(err)
		}
		var out, errBuf bytes.Buffer
		if code := runDocAppealScore(&out, &errBuf, []string{"--workspace", tmp, "--markdown", "--stamp", "2026-12-04", "--strict"}); code != 0 {
			t.Fatalf("clean strict exit = %d, want 0; out:\n%s", code, out.String())
		}
		if !strings.Contains(out.String(), "doc-appeal-scorecard: 2026-12-04") {
			t.Fatalf("markdown missing stamp:\n%s", out.String())
		}

		out.Reset()
		errBuf.Reset()
		if code := runDocAppealScore(&out, &errBuf, []string{"--workspace", tmp, "--target", "NOPE.md"}); code != 1 {
			t.Fatalf("missing target exit = %d, want 1", code)
		}
	})
}
