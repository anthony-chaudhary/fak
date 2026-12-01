package main

import (
	"bytes"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/benchcatalog"
)

// LevelSmoke (the zero value) must be loud in list, describe, run, and help:
// a mock or synthetic bench must never read as a headline number.
func TestBenchmarksLevelSmokeListWarnsAndLabelsRows(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := runBenchmarks(&out, &errOut, []string{"list"}); code != 0 {
		t.Fatalf("list exit %d: %s", code, errOut.String())
	}
	got := out.String()
	if !strings.Contains(got, "LEVEL") || !strings.Contains(got, "WARNING:") || !strings.Contains(got, "LEVEL SMOKE") {
		t.Fatalf("list must carry a LEVEL column and a SMOKE warning, got:\n%s", got)
	}
}

func TestBenchmarksLevelSmokeDescribeNamesTheLevel(t *testing.T) {
	smoke := ""
	for _, b := range benchcatalog.All() {
		if b.Level == benchcatalog.LevelSmoke {
			smoke = b.Name
			break
		}
	}
	if smoke == "" {
		t.Skip("catalog has no SMOKE bench")
	}
	var out, errOut bytes.Buffer
	if code := runBenchmarks(&out, &errOut, []string{"describe", smoke}); code != 0 {
		t.Fatalf("describe exit %d: %s", code, errOut.String())
	}
	if !strings.Contains(out.String(), "Level: SMOKE (mock/synthetic check") {
		t.Fatalf("describe %s must name SMOKE level, got:\n%s", smoke, out.String())
	}
}

func TestBenchmarksLevelSmokeHelpExplainsLevel(t *testing.T) {
	var out bytes.Buffer
	benchmarksUsage(&out)
	if !strings.Contains(out.String(), "LEVEL: SMOKE marks a mock/synthetic check") {
		t.Fatalf("help must explain LEVEL SMOKE, got:\n%s", out.String())
	}
}

func TestBenchmarksLevelLabelsAreDistinct(t *testing.T) {
	if benchLevelLabel(benchcatalog.LevelSmoke) != "SMOKE" || benchLevelLabel(benchcatalog.LevelServing) != "serving" || benchLevelLabel(benchcatalog.LevelE2E) != "e2e" {
		t.Fatal("level labels drifted")
	}
}
