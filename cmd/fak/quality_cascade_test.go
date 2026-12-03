package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/quality"
)

func TestRunQualityCascadeCleanAndWarm(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runQualityCascade(&stdout, &stderr, []string{"--cache-warm", "--json"})
	if code != 0 {
		t.Fatalf("expected exit 0, got %d (stderr=%s)", code, stderr.String())
	}
	var report quality.CascadeReport
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("unmarshal report: %v", err)
	}
	if !report.Pass || report.Inconclusive {
		t.Fatalf("expected clean pass, got %+v", report)
	}
	if report.StopReason != "certified_parity" {
		t.Fatalf("expected certified_parity, got %q", report.StopReason)
	}
	if report.Efficiency.CacheHits == 0 {
		t.Fatalf("expected cache hits with --cache-warm, got %+v", report.Efficiency)
	}
	if report.Efficiency.SpeedupX <= 1000 {
		t.Fatalf("expected >1000x speedup, got %.2fx", report.Efficiency.SpeedupX)
	}
}

func TestRunQualityCascadeInjectModes(t *testing.T) {
	for _, tc := range []struct {
		inject   string
		wantRung string
	}{
		{"decode", "deterministic"},
		{"stop", "deterministic"},
		{"report", "logit-oracle"},
	} {
		t.Run(tc.inject, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := runQualityCascade(&stdout, &stderr, []string{"--inject", tc.inject, "--json"})
			if code != 1 {
				t.Fatalf("expected exit 1 for inject=%s, got %d (stderr=%s)", tc.inject, code, stderr.String())
			}
			var report quality.CascadeReport
			if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
				t.Fatalf("unmarshal report: %v", err)
			}
			if report.Pass || report.StopReason != "defect_caught" || report.StoppedAtRung != tc.wantRung {
				t.Fatalf("unexpected report: %+v", report)
			}
		})
	}
}

func TestRunQualityCascadeHumanAndUsageError(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := runQualityCascade(&stdout, &stderr, nil); code != 0 {
		t.Fatalf("expected exit 0, got %d (stderr=%s)", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "PASS  cascade (certified_parity)") || !strings.Contains(stdout.String(), "speedup=") {
		t.Fatalf("unexpected human output:\n%s", stdout.String())
	}

	stdout.Reset()
	stderr.Reset()
	if code := runQualityCascade(&stdout, &stderr, []string{"--inject", "bogus"}); code != 2 {
		t.Fatalf("expected exit 2 on invalid --inject, got %d", code)
	}
}
