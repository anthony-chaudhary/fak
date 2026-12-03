package model

import (
	"bytes"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func fastPathHostFallbackCount(stage string) uint64 {
	for _, c := range compute.HostFallbackCounts() {
		if c.Stage == stage {
			return c.Count
		}
	}
	return 0
}

// captureFastPathFallback redirects the one-line notice and resets the once-per-stage
// latch, so each case sees its own first log.
func captureFastPathFallback(t *testing.T) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	oldOut := fastPathFallbackOut
	fastPathFallbackOut = &buf
	resetFastPathFallbackLatch := func() {
		fastPathFallbackLogged.mu.Lock()
		fastPathFallbackLogged.seen = nil
		fastPathFallbackLogged.mu.Unlock()
	}
	resetFastPathFallbackLatch()
	t.Cleanup(func() {
		fastPathFallbackOut = oldOut
		resetFastPathFallbackLatch()
	})
	return &buf
}

func TestQwen35PrefillTokenLoopSilentFallback(t *testing.T) {
	cfg := qwen35HybridTestCfg()
	const promptLen = 64
	const stage = stageQwen35PrefillTokenLoop

	t.Setenv("FAK_QWEN35_PREFILL_TOKEN_LOOP", "")
	base := qwen35HybridPrefillArchOK(cfg, promptLen)
	if !base {
		t.Fatal("test config must take the batched hybrid prefill when the knob is unset")
	}

	for _, tc := range []struct {
		value  string
		forced bool
		reason string
	}{
		{"0", false, ""},
		{"false", false, ""},
		{"off", false, ""},
		{"no", false, ""},
		{"  OFF  ", false, ""},
		{"1", true, "env_forced"},
		{"TRUE", true, "env_forced"},
		{" on ", true, "env_forced"},
		{"yes", true, "env_forced"},
		{"bogus", true, "unrecognized_value"},
	} {
		t.Run(tc.value, func(t *testing.T) {
			buf := captureFastPathFallback(t)
			t.Setenv("FAK_QWEN35_PREFILL_TOKEN_LOOP", tc.value)
			before := fastPathHostFallbackCount(stage)

			got := qwen35HybridPrefillArchOK(cfg, promptLen)

			if got == tc.forced {
				t.Fatalf("value %q: batched gate = %v, want %v", tc.value, got, !tc.forced)
			}
			delta := fastPathHostFallbackCount(stage) - before
			if !tc.forced {
				if got != base {
					t.Fatalf("value %q: off value must match knob-unset route", tc.value)
				}
				if delta != 0 || buf.Len() != 0 {
					t.Fatalf("value %q: off value must not count or log, delta=%d log=%q", tc.value, delta, buf.String())
				}
				return
			}
			if delta != 1 {
				t.Fatalf("value %q: forced token loop must count once, delta=%d", tc.value, delta)
			}
			wantLine := "fak: fast-path fallback stage=" + stage + " reason=" + tc.reason + ":"
			if !strings.Contains(buf.String(), wantLine) {
				t.Fatalf("value %q: log %q lacks %q", tc.value, buf.String(), wantLine)
			}
			qwen35HybridPrefillArchOK(cfg, promptLen)
			if n := strings.Count(buf.String(), "fast-path fallback"); n != 1 {
				t.Fatalf("value %q: notice must log once per process, got %d lines", tc.value, n)
			}
			if d := fastPathHostFallbackCount(stage) - before; d != 2 {
				t.Fatalf("value %q: every forced call counts, delta=%d want 2", tc.value, d)
			}
		})
	}
}

func TestGDNBatchedSilentFallback(t *testing.T) {
	const stage = stageQwen35GDNBatchedUnrecognized
	for _, tc := range []struct {
		value          string
		on, recognized bool
	}{
		{"1", true, true},
		{"true", true, true},
		{"True", true, true},
		{"TRUE", true, true},
		{"on", true, true},
		{"ON", true, true},
		{"0", false, true},
		{"false", false, true},
		{"off", false, true},
		{"no", false, true},
		{"", false, true},
		{"yes", false, false},
		{"enable", false, false},
		{" 1", false, false},
		{"2", false, false},
	} {
		t.Run(tc.value, func(t *testing.T) {
			on, recognized := parseGDNBatchedPrefill(tc.value)
			if on != tc.on || recognized != tc.recognized {
				t.Fatalf("parse(%q) = (%v,%v), want (%v,%v)", tc.value, on, recognized, tc.on, tc.recognized)
			}

			buf := captureFastPathFallback(t)
			t.Setenv("FAK_GDN_BATCHED", tc.value)
			before := fastPathHostFallbackCount(stage)

			if got := initGDNBatchedPrefill(); got != tc.on {
				t.Fatalf("initGDNBatchedPrefill(%q) = %v, want %v", tc.value, got, tc.on)
			}
			delta := fastPathHostFallbackCount(stage) - before
			if tc.recognized || tc.value == "" {
				if delta != 0 || buf.Len() != 0 {
					t.Fatalf("value %q must not count or log, delta=%d log=%q", tc.value, delta, buf.String())
				}
				return
			}
			if delta != 1 {
				t.Fatalf("unrecognized %q must count once, delta=%d", tc.value, delta)
			}
			wantLine := "fak: fast-path fallback stage=" + stage + " reason=unrecognized_value:"
			if !strings.Contains(buf.String(), wantLine) {
				t.Fatalf("log %q lacks %q", buf.String(), wantLine)
			}
		})
	}
}

func TestQwen35PrefillTokenLoopSilentFallbackIgnoresNonHybrid(t *testing.T) {
	t.Setenv("FAK_QWEN35_PREFILL_TOKEN_LOOP", "1")
	var cfg Config
	if cfg.IsQwen35Hybrid() {
		t.Fatal("zero Config must not be a Qwen3.5 hybrid")
	}
	before := fastPathHostFallbackCount(stageQwen35PrefillTokenLoop)
	if qwen35HybridPrefillArchOK(cfg, 4096) {
		t.Fatal("forced token loop must keep the gate closed")
	}
	if d := fastPathHostFallbackCount(stageQwen35PrefillTokenLoop) - before; d != 0 {
		t.Fatalf("a non-hybrid model loses no fast path to the knob, delta=%d want 0", d)
	}
}
