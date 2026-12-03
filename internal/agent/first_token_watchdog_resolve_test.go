package agent

import (
	"testing"
	"time"
)

// TestResolveFirstTokenWatchdog pins the backend-aware first-token resolution rule (#13608): an
// explicit in-band [5s, 600s] duration wins with FirstTokenWatchdogSourceExplicit, a CPU-backend
// chat otherwise defaults to the 600s band ceiling, every other backend keeps the 60s default,
// and out-of-band or non-positive values fall back to the applicable backend default.
func TestResolveFirstTokenWatchdog(t *testing.T) {
	tests := []struct {
		name       string
		explicit   time.Duration
		cpu        bool
		wantWindow time.Duration
		wantSource FirstTokenWatchdogSource
	}{
		{name: "cpu backend default", cpu: true, wantWindow: 600 * time.Second, wantSource: FirstTokenWatchdogSourceCPUBackend},
		{name: "non-cpu backend default", cpu: false, wantWindow: 60 * time.Second, wantSource: FirstTokenWatchdogSourceDefault},
		{name: "explicit wins over cpu default", explicit: 90 * time.Second, cpu: true, wantWindow: 90 * time.Second, wantSource: FirstTokenWatchdogSourceExplicit},
		{name: "explicit wins over plain default", explicit: 300 * time.Second, cpu: false, wantWindow: 300 * time.Second, wantSource: FirstTokenWatchdogSourceExplicit},
		{name: "explicit band floor honored", explicit: 5 * time.Second, cpu: true, wantWindow: 5 * time.Second, wantSource: FirstTokenWatchdogSourceExplicit},
		{name: "explicit band ceiling honored", explicit: 600 * time.Second, cpu: false, wantWindow: 600 * time.Second, wantSource: FirstTokenWatchdogSourceExplicit},
		{name: "explicit below band ignored on cpu", explicit: 4 * time.Second, cpu: true, wantWindow: 600 * time.Second, wantSource: FirstTokenWatchdogSourceCPUBackend},
		{name: "explicit below band ignored off cpu", explicit: 4 * time.Second, cpu: false, wantWindow: 60 * time.Second, wantSource: FirstTokenWatchdogSourceDefault},
		{name: "explicit above band ignored off cpu", explicit: 601 * time.Second, cpu: false, wantWindow: 60 * time.Second, wantSource: FirstTokenWatchdogSourceDefault},
		{name: "explicit above band ignored on cpu", explicit: 601 * time.Second, cpu: true, wantWindow: 600 * time.Second, wantSource: FirstTokenWatchdogSourceCPUBackend},
		{name: "negative explicit ignored on cpu", explicit: -5 * time.Second, cpu: true, wantWindow: 600 * time.Second, wantSource: FirstTokenWatchdogSourceCPUBackend},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotWindow, gotSource := ResolveFirstTokenWatchdog(tt.explicit, tt.cpu)
			if gotWindow != tt.wantWindow || gotSource != tt.wantSource {
				t.Fatalf("ResolveFirstTokenWatchdog(%s, cpu=%v) = (%s, %q), want (%s, %q)", tt.explicit, tt.cpu, gotWindow, gotSource, tt.wantWindow, tt.wantSource)
			}
		})
	}
}

// TestResolveFirstTokenWatchdogPlannerFieldAndDefaults proves the planner's FirstTokenTimeout
// field drives first-token resolution while the backend-blind FirstTokenWatchdogTimeout and
// inter-byte streamStallWindow remain at the 60s default.
func TestResolveFirstTokenWatchdogPlannerFieldAndDefaults(t *testing.T) {
	p := &HTTPPlanner{}
	if got, src := p.ResolveFirstTokenWatchdog(true); got != CPUBackendFirstTokenWatchdogTimeout || src != FirstTokenWatchdogSourceCPUBackend {
		t.Fatalf("unset FirstTokenTimeout, cpu: got (%s, %q)", got, src)
	}
	if got := FirstTokenWatchdogTimeout(); got != 60*time.Second {
		t.Fatalf("backend-blind FirstTokenWatchdogTimeout = %s, want 60s", got)
	}
	if got := p.streamStallWindow(); got != 60*time.Second {
		t.Fatalf("inter-byte streamStallWindow = %s, want 60s (must not follow the CPU first-token default)", got)
	}

	p.FirstTokenTimeout = 120 * time.Second
	if got, src := p.ResolveFirstTokenWatchdog(true); got != 120*time.Second || src != FirstTokenWatchdogSourceExplicit {
		t.Fatalf("FirstTokenTimeout=120s, cpu: got (%s, %q), want (2m0s, %q)", got, src, FirstTokenWatchdogSourceExplicit)
	}
	if got := p.streamStallWindow(); got != 60*time.Second {
		t.Fatalf("FirstTokenTimeout=120s must leave unset StreamStallTimeout at 60s, got %s", got)
	}
}

// TestCPUBackendFirstTokenWatchdogIsBandCeiling keeps the CPU default expressible by an explicit
// override: it must equal the StreamStallMaxTimeout ceiling, never exceed it.
func TestCPUBackendFirstTokenWatchdogIsBandCeiling(t *testing.T) {
	if CPUBackendFirstTokenWatchdogTimeout != StreamStallMaxTimeout {
		t.Fatalf("CPUBackendFirstTokenWatchdogTimeout = %s, want the %s band ceiling", CPUBackendFirstTokenWatchdogTimeout, StreamStallMaxTimeout)
	}
}
