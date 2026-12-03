package agent

import (
	"testing"
	"time"
)

// TestResolveFirstTokenWatchdogCPUOffloadExperts pins the host-bound prefill rule: an
// in-kernel chat whose routed experts are CPU-offloaded/streamed on a device backend is
// prefill-bound by the host exactly like a CPU-backend chat, so absent an explicit [5s, 600s]
// override it resolves the same CPUBackendFirstTokenWatchdogTimeout under a distinct source;
// an explicit override wins and a plain device chat keeps the 60s default.
func TestResolveFirstTokenWatchdogCPUOffloadExperts(t *testing.T) {
	tests := []struct {
		name       string
		explicit   time.Duration
		cpu        bool
		offload    bool
		wantWindow time.Duration
		wantSource FirstTokenWatchdogSource
	}{
		{name: "offload on device backend", offload: true, wantWindow: CPUBackendFirstTokenWatchdogTimeout, wantSource: FirstTokenWatchdogSourceCPUOffloadExperts},
		{name: "plain device backend", wantWindow: 60 * time.Second, wantSource: FirstTokenWatchdogSourceDefault},
		{name: "cpu backend wins source over offload", cpu: true, offload: true, wantWindow: CPUBackendFirstTokenWatchdogTimeout, wantSource: FirstTokenWatchdogSourceCPUBackend},
		{name: "explicit wins over offload default", explicit: 120 * time.Second, offload: true, wantWindow: 120 * time.Second, wantSource: FirstTokenWatchdogSourceExplicit},
		{name: "out-of-band explicit ignored on offload", explicit: 601 * time.Second, offload: true, wantWindow: CPUBackendFirstTokenWatchdogTimeout, wantSource: FirstTokenWatchdogSourceCPUOffloadExperts},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotWindow, gotSource := ResolveFirstTokenWatchdogExplicitHostBound(tt.explicit, tt.cpu, tt.offload)
			if gotWindow != tt.wantWindow || gotSource != tt.wantSource {
				t.Fatalf("ResolveFirstTokenWatchdogExplicitHostBound(%s, cpu=%v, offload=%v) = (%s, %q), want (%s, %q)", tt.explicit, tt.cpu, tt.offload, gotWindow, gotSource, tt.wantWindow, tt.wantSource)
			}
		})
	}
	if FirstTokenWatchdogSourceCPUOffloadExperts == FirstTokenWatchdogSourceCPUBackend {
		t.Fatal("cpu-offload-experts source must be distinct from the cpu-backend source")
	}

	if got, src := ResolveFirstTokenWatchdogHostBound(false, true); got != CPUBackendFirstTokenWatchdogTimeout || src != FirstTokenWatchdogSourceCPUOffloadExperts {
		t.Fatalf("ResolveFirstTokenWatchdogHostBound(false, true) = (%s, %q)", got, src)
	}
}
