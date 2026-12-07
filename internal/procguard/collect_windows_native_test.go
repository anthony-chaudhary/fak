//go:build windows

package procguard

import (
	"os"
	"testing"
)

func TestCollectWindowsCPUNativeIncludesSelf(t *testing.T) {
	procs, secs, handled, errStr := collectWindowsCPUNative()
	if !handled {
		t.Fatalf("collectWindowsCPUNative must be handled on windows, err=%q", errStr)
	}
	if errStr != "" {
		t.Fatalf("collectWindowsCPUNative error = %q", errStr)
	}
	if len(procs) == 0 {
		t.Fatal("collectWindowsCPUNative returned 0 rows")
	}

	self := os.Getpid()
	for _, p := range procs {
		if p.PID != self {
			continue
		}
		if p.Threads == nil || *p.Threads <= 0 {
			t.Fatalf("self pid %d missing Threads: %+v", self, p)
		}
		if p.Handles == nil || *p.Handles <= 0 {
			t.Fatalf("self pid %d missing Handles: %+v", self, p)
		}
		if p.WSMB == nil || *p.WSMB <= 0 {
			t.Fatalf("self pid %d missing WSMB: %+v", self, p)
		}
		if p.Start == "" {
			t.Fatalf("self pid %d missing Start: %+v", self, p)
		}
		if _, ok := secs[self]; !ok {
			t.Fatalf("self pid %d missing CPU seconds entry", self)
		}
		return
	}
	t.Fatalf("self pid %d not found in %d collected processes", self, len(procs))
}
