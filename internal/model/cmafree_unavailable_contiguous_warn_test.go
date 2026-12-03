package model

import "testing"

func TestEffectiveAvailableKBCountsCmaFreeUnavailable(t *testing.T) {
	meminfo := `
MemTotal:       32768000 kB
MemFree:         4000000 kB
MemAvailable:   16000000 kB
CmaTotal:        2097152 kB
CmaFree:         1500000 kB
`
	snap, err := ParseProcMemInfo(meminfo)
	if err != nil {
		t.Fatalf("unexpected parse error: %v", err)
	}
	got := EffectiveAvailableKB(snap)
	want := int64(14500000)
	if got != want {
		t.Fatalf("got effective available %d KiB, want %d KiB", got, want)
	}

	clamped := EffectiveAvailableKB(MemInfoSnapshot{MemAvailableKB: 100, CmaFreeKB: 500})
	if clamped != 0 {
		t.Fatalf("expected clamped 0, got %d", clamped)
	}
}

func TestParseContiguousWarnThresholds(t *testing.T) {
	th, err := ParseContiguousWarnThresholds("512MiB,256MiB")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if th.WarnBytes != 512*1024*1024 || th.CriticalBytes != 256*1024*1024 {
		t.Fatalf("unexpected thresholds: %+v", th)
	}
	if th.Evaluate(600*1024*1024) != ContiguousLevelOK {
		t.Fatalf("expected OK")
	}
	if th.Evaluate(400*1024*1024) != ContiguousLevelWarn {
		t.Fatalf("expected WARN")
	}
	if th.Evaluate(128*1024*1024) != ContiguousLevelCritical {
		t.Fatalf("expected CRITICAL")
	}

	keyed, err := ParseContiguousWarnThresholds("critical=1G,warn=2GiB")
	if err != nil {
		t.Fatalf("unexpected error on keyed form: %v", err)
	}
	if keyed.WarnBytes != 2*1024*1024*1024 || keyed.CriticalBytes != 1024*1024*1024 {
		t.Fatalf("unexpected keyed thresholds: %+v", keyed)
	}

	for _, bad := range []string{"", "100MiB,200MiB", "warn=100MiB,unknown=10MiB", "abc", "1,2,3"} {
		if _, err := ParseContiguousWarnThresholds(bad); err == nil {
			t.Fatalf("expected error for %q", bad)
		}
	}
}
