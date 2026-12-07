package leaseref

import (
	"context"
	"os/exec"
	"testing"
	"time"
)

func TestAcquireAndAcquireFencedApplyDefaultTTL(t *testing.T) {
	if DefaultLeaseTTLSeconds <= 0 {
		t.Fatalf("DefaultLeaseTTLSeconds = %d, want > 0", DefaultLeaseTTLSeconds)
	}
	dir := t.TempDir()
	if out, err := exec.Command("git", "init", dir).CombinedOutput(); err != nil {
		t.Fatalf("git init: %v: %s", err, out)
	}
	st := NewInDir(dir)
	ctx := context.Background()
	now := time.Unix(1_700_000_000, 0).UTC()

	if _, err := st.Acquire(ctx, Record{ID: "lease-default-acquire", Holder: "h1", TreeGlobs: []string{"cmd/**"}}); err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	got, ok, err := st.Get(ctx, "lease-default-acquire")
	if err != nil || !ok {
		t.Fatalf("Get after Acquire: ok=%v err=%v", ok, err)
	}
	if got.TTLSeconds != DefaultLeaseTTLSeconds {
		t.Fatalf("Acquire TTLSeconds = %d, want %d", got.TTLSeconds, DefaultLeaseTTLSeconds)
	}

	fenced, v, err := st.AcquireFenced(ctx, Record{ID: "lease-default-fenced", Holder: "h1", TreeGlobs: []string{"cmd/**"}}, now)
	if err != nil || !v.OK {
		t.Fatalf("AcquireFenced: v=%+v err=%v", v, err)
	}
	if fenced.TTLSeconds != DefaultLeaseTTLSeconds {
		t.Fatalf("AcquireFenced TTLSeconds = %d, want %d", fenced.TTLSeconds, DefaultLeaseTTLSeconds)
	}

	explicit, v, err := st.AcquireFenced(ctx, Record{ID: "lease-explicit-fenced", Holder: "h1", TreeGlobs: []string{"cmd/**"}, TTLSeconds: 300}, now)
	if err != nil || !v.OK {
		t.Fatalf("AcquireFenced explicit: v=%+v err=%v", v, err)
	}
	if explicit.TTLSeconds != 300 {
		t.Fatalf("AcquireFenced explicit TTLSeconds = %d, want 300", explicit.TTLSeconds)
	}
}
