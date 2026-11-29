package radixkv

import (
	"errors"
	"path/filepath"
	"testing"
)

func TestSlotstreamWave3SingleInstanceGuard(t *testing.T) {
	lockPath := filepath.Join(t.TempDir(), "model.lock")
	g1, err := AcquireSingleInstanceGuard(lockPath, 1001)
	if err != nil {
		t.Fatalf("first acquire err=%v", err)
	}
	if _, err := AcquireSingleInstanceGuard(lockPath, 1002); !errors.Is(err, ErrModelProcessAlreadyActive) {
		t.Fatalf("second acquire err=%v, want ErrModelProcessAlreadyActive", err)
	}
	if err := g1.Release(); err != nil {
		t.Fatalf("release err=%v", err)
	}
	g2, err := AcquireSingleInstanceGuard(lockPath, 1002)
	if err != nil {
		t.Fatalf("acquire after release err=%v", err)
	}
	_ = g2.Release()
}
