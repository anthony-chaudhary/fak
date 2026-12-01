//go:build darwin || linux

package compute

import (
	"syscall"
	"testing"
)

func TestDiskInfoReportsCallerAvailableBytes(t *testing.T) {
	path := t.TempDir()
	statfs := func() syscall.Statfs_t {
		t.Helper()
		var stat syscall.Statfs_t
		if err := syscall.Statfs(path, &stat); err != nil {
			t.Fatalf("statfs: %v", err)
		}
		return stat
	}
	if stat := statfs(); stat.Blocks == 0 || stat.Bsize == 0 {
		t.Skip("filesystem does not report block capacity")
	}

	// Free space on a shared CI runner moves between two statfs calls, so bracket
	// DiskInfo with a reading on each side. A stable bracket demands exact
	// equality; if the filesystem never holds still, DiskInfo must still report a
	// value inside the bracket (never Bfree, never a stale or invented number).
	const attempts = 5
	for attempt := 1; ; attempt++ {
		before := statfs()
		total, available, known := DiskInfo(path)
		after := statfs()
		if !known {
			t.Fatal("DiskInfo returned unknown for an accessible temporary directory")
		}
		wantTotal := uint64ToCapInt64(uint64(before.Blocks) * uint64(before.Bsize))
		if total != wantTotal {
			t.Fatalf("DiskInfo total = %d, want %d", total, wantTotal)
		}
		lo := uint64ToCapInt64(uint64(before.Bavail) * uint64(before.Bsize))
		hi := uint64ToCapInt64(uint64(after.Bavail) * uint64(after.Bsize))
		if lo > hi {
			lo, hi = hi, lo
		}
		stable := before.Bavail == after.Bavail && before.Bfree == after.Bfree
		if stable {
			if available != lo {
				t.Fatalf("DiskInfo available = %d, want caller-available Bavail bytes %d", available, lo)
			}
			if before.Bfree != before.Bavail {
				reservedInclusive := uint64ToCapInt64(uint64(before.Bfree) * uint64(before.Bsize))
				if available == reservedInclusive {
					t.Fatalf("DiskInfo exposed Bfree %d instead of caller-available Bavail %d", reservedInclusive, lo)
				}
			}
			return
		}
		if attempt == attempts {
			if available < lo || available > hi {
				t.Fatalf("DiskInfo available = %d, outside the caller-available Bavail bracket [%d, %d]", available, lo, hi)
			}
			return
		}
	}
}
