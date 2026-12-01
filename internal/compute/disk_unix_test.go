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

	// Free space on a shared CI runner moves between statfs calls, and a transient
	// change can even revert before the closing read, so an endpoint-stable bracket
	// does not prove DiskInfo saw the same value. Retry until DiskInfo lands inside
	// the Bavail bracket; only the final attempt fails, and then only when the value
	// is outside the bracket by more than a small churn slack or equals Bfree.
	const attempts = 10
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
		if before.Bfree != before.Bavail && before.Bfree == after.Bfree {
			reservedInclusive := uint64ToCapInt64(uint64(before.Bfree) * uint64(before.Bsize))
			if available == reservedInclusive {
				t.Fatalf("DiskInfo exposed Bfree %d instead of caller-available Bavail [%d, %d]", reservedInclusive, lo, hi)
			}
		}
		if available >= lo && available <= hi {
			return
		}
		if attempt < attempts {
			continue
		}
		// Churn slack: a few MiB of runner writes, but always well under the
		// root-reserved gap so reporting Bfree instead of Bavail still fails.
		slack := uint64ToCapInt64(uint64(64) * uint64(before.Bsize))
		if before.Bfree > before.Bavail {
			if gap := uint64ToCapInt64((uint64(before.Bfree) - uint64(before.Bavail)) * uint64(before.Bsize) / 4); gap < slack {
				slack = gap
			}
		}
		if available < lo-slack || available > hi+slack {
			t.Fatalf("DiskInfo available = %d, outside the caller-available Bavail bracket [%d, %d] (slack %d) after %d attempts", available, lo, hi, slack, attempts)
		}
		return
	}
}
