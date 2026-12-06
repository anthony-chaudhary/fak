//go:build !windows

package fakpack

import "syscall"

func testProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	return syscall.Kill(pid, 0) == nil
}
