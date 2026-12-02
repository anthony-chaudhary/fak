//go:build linux

package hostiq

import (
	"os"
	"runtime"

	"golang.org/x/sys/unix"
)

// pinEnabled turns off with FAK_HOSTIQ_NOPIN=1.
var pinEnabled = os.Getenv("FAK_HOSTIQ_NOPIN") != "1"

// pinThread locks the calling goroutine to its OS thread and pins that thread to
// one CPU. Failure is ignored: the pool still runs, unpinned.
func pinThread(cpu int) {
	runtime.LockOSThread()
	var set unix.CPUSet
	set.Set(cpu)
	_ = unix.SchedSetaffinity(0, &set)
}
