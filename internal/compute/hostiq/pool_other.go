//go:build !linux

package hostiq

// pinEnabled is false off Linux: workers are not pinned.
var pinEnabled = false

// pinThread is a no-op where thread affinity is not wired up.
func pinThread(int) {}
