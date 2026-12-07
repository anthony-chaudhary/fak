//go:build !windows

package main

// runDispatchWindowlessSpawnHelper is the Windows-only subprocess helper body
// (see dispatch_tick_windowless_test.go). The untagged subprocess dispatcher in
// test_helpers_dispatch_test.go references it on every GOOS, so off Windows it is a
// no-op. The env gate that selects it is only ever set by the Windows-only witness,
// so this stub is never reached in practice.
func runDispatchWindowlessSpawnHelper() {}
