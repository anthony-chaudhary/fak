//go:build windows

package main

import "testing"

func TestWindowsServiceMagicDefaults(t *testing.T) {
	if windowsServiceStopTimeout != defaultWindowsServiceStopTimeout {
		t.Fatalf("windowsServiceStopTimeout = %v, want %v", windowsServiceStopTimeout, defaultWindowsServiceStopTimeout)
	}
	if windowsServiceStopPollInterval != defaultWindowsServiceStopPollInterval {
		t.Fatalf("windowsServiceStopPollInterval = %v, want %v", windowsServiceStopPollInterval, defaultWindowsServiceStopPollInterval)
	}
	if len(windowsServiceRecoveryActions) != 3 {
		t.Fatalf("recovery actions len = %d, want 3", len(windowsServiceRecoveryActions))
	}
	if windowsServiceRecoveryActions[0].Delay != windowsServiceRecoveryDelayFirst ||
		windowsServiceRecoveryActions[1].Delay != windowsServiceRecoveryDelaySecond ||
		windowsServiceRecoveryActions[2].Delay != windowsServiceRecoveryDelaySubsequent {
		t.Fatalf("unexpected recovery delays: %+v", windowsServiceRecoveryActions)
	}
}
