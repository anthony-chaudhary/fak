package main

import (
	"flag"
	"testing"
	"time"
)

func TestGPUIdleExitDefault(t *testing.T) {
	managed := gpuIdleRuntimeEvidence{
		GOOS:           "darwin",
		XPCServiceName: upServiceDefaultLabel,
		ParentPID:      1,
	}
	const currentDefault = 2 * time.Minute

	tests := []struct {
		name     string
		evidence gpuIdleRuntimeEvidence
		want     time.Duration
	}{
		{name: "managed implicit default is off", evidence: managed, want: 0},
		{name: "standalone darwin keeps default", evidence: gpuIdleRuntimeEvidence{GOOS: "darwin", ParentPID: 812}, want: currentDefault},
		{name: "label without launchd parent is insufficient", evidence: gpuIdleRuntimeEvidence{GOOS: "darwin", XPCServiceName: upServiceDefaultLabel, ParentPID: 812}, want: currentDefault},
		{name: "pid one without label is insufficient", evidence: gpuIdleRuntimeEvidence{GOOS: "darwin", ParentPID: 1}, want: currentDefault},
		{name: "configured custom managed label disables default", evidence: gpuIdleRuntimeEvidence{GOOS: "darwin", XPCServiceName: "com.example.fak-up", ManagedLabel: "com.example.fak-up", ParentPID: 1}, want: 0},
		{name: "unconfigured custom launchagent keeps default", evidence: gpuIdleRuntimeEvidence{GOOS: "darwin", XPCServiceName: "com.example.fak-up", ParentPID: 1}, want: currentDefault},
		{name: "linux lookalike keeps default", evidence: gpuIdleRuntimeEvidence{GOOS: "linux", XPCServiceName: upServiceDefaultLabel, ParentPID: 1}, want: currentDefault},
		{name: "windows lookalike keeps default", evidence: gpuIdleRuntimeEvidence{GOOS: "windows", XPCServiceName: upServiceDefaultLabel, ParentPID: 1}, want: currentDefault},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := resolveGPUIdleExitDefault(tc.evidence); got != tc.want {
				t.Fatalf("resolveGPUIdleExitDefault(%+v) = %s, want %s", tc.evidence, got, tc.want)
			}
		})
	}
	for _, tc := range []struct {
		name string
		arg  string
		want time.Duration
	}{
		{name: "explicit positive", arg: "37s", want: 37 * time.Second},
		{name: "explicit zero", arg: "0", want: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fs := flag.NewFlagSet("up", flag.ContinueOnError)
			idle := fs.Duration("gpu-idle-exit", resolveGPUIdleExitDefault(managed), "")
			if err := fs.Parse([]string{"--gpu-idle-exit", tc.arg}); err != nil {
				t.Fatal(err)
			}
			if *idle != tc.want {
				t.Fatalf("parsed idle exit = %s, want %s", *idle, tc.want)
			}
		})
	}

}
