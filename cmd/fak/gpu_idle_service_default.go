package main

import (
	"os"
	"runtime"
	"strings"
	"time"
)

// gpuIdleRuntimeEvidence contains only the process facts needed to distinguish
// the managed default LaunchAgent from a standalone `fak up`. Requiring every
// fact avoids changing policy for custom launchd jobs or inherited/spoofed
// environment variables outside a direct launchd child.
type gpuIdleRuntimeEvidence struct {
	GOOS           string
	XPCServiceName string
	ManagedLabel   string
	ParentPID      int
}

func currentGPUIdleExitDefault() time.Duration {
	if runtime.GOOS != "darwin" {
		return standaloneGPUIdleExit
	}
	name := os.Getenv("XPC_SERVICE_NAME")
	if name == "" {
		return standaloneGPUIdleExit
	}
	return resolveGPUIdleExitDefault(gpuIdleRuntimeEvidence{
		GOOS:           runtime.GOOS,
		XPCServiceName: name,
		ManagedLabel:   strings.TrimSpace(os.Getenv("FAK_UP_SERVICE_LABEL")),
		ParentPID:      os.Getppid(),
	})
}

// resolveGPUIdleExitDefault disables the implicit idle-exit governor under the
// configured managed macOS LaunchAgent.
func resolveGPUIdleExitDefault(evidence gpuIdleRuntimeEvidence) time.Duration {
	label := evidence.ManagedLabel
	if label == "" {
		label = upServiceDefaultLabel
	}
	if evidence.GOOS == "darwin" &&
		evidence.XPCServiceName == label &&
		evidence.ParentPID == 1 {
		return 0
	}
	return standaloneGPUIdleExit
}
