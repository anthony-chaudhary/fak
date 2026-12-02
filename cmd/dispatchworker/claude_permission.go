package main

import (
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/claudeprofile"
)

// Seams for the Claude permission posture of a headless worker launch. Tests swap
// in a temp operator config dir and a buffer; production reads the process
// environment and logs the report to stderr.
var (
	claudePermissionGetenv func(string) string = os.Getenv
	claudePermissionStderr io.Writer           = os.Stderr
)

// claudePermissionPlan resolves the permission posture for one claude -p worker.
// An error means the worker must not start.
func claudePermissionPlan() (claudeprofile.Plan, error) {
	return claudeprofile.ForLaunch(claudeprofile.LaunchOptions{
		Launcher: "dispatchworker",
		Getenv:   claudePermissionGetenv,
		Stderr:   claudePermissionStderr,
	})
}
