package resumeactuator

import (
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/claudeprofile"
)

// Host is the environment a Claude launch plan reads. Tests replace it to stay
// off the operator's real ~/.claude and enterprise managed settings.
var Host = PermissionHost{Getenv: os.Getenv, Stderr: os.Stderr}

// PermissionHost supplies the selectors, managed-settings paths and report sink
// for one resolved Claude launch.
type PermissionHost struct {
	Getenv       func(string) string
	Stderr       io.Writer
	ManagedPaths []string
}

// ClaudeLaunchPlan resolves the permission posture for a Claude child started in
// projectDir. childUserDir is the CLAUDE_CONFIG_DIR the caller points the child
// at; empty means the operator's own. def is the launcher's default; the zero
// value keeps claudeprofile's built-in worker posture.
func ClaudeLaunchPlan(launcher, projectDir, childUserDir string, def claudeprofile.Profile) (claudeprofile.Plan, error) {
	return claudeprofile.ForLaunch(claudeprofile.LaunchOptions{
		Launcher:     launcher,
		ProjectDir:   projectDir,
		ChildUserDir: childUserDir,
		Default:      def,
		ManagedPaths: Host.ManagedPaths,
		Getenv:       Host.Getenv,
		Stderr:       Host.Stderr,
	})
}
