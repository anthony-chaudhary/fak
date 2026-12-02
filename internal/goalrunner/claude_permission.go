package goalrunner

import (
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/claudeprofile"
)

// Seams for the Claude permission posture of a detached goal worker. Tests swap in
// a temp operator config dir and a buffer; production reads the process environment
// and logs the report to stderr.
var (
	claudePermissionGetenv func(string) string = os.Getenv
	claudePermissionStderr io.Writer           = os.Stderr
)

// claudeLaunchArgs returns the claude -p argv after the binary name, with the
// permission posture resolved by claudeprofile rather than hard-coded. childConfigDir
// is the CLAUDE_CONFIG_DIR the child runs under; when it differs from the operator's,
// the operator's deny and ask rules still hold but its allow list does not carry.
func claudeLaunchArgs(model, childConfigDir string) ([]string, error) {
	plan, err := claudeprofile.ForLaunch(claudeprofile.LaunchOptions{
		Launcher:     "goalrunner",
		ChildUserDir: childConfigDir,
		Getenv:       claudePermissionGetenv,
		Stderr:       claudePermissionStderr,
	})
	if err != nil {
		return nil, err
	}
	args := []string{"-p"}
	if model != "" {
		args = append(args, "--model", model)
	}
	return append(args, plan.CLIArgs()...), nil
}
