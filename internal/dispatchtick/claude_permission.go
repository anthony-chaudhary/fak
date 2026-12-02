package dispatchtick

import (
	"encoding/json"
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/claudeprofile"
)

// Seams for the Claude permission posture of a headless launch. Tests swap in a
// temp operator config dir and a buffer; production reads the process environment
// and logs the report to stderr.
var (
	claudePermissionGetenv func(string) string = os.Getenv
	claudePermissionStderr io.Writer           = os.Stderr
)

// claudePermissionPlan resolves the permission posture for one claude -p launch.
// An error means the launch must not start.
func claudePermissionPlan() (claudeprofile.Plan, error) {
	return claudeprofile.ForLaunch(claudeprofile.LaunchOptions{
		Launcher: "dispatchtick",
		Getenv:   claudePermissionGetenv,
		Stderr:   claudePermissionStderr,
	})
}

// withPermissions folds the plan's permissions block into the single --settings
// JSON the launch carries, because Claude Code reads only one --settings flag.
func withPermissions(settings string, perms map[string]any) (string, error) {
	if len(perms) == 0 {
		return settings, nil
	}
	merged := map[string]any{}
	if settings != "" {
		if err := json.Unmarshal([]byte(settings), &merged); err != nil {
			return "", err
		}
	}
	merged["permissions"] = perms
	raw, err := json.Marshal(merged)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}
