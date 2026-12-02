package claudeprofile

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// Environment variables an operator uses to choose a posture for one launch.
// The env wins over a launcher default so a posture can be pinned per run
// without editing code.
const (
	EnvProfile      = "FAK_CLAUDE_PERMISSION_PROFILE"
	EnvBypassReason = "FAK_CLAUDE_BYPASS_REASON"
	// ProfileBypass is the env-only name for Worker().WithBypass(reason). It is
	// not in Names(): bypass is an opt-in, never a named default.
	ProfileBypass = "bypass"
)

// LaunchOptions is what a launcher tells ForLaunch about one child launch.
// Getenv and ManagedPaths exist for hermetic tests; nil means the host's.
type LaunchOptions struct {
	// Launcher prefixes every report line, e.g. "fak-spawn".
	Launcher string
	// ProjectDir is the cwd the child runs in; its .claude layers are read.
	ProjectDir string
	// ChildUserDir is the CLAUDE_CONFIG_DIR the launcher points the child at.
	// When it differs from the operator's user dir, the operator's user layer
	// is excluded: its deny, ask and bypass ban carry over, its allow and
	// defaultMode do not.
	ChildUserDir string
	// ExplicitBypassFlag names an operator-passed flag that asks for bypass,
	// e.g. "--dangerously-skip-permissions". Passing it is the opt-in.
	ExplicitBypassFlag string
	// ExplicitMode is a --permission-mode the operator passed explicitly. It must
	// match the resolved mode; a mismatch refuses the launch rather than letting
	// one of the two silently win.
	ExplicitMode string
	// Default is used when FAK_CLAUDE_PERMISSION_PROFILE is unset. Zero value
	// keeps the built-in rule.
	Default      Profile
	ManagedPaths []string
	Getenv       func(string) string
	// Stderr receives the report: the logged record of the effective posture.
	Stderr io.Writer
}

// ForLaunch resolves the launch posture, writes its report to o.Stderr, and
// returns the plan with its Err. Callers must not start the child on error.
//
// Selection, first match wins:
//  1. An explicit bypass flag is the opt-in: Worker bypass with reason "flag
//     <name>". A named FAK_CLAUDE_PERMISSION_PROFILE that is not bypass
//     conflicts with it and fails.
//  2. FAK_CLAUDE_PERMISSION_PROFILE: "bypass" takes FAK_CLAUDE_BYPASS_REASON as
//     its reason (empty fails preflight); any other name must be a profile.
//  3. o.Default, when set.
//  4. The operator's own user settings with defaultMode=bypassPermissions: that
//     file is the logged opt-in, so the reason names its path.
//  5. Worker.
//
// No launcher-side default can produce bypass. Only the operator's own file,
// an explicit flag, or an explicit env name can.
func ForLaunch(o LaunchOptions) (Plan, error) {
	getenv := o.Getenv
	if getenv == nil {
		getenv = os.Getenv
	}
	launcher := o.Launcher
	if launcher == "" {
		launcher = "claude"
	}
	managed := o.ManagedPaths
	if managed == nil {
		managed = managedPaths()
	}

	operatorDir := operatorUserDir(getenv)
	operatorPath := ""
	if operatorDir != "" {
		operatorPath = filepath.Join(operatorDir, "settings.json")
	}
	op, opFound, opErr := readOptionalLayer(SourceUser, operatorPath)

	childDir := strings.TrimSpace(o.ChildUserDir)
	isolated := childDir != "" && (operatorDir == "" || filepath.Clean(childDir) != filepath.Clean(operatorDir))
	userDir := operatorDir
	if isolated {
		userDir = childDir
	}
	layers, findings := LoadLayers(Env{UserDir: userDir, ProjectDir: o.ProjectDir, ManagedPaths: managed})
	if isolated {
		// The operator's file is still read: its deny and bypass ban must hold
		// for the child, so an unreadable file fails closed.
		switch {
		case opErr != nil:
			findings = append(findings, unreadable(SourceUser, operatorPath, opErr))
		case opFound:
			op.Excluded = true
			layers = append(layers, op)
		}
	}

	explicitBypass := strings.TrimSpace(o.ExplicitBypassFlag)
	explicitMode := strings.TrimSpace(o.ExplicitMode)
	if explicitBypass == "" && explicitMode == ModeBypass {
		explicitBypass = "--permission-mode " + ModeBypass
	}
	if explicitMode == ModeBypass {
		explicitMode = ""
	}

	envSel := strings.TrimSpace(getenv(EnvProfile))
	var selected Profile
	var how string
	var selectFindings []Finding
	switch {
	case explicitBypass != "":
		selected, how = Worker().WithBypass("flag "+explicitBypass), "explicit flag "+explicitBypass
		if envSel != "" && envSel != ProfileBypass {
			selectFindings = append(selectFindings, Finding{
				Severity: Error, Code: "explicit_flag_conflict",
				Detail: fmt.Sprintf("%s=%q conflicts with explicit %s", EnvProfile, envSel, explicitBypass),
			})
		}
	case envSel == ProfileBypass:
		selected, how = Worker().WithBypass(getenv(EnvBypassReason)), EnvProfile
	case envSel != "":
		p, ok := Lookup(envSel)
		if !ok {
			selected, how = Worker(), EnvProfile
			selectFindings = append(selectFindings, Finding{
				Severity: Error, Code: "unknown_profile",
				Detail: fmt.Sprintf("%s=%q is not a profile (known: %s, %s)", EnvProfile, envSel, strings.Join(Names(), ", "), ProfileBypass),
			})
		} else {
			selected, how = p, EnvProfile
		}
	case o.Default.Name != "":
		selected, how = o.Default, "launcher default"
	case opFound && opErr == nil && op.DefaultMode == ModeBypass:
		// The operator's own file is the logged opt-in. It applies to an isolated
		// child too: only its deny and ask carry over, never its mode.
		selected = Worker().WithBypass(fmt.Sprintf("operator user settings defaultMode=bypassPermissions (%s)", operatorPath))
		how = "operator settings"
	default:
		selected, how = Worker(), "launcher default"
	}

	plan := ResolveLayers(selected, layers)
	if explicitMode != "" && explicitMode != plan.Mode {
		selectFindings = append(selectFindings, Finding{
			Severity: Error, Code: "explicit_mode_conflict",
			Detail: fmt.Sprintf("explicit --permission-mode %s conflicts with resolved mode %s (profile %s)", explicitMode, plan.Mode, selected.Name),
		})
	}
	head := append([]Finding{{Severity: Info, Code: "profile_selected", Detail: fmt.Sprintf("%s via %s", selected.Name, how)}}, selectFindings...)
	plan.Findings = append(append(findings, head...), plan.Findings...)

	if o.Stderr != nil {
		for _, line := range strings.Split(plan.Report(), "\n") {
			fmt.Fprintf(o.Stderr, "%s: %s\n", launcher, line)
		}
	}
	return plan, plan.Err()
}

// operatorUserDir is HostEnv's user-dir rule read through getenv, so tests can
// stand in for the operator's environment.
func operatorUserDir(getenv func(string) string) string {
	home := getenv("HOME")
	if runtime.GOOS == "windows" {
		home = getenv("USERPROFILE")
	}
	return defaultUserDir(getenv("CLAUDE_CONFIG_DIR"), home)
}

// readOptionalLayer reports found=false for a missing file or an empty path. A
// present but unreadable file returns found=true with the error.
func readOptionalLayer(src Source, path string) (Layer, bool, error) {
	if path == "" {
		return Layer{}, false, nil
	}
	layer, err := readLayer(src, path)
	if errors.Is(err, fs.ErrNotExist) {
		return Layer{}, false, nil
	}
	if err != nil {
		return Layer{}, true, err
	}
	return layer, true, nil
}
