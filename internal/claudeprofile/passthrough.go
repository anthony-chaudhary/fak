package claudeprofile

import (
	"errors"
	"strings"
)

const (
	flagPermissionMode = "--permission-mode"
	flagSkipPerms      = "--dangerously-skip-permissions"
)

// Passthrough is the permission flags found in a launcher's passthrough argv.
type Passthrough struct {
	// Mode is the value of --permission-mode, empty when absent.
	Mode string
	// Bypass reports that --dangerously-skip-permissions was passed.
	Bypass bool
}

// BypassFlag names the explicit flag that asks for bypass, or "" when none was
// passed. It is what a launcher hands ForLaunch as ExplicitBypassFlag.
func (pt Passthrough) BypassFlag() string {
	switch {
	case pt.Bypass:
		return flagSkipPerms
	case pt.Mode == ModeBypass:
		return flagPermissionMode + " " + ModeBypass
	}
	return ""
}

// StripPassthrough removes --permission-mode (in both the "--permission-mode X"
// and "--permission-mode=X" forms) and --dangerously-skip-permissions from args,
// and reports what it removed. The launcher then sets the posture through the
// profile and forwards rest, so the flag is never emitted twice.
//
// Arguments after a bare "--" are the child's own and pass through untouched.
// A permission-mode with no value is an error rather than a silent drop.
func StripPassthrough(args []string) ([]string, Passthrough, error) {
	var rest []string
	var pt Passthrough
	for i := 0; i < len(args); i++ {
		a := args[i]
		switch {
		case a == "--":
			return append(rest, args[i:]...), pt, nil
		case a == flagSkipPerms:
			pt.Bypass = true
		case a == flagPermissionMode:
			if i+1 >= len(args) || strings.TrimSpace(args[i+1]) == "" {
				return nil, Passthrough{}, errors.New(flagPermissionMode + " needs a value")
			}
			pt.Mode = strings.TrimSpace(args[i+1])
			i++
		case strings.HasPrefix(a, flagPermissionMode+"="):
			v := strings.TrimSpace(strings.TrimPrefix(a, flagPermissionMode+"="))
			if v == "" {
				return nil, Passthrough{}, errors.New(flagPermissionMode + " needs a value")
			}
			pt.Mode = v
		default:
			rest = append(rest, a)
		}
	}
	return rest, pt, nil
}
