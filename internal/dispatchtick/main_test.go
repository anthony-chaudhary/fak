package dispatchtick

import (
	"io"
	"os"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/claudeprofile"
	"github.com/anthony-chaudhary/fak/internal/testgit"
)

// TestMain clears the fleet-wide FAK_SESSIONS_PER_ACCOUNT knob before running the
// package tests so the default-cap assertions observe the committed default rather
// than an ambient fleet override. Tests that exercise the knob set it explicitly
// with t.Setenv. It also runs the tests with hermetic git: fixture
// `git config user.*` writes and commits can never reach the real checkout or
// the operator's global config, even under a git hook's exported GIT_DIR.
//
// The Claude permission seam is pinned to an empty config dir and the interactive
// profile, so no test reads the operator's ~/.claude settings or emits permission
// flags unless it asks for them.
func TestMain(m *testing.M) {
	os.Unsetenv(SessionsPerAccountEnv)
	cfg, err := os.MkdirTemp("", "dispatchtick-claude-config-")
	if err != nil {
		panic(err)
	}
	claudePermissionGetenv = func(k string) string {
		switch k {
		case "CLAUDE_CONFIG_DIR":
			return cfg
		case claudeprofile.EnvProfile:
			return claudeprofile.Interactive().Name
		}
		return ""
	}
	claudePermissionStderr = io.Discard
	code := testgit.RunGitIsolated(m)
	os.RemoveAll(cfg)
	os.Exit(code)
}
