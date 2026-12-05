package gateway

import (
	"os"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/testgit"
)

func TestMain(m *testing.M) { os.Exit(testgit.RunGitIsolated(m)) }
