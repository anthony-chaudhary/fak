package engineinit

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func detectRepoRootForTest(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "pkg", "enginekit", "enginekit.go")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("failed to detect repo root from %s", wd)
		}
		dir = parent
	}
}

func TestReferenceEnginesSelfcheck(t *testing.T) {
	repoRoot := detectRepoRootForTest(t)
	ctx := context.Background()
	env := offlineGoEnv(os.Environ())

	engines := []struct {
		name string
		rel  string
	}{
		{name: "native-cuda-16gb", rel: filepath.Join("examples", "engines", "native-cuda-16gb")},
		{name: "colab-tpu", rel: filepath.Join("examples", "engines", "colab-tpu")},
	}

	for _, tc := range engines {
		t.Run(tc.name, func(t *testing.T) {
			dir := filepath.Join(repoRoot, tc.rel)
			goBin, err := resolveOfflineGo(ctx, dir, repoRoot)
			if err != nil {
				t.Fatalf("resolveOfflineGo: %v", err)
			}

			buildCmd := exec.CommandContext(ctx, goBin, "build", "-mod=mod", "./cmd/engine")
			buildCmd.Dir = dir
			buildCmd.Env = env
			windowgate.ConfigureBackgroundCommand(buildCmd)
			if out, err := buildCmd.CombinedOutput(); err != nil {
				t.Fatalf("go build ./cmd/engine: %v\n%s", err, out)
			}
			_ = os.Remove(filepath.Join(dir, "engine"))
			_ = os.Remove(filepath.Join(dir, "engine.exe"))

			runCmd := exec.CommandContext(ctx, goBin, "run", "-mod=mod", "./cmd/engine", "--selfcheck", "--json")
			runCmd.Dir = dir
			runCmd.Env = env
			windowgate.ConfigureBackgroundCommand(runCmd)
			out, err := runCmd.CombinedOutput()
			if err != nil {
				t.Fatalf("go run ./cmd/engine --selfcheck --json: %v\n%s", err, out)
			}

			var report enginekit.SelfcheckReport
			if err := json.Unmarshal(out, &report); err != nil {
				t.Fatalf("unmarshal selfcheck JSON: %v\n%s", err, out)
			}
			if !report.Passed {
				t.Fatalf("expected passed=true, got %+v", report)
			}
			if report.EngineID != tc.name {
				t.Fatalf("engine_id = %q, want %q", report.EngineID, tc.name)
			}
			if report.SpecDigest == "" || report.Receipt.Decode.Tokens <= 0 {
				t.Fatalf("incomplete selfcheck report: %+v", report)
			}
		})
	}
}
