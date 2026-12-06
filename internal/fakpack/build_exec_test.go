package fakpack

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestRollupBuildExecutor(t *testing.T) {
	writeFixture := func(t *testing.T) (string, string, BuildPlanInput, BuildPlan) {
		t.Helper()
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module example.com/fakfixture\n\ngo 1.21\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		assetBytes := []byte("embedded-fixture-v1\n")
		cmdDir := filepath.Join(dir, "cmd", "fak")
		if err := os.MkdirAll(cmdDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(cmdDir, "asset.txt"), assetBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		mainSrc := `package main

import (
	_ "embed"
	"fmt"
	"strings"
)

//go:embed asset.txt
var asset string

func main() {
	fmt.Println("ok:" + strings.TrimSpace(asset))
}
`
		if err := os.WriteFile(filepath.Join(cmdDir, "main.go"), []byte(mainSrc), 0o644); err != nil {
			t.Fatal(err)
		}

		assetSum := sha256.Sum256(assetBytes)
		assetDigest := "sha256:" + hex.EncodeToString(assetSum[:])
		in := BuildPlanInput{
			Profile:           BuildProfilePublicFak,
			SourceRevision:    "rev-fixture-001",
			ModuleGraphDigest: "sha256:modgraph-001",
			GoSumDigest:       "sha256:gosum-001",
			GoToolchain:       runtime.Version(),
			TargetOS:          runtime.GOOS,
			TargetArch:        runtime.GOARCH,
			NativeDeps: []NativeDepDigest{
				{Name: "cuda_stub", Digest: "sha256:native-001", Required: true},
			},
			EmbeddedAssets: []AssetDigest{
				{Path: "cmd/fak/asset.txt", Digest: assetDigest},
			},
		}
		plan, err := DeriveBuildPlan(in)
		if err != nil {
			t.Fatalf("DeriveBuildPlan: %v", err)
		}
		return dir, assetDigest, in, plan
	}

	t.Run("real_tiny_go_fixture_builds_executes_and_measures_hashes", func(t *testing.T) {
		srcDir, _, in, plan := writeFixture(t)
		outBin := filepath.Join(t.TempDir(), "fak-fixture.bin")
		if runtime.GOOS == "windows" {
			outBin += ".exe"
		}
		res, err := ExecuteBuildPlan(context.Background(), BuildExecRequest{
			Plan:       plan,
			Input:      in,
			SourceDir:  srcDir,
			OutputPath: outBin,
			ActualNativeDigests: map[string]string{
				"cuda_stub": "sha256:native-001",
			},
		})
		if err != nil {
			t.Fatalf("ExecuteBuildPlan: %v", err)
		}
		if !res.Deployable || res.IncompleteOutput {
			t.Fatalf("unexpected deployable/incomplete flags: %+v", res)
		}
		if !strings.HasPrefix(res.OutputSHA256, "sha256:") || len(res.OutputSHA256) <= 10 {
			t.Fatalf("invalid output sha256: %q", res.OutputSHA256)
		}
		if !strings.HasPrefix(res.ToolchainSHA256, "sha256:") || len(res.ToolchainSHA256) <= 10 {
			t.Fatalf("invalid toolchain sha256: %q", res.ToolchainSHA256)
		}
		if res.Plan.OutputSHA256 != res.OutputSHA256 || res.Plan.ReleaseReceipt.OutputSHA256 != res.OutputSHA256 {
			t.Fatalf("output sha not propagated into plan/receipt: %+v", res.Plan)
		}
		if !slices.Contains(res.Argv, "-mod=readonly") {
			t.Fatalf("expected -mod=readonly in argv: %v", res.Argv)
		}
		if !slices.Contains(res.Env, "GOPROXY=off") || !slices.Contains(res.Env, "GOOS="+runtime.GOOS) || !slices.Contains(res.Env, "GOARCH="+runtime.GOARCH) {
			t.Fatalf("missing explicit offline/target env: %v", res.Env)
		}
		out, err := exec.Command(res.OutputPath).CombinedOutput()
		if err != nil {
			t.Fatalf("execute compiled fixture: %v (%s)", err, out)
		}
		if strings.TrimSpace(string(out)) != "ok:embedded-fixture-v1" {
			t.Fatalf("fixture stdout = %q, want ok:embedded-fixture-v1", string(out))
		}
	})

	t.Run("source_target_native_and_asset_mismatches_refuse_before_compiler", func(t *testing.T) {
		srcDir, _, in, plan := writeFixture(t)
		neverRun := func(context.Context, string, []string, []string) ([]byte, []byte, error) {
			t.Fatal("compiler runner must not be called when input verification fails")
			return nil, nil, nil
		}

		badSource := in
		badSource.SourceRevision = "rev-mismatch"
		res, err := ExecuteBuildPlan(context.Background(), BuildExecRequest{
			Plan:       plan,
			Input:      badSource,
			SourceDir:  srcDir,
			OutputPath: filepath.Join(t.TempDir(), "out.bin"),
			Runner:     neverRun,
		})
		if Code(err) != "BUILD_INPUT_MISMATCH" || res.Deployable {
			t.Fatalf("source mismatch: code=%q err=%v deployable=%v", Code(err), err, res.Deployable)
		}

		badTarget := in
		badTarget.TargetArch = "arm64"
		if runtime.GOARCH == "arm64" {
			badTarget.TargetArch = "amd64"
		}
		res, err = ExecuteBuildPlan(context.Background(), BuildExecRequest{
			Plan:       plan,
			Input:      badTarget,
			SourceDir:  srcDir,
			OutputPath: filepath.Join(t.TempDir(), "out.bin"),
			Runner:     neverRun,
		})
		if Code(err) != "BUILD_TARGET_MISMATCH" || res.Deployable {
			t.Fatalf("target mismatch: code=%q err=%v deployable=%v", Code(err), err, res.Deployable)
		}

		res, err = ExecuteBuildPlan(context.Background(), BuildExecRequest{
			Plan:       plan,
			Input:      in,
			SourceDir:  srcDir,
			OutputPath: filepath.Join(t.TempDir(), "out.bin"),
			ActualNativeDigests: map[string]string{
				"cuda_stub": "sha256:native-wrong",
			},
			Runner: neverRun,
		})
		if Code(err) != "BUILD_NATIVE_MISMATCH" || res.Deployable {
			t.Fatalf("native mismatch: code=%q err=%v deployable=%v", Code(err), err, res.Deployable)
		}

		if err := os.WriteFile(filepath.Join(srcDir, "cmd", "fak", "asset.txt"), []byte("tampered\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		res, err = ExecuteBuildPlan(context.Background(), BuildExecRequest{
			Plan:       plan,
			Input:      in,
			SourceDir:  srcDir,
			OutputPath: filepath.Join(t.TempDir(), "out.bin"),
			Runner:     neverRun,
		})
		if Code(err) != "BUILD_ASSET_MISMATCH" || res.Deployable {
			t.Fatalf("asset mismatch: code=%q err=%v deployable=%v", Code(err), err, res.Deployable)
		}
	})

	t.Run("canceled_compilation_refuses_incomplete_output", func(t *testing.T) {
		srcDir, _, in, plan := writeFixture(t)
		outBin := filepath.Join(t.TempDir(), "canceled.bin")
		ctx, cancel := context.WithCancel(context.Background())
		runner := func(ctx context.Context, _ string, _ []string, argv []string) ([]byte, []byte, error) {
			idx := slices.Index(argv, "-o")
			if idx >= 0 && idx+1 < len(argv) {
				_ = os.WriteFile(argv[idx+1], []byte("partial"), 0o644)
			}
			cancel()
			<-ctx.Done()
			return nil, []byte("context canceled"), ctx.Err()
		}

		res, err := ExecuteBuildPlan(ctx, BuildExecRequest{
			Plan:       plan,
			Input:      in,
			SourceDir:  srcDir,
			OutputPath: outBin,
			Runner:     runner,
		})
		if Code(err) != "BUILD_CANCELED" || res.Deployable || !res.IncompleteOutput || res.OutputSHA256 != "" {
			t.Fatalf("canceled compile: code=%q err=%v res=%+v", Code(err), err, res)
		}
		if _, statErr := os.Stat(outBin); !os.IsNotExist(statErr) {
			t.Fatalf("canceled build left output artifact behind: %v", statErr)
		}
	})

	t.Run("failed_compiler_and_unresolved_network_refuse_deployable", func(t *testing.T) {
		srcDir, _, in, plan := writeFixture(t)
		outBin := filepath.Join(t.TempDir(), "failed.bin")

		failRunner := func(_ context.Context, _ string, _ []string, argv []string) ([]byte, []byte, error) {
			idx := slices.Index(argv, "-o")
			if idx >= 0 && idx+1 < len(argv) {
				_ = os.WriteFile(argv[idx+1], []byte("partial-elf"), 0o644)
			}
			return nil, []byte("syntax error"), os.ErrInvalid
		}
		res, err := ExecuteBuildPlan(context.Background(), BuildExecRequest{
			Plan:       plan,
			Input:      in,
			SourceDir:  srcDir,
			OutputPath: outBin,
			Runner:     failRunner,
		})
		if Code(err) != "BUILD_INCOMPLETE_OUTPUT" || res.Deployable || !res.IncompleteOutput || res.OutputSHA256 != "" {
			t.Fatalf("failed compile: code=%q err=%v res=%+v", Code(err), err, res)
		}
		if _, statErr := os.Stat(outBin); !os.IsNotExist(statErr) {
			t.Fatalf("failed build left output artifact behind: %v", statErr)
		}

		fetchRunner := func(_ context.Context, _ string, _ []string, _ []string) ([]byte, []byte, error) {
			return nil, []byte("module lookup disabled by GOPROXY=off"), os.ErrNotExist
		}
		res, err = ExecuteBuildPlan(context.Background(), BuildExecRequest{
			Plan:       plan,
			Input:      in,
			SourceDir:  srcDir,
			OutputPath: outBin,
			Runner:     fetchRunner,
		})
		if Code(err) != "BUILD_FETCH_REQUIRED" || res.Deployable || !res.IncompleteOutput {
			t.Fatalf("fetch required: code=%q err=%v res=%+v", Code(err), err, res)
		}
	})
}

func TestDefaultBuildCommandRunnerKillsProcessTreeOnCancel(t *testing.T) {
	switch os.Getenv("FAKPACK_TEST_HELPER") {
	case "child":
		time.Sleep(30 * time.Second)
		return
	case "parent":
		exe, err := os.Executable()
		if err != nil {
			t.Fatal(err)
		}
		child := exec.Command(exe, "-test.run=^TestDefaultBuildCommandRunnerKillsProcessTreeOnCancel$")
		child.Env = append(os.Environ(), "FAKPACK_TEST_HELPER=child")
		if err := child.Start(); err != nil {
			t.Fatal(err)
		}
		pidFile := os.Getenv("FAKPACK_CHILD_PID_FILE")
		if err := os.WriteFile(pidFile, []byte(strconv.Itoa(child.Process.Pid)), 0o644); err != nil {
			t.Fatal(err)
		}
		readyFile := os.Getenv("FAKPACK_READY_FILE")
		if err := os.WriteFile(readyFile, []byte("ok"), 0o644); err != nil {
			t.Fatal(err)
		}
		time.Sleep(30 * time.Second)
		return
	}

	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	pidFile := filepath.Join(dir, "child.pid")
	readyFile := filepath.Join(dir, "ready")

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	env := append(os.Environ(),
		"FAKPACK_TEST_HELPER=parent",
		"FAKPACK_CHILD_PID_FILE="+pidFile,
		"FAKPACK_READY_FILE="+readyFile,
	)

	done := make(chan error, 1)
	go func() {
		_, _, runErr := defaultBuildCommandRunner(ctx, dir, env, []string{exe, "-test.run=^TestDefaultBuildCommandRunnerKillsProcessTreeOnCancel$"})
		done <- runErr
	}()

	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if _, statErr := os.Stat(readyFile); statErr == nil {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	pidBytes, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatalf("read child pid: %v", err)
	}
	childPID, err := strconv.Atoi(strings.TrimSpace(string(pidBytes)))
	if err != nil {
		t.Fatalf("parse child pid %q: %v", pidBytes, err)
	}

	cancel()

	select {
	case runErr := <-done:
		if runErr == nil {
			t.Fatalf("expected error on canceled command")
		}
	case <-time.After(10 * time.Second):
		t.Fatalf("defaultBuildCommandRunner did not return promptly after cancel")
	}

	exitDeadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(exitDeadline) {
		if !testProcessAlive(childPID) {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("grandchild process %d still alive after context cancel", childPID)
}
