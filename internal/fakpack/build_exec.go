package fakpack

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
)

type BuildCommandRunner func(ctx context.Context, dir string, env []string, argv []string) ([]byte, []byte, error)

type BuildExecRequest struct {
	Plan                BuildPlan
	Input               BuildPlanInput
	SourceDir           string
	OutputPath          string
	BuildDir            string
	GoBinary            string
	GoCache             string
	GoModCache          string
	ActualNativeDigests map[string]string
	Runner              BuildCommandRunner
}

type BuildExecResult struct {
	Plan             BuildPlan `json:"plan"`
	OutputPath       string    `json:"output_path,omitempty"`
	OutputSHA256     string    `json:"output_sha256,omitempty"`
	ToolchainSHA256  string    `json:"toolchain_sha256,omitempty"`
	ToolchainVersion string    `json:"toolchain_version,omitempty"`
	Argv             []string  `json:"argv,omitempty"`
	Env              []string  `json:"env,omitempty"`
	Deployable       bool      `json:"deployable"`
	IncompleteOutput bool      `json:"incomplete_output,omitempty"`
}

// ExecuteBuildPlan verifies pinned inputs and compiles an approved BuildPlan in an isolated directory.
func ExecuteBuildPlan(ctx context.Context, req BuildExecRequest) (BuildExecResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return BuildExecResult{IncompleteOutput: true}, wrapError("BUILD_CANCELED", "build canceled before invocation", err)
	}
	if err := verifyPlanAndInputs(req); err != nil {
		return BuildExecResult{}, err
	}

	var workRoot string
	if strings.TrimSpace(req.BuildDir) != "" {
		if err := os.MkdirAll(req.BuildDir, 0o755); err != nil {
			return BuildExecResult{}, wrapError("BUILD_DIR_ERROR", "create build dir", err)
		}
		tmp, err := os.MkdirTemp(req.BuildDir, "fakpack-exec-*")
		if err != nil {
			return BuildExecResult{}, wrapError("BUILD_DIR_ERROR", "create isolated build dir", err)
		}
		workRoot = tmp
	} else {
		tmp, err := os.MkdirTemp("", "fakpack-exec-*")
		if err != nil {
			return BuildExecResult{}, wrapError("BUILD_DIR_ERROR", "create isolated build dir", err)
		}
		workRoot = tmp
	}
	defer os.RemoveAll(workRoot)

	goTmp := filepath.Join(workRoot, "tmp")
	homeDir := filepath.Join(workRoot, "home")
	if err := os.MkdirAll(goTmp, 0o755); err != nil {
		return BuildExecResult{}, wrapError("BUILD_DIR_ERROR", "create isolated tmp dir", err)
	}
	if err := os.MkdirAll(homeDir, 0o755); err != nil {
		return BuildExecResult{}, wrapError("BUILD_DIR_ERROR", "create isolated home dir", err)
	}

	goCache := strings.TrimSpace(req.GoCache)
	if goCache == "" {
		goCache = strings.TrimSpace(os.Getenv("GOCACHE"))
	}
	if goCache == "" {
		goCache = filepath.Join(workRoot, "gocache")
	}

	goBin := strings.TrimSpace(req.GoBinary)
	if goBin == "" {
		goBin = "go"
	}

	stagedName := "artifact.bin"
	if req.Plan.TargetOS == "windows" {
		stagedName = "artifact.exe"
	}
	stagedOut := filepath.Join(workRoot, stagedName)

	argv := []string{goBin, "build", "-mod=readonly", "-trimpath"}
	if len(req.Plan.BuildTags) > 0 {
		argv = append(argv, "-tags", strings.Join(req.Plan.BuildTags, ","))
	}
	argv = append(argv, "-o", stagedOut, req.Plan.Entrypoint)

	cgoEnabled := "0"
	if slices.Contains(req.Plan.BuildTags, "cgo") {
		cgoEnabled = "1"
	}
	env := []string{
		"GOOS=" + req.Plan.TargetOS,
		"GOARCH=" + req.Plan.TargetArch,
		"CGO_ENABLED=" + cgoEnabled,
		"GOWORK=off",
		"GOPROXY=off",
		"GOSUMDB=off",
		"GOTOOLCHAIN=local",
		"GOTMPDIR=" + goTmp,
		"HOME=" + homeDir,
		"GOCACHE=" + goCache,
	}
	if modCache := firstNonEmpty(req.GoModCache, os.Getenv("GOMODCACHE")); modCache != "" {
		env = append(env, "GOMODCACHE="+modCache)
	}
	if pathEnv := os.Getenv("PATH"); pathEnv != "" {
		env = append(env, "PATH="+pathEnv)
	}

	runner := req.Runner
	if runner == nil {
		runner = defaultBuildCommandRunner
	}

	stdout, stderr, err := runner(ctx, req.SourceDir, env, argv)
	if ctxErr := ctx.Err(); ctxErr != nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		_ = os.Remove(stagedOut)
		cause := ctxErr
		if cause == nil {
			cause = err
		}
		return BuildExecResult{
			Argv:             argv,
			Env:              env,
			Deployable:       false,
			IncompleteOutput: true,
		}, wrapError("BUILD_CANCELED", "build canceled during compilation", cause)
	}
	if err != nil {
		_ = os.Remove(stagedOut)
		combined := string(stdout) + "\n" + string(stderr) + "\n" + err.Error()
		if isFetchRequiredOutput(combined) {
			return BuildExecResult{
				Argv:             argv,
				Env:              env,
				Deployable:       false,
				IncompleteOutput: true,
			}, wrapError("BUILD_FETCH_REQUIRED", strings.TrimSpace(combined), err)
		}
		return BuildExecResult{
			Argv:             argv,
			Env:              env,
			Deployable:       false,
			IncompleteOutput: true,
		}, wrapError("BUILD_INCOMPLETE_OUTPUT", fmt.Sprintf("compiler failed: %s", strings.TrimSpace(combined)), err)
	}

	outputSHA, err := sha256File(stagedOut)
	if err != nil {
		return BuildExecResult{
			Argv:             argv,
			Env:              env,
			Deployable:       false,
			IncompleteOutput: true,
		}, wrapError("BUILD_INCOMPLETE_OUTPUT", "compiled artifact missing or unreadable", err)
	}

	toolchainSHA, toolchainVer := measureToolchain(ctx, goBin, env, req.Input.GoToolchain, req.Runner)

	finalOut := strings.TrimSpace(req.OutputPath)
	if finalOut == "" {
		if strings.TrimSpace(req.BuildDir) != "" {
			finalOut = filepath.Join(req.BuildDir, stagedName)
		} else {
			f, err := os.CreateTemp("", "fakpack-artifact-*")
			if err != nil {
				return BuildExecResult{IncompleteOutput: true}, wrapError("BUILD_DIR_ERROR", "allocate output artifact", err)
			}
			finalOut = f.Name()
			_ = f.Close()
		}
	}
	if err := publishArtifactFile(stagedOut, finalOut); err != nil {
		_ = os.Remove(finalOut)
		return BuildExecResult{
			Argv:             argv,
			Env:              env,
			Deployable:       false,
			IncompleteOutput: true,
		}, wrapError("BUILD_INCOMPLETE_OUTPUT", "publish compiled output", err)
	}

	return BuildExecResult{
		Plan:             req.Plan.WithOutputSHA256(outputSHA),
		OutputPath:       finalOut,
		OutputSHA256:     outputSHA,
		ToolchainSHA256:  toolchainSHA,
		ToolchainVersion: toolchainVer,
		Argv:             argv,
		Env:              env,
		Deployable:       true,
	}, nil
}

func verifyPlanAndInputs(req BuildExecRequest) error {
	entrypoint, ok := approvedBuildProfiles[req.Plan.Profile]
	if !ok || req.Plan.Entrypoint != entrypoint {
		return wrapError("UNSUPPORTED_BUILD_PROFILE", fmt.Sprintf("unsupported plan profile %q / entrypoint %q", req.Plan.Profile, req.Plan.Entrypoint), nil)
	}
	if !isSafePackageEntrypoint(req.Plan.Entrypoint) {
		return wrapError("UNSAFE_ENTRYPOINT", fmt.Sprintf("unsafe entrypoint %q", req.Plan.Entrypoint), nil)
	}
	target := req.Plan.TargetOS + "/" + req.Plan.TargetArch
	if !approvedBuildTargets[target] {
		return wrapError("UNSUPPORTED_BUILD_TARGET", fmt.Sprintf("unsupported target %q", target), nil)
	}
	for _, tag := range req.Plan.BuildTags {
		if !approvedBuildTags[tag] {
			return wrapError("UNSUPPORTED_BUILD_TAG", fmt.Sprintf("unapproved build tag %q", tag), nil)
		}
	}
	if strings.TrimSpace(req.Plan.BuildKey) == "" {
		return wrapError("BUILD_INPUT_MISMATCH", "approved plan missing build_key", nil)
	}

	derived, err := DeriveBuildPlan(req.Input)
	if err != nil {
		return err
	}
	if derived.Profile != req.Plan.Profile || derived.Entrypoint != req.Plan.Entrypoint {
		return wrapError("BUILD_PROFILE_MISMATCH", "verified input profile does not match plan", nil)
	}
	if derived.TargetOS != req.Plan.TargetOS || derived.TargetArch != req.Plan.TargetArch {
		return wrapError("BUILD_TARGET_MISMATCH", "verified input target does not match plan", nil)
	}
	if derived.BuildKey != req.Plan.BuildKey {
		return wrapError("BUILD_INPUT_MISMATCH", "verified inputs do not match approved build_key", nil)
	}

	srcDir := strings.TrimSpace(req.SourceDir)
	if srcDir == "" {
		return wrapError("UNPINNED_SOURCE", "source directory is required", nil)
	}
	info, err := os.Stat(srcDir)
	if err != nil || !info.IsDir() {
		return wrapError("UNPINNED_SOURCE", "source directory does not exist", err)
	}

	for _, asset := range req.Plan.EmbeddedAssets {
		cleanRel := filepath.Clean(filepath.FromSlash(asset.Path))
		if filepath.IsAbs(cleanRel) || cleanRel == "." || strings.HasPrefix(cleanRel, "..") {
			return wrapError("UNRESOLVED_ASSET", fmt.Sprintf("invalid asset path %q", asset.Path), nil)
		}
		got, err := sha256File(filepath.Join(srcDir, cleanRel))
		if err != nil {
			return wrapError("UNRESOLVED_ASSET", fmt.Sprintf("missing embedded asset %q", asset.Path), err)
		}
		if got != asset.Digest {
			return wrapError("BUILD_ASSET_MISMATCH", fmt.Sprintf("embedded asset %q digest %s != planned %s", asset.Path, got, asset.Digest), nil)
		}
	}

	if req.ActualNativeDigests != nil {
		for _, dep := range req.Plan.NativeDeps {
			got, ok := req.ActualNativeDigests[dep.Name]
			if !ok || strings.TrimSpace(got) == "" {
				if dep.Required {
					return wrapError("UNRESOLVED_NATIVE_DEP", fmt.Sprintf("missing required native dep %q", dep.Name), nil)
				}
				continue
			}
			if got != dep.Digest {
				return wrapError("BUILD_NATIVE_MISMATCH", fmt.Sprintf("native dep %q digest %s != planned %s", dep.Name, got, dep.Digest), nil)
			}
		}
	}
	return nil
}

func isSafePackageEntrypoint(ep string) bool {
	if !strings.HasPrefix(ep, "./") || strings.Contains(ep, "..") {
		return false
	}
	return !strings.ContainsAny(ep, " \t\r\n;|&$`\"'\\")
}

func defaultBuildCommandRunner(ctx context.Context, dir string, env []string, argv []string) ([]byte, []byte, error) {
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	cmd.Dir = dir
	cmd.Env = env
	configureBuildProcessTree(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	return stdout.Bytes(), stderr.Bytes(), err
}

func isFetchRequiredOutput(out string) bool {
	lower := strings.ToLower(out)
	needles := []string{
		"goproxy=off",
		"disabled by -mod=readonly",
		"missing go.sum entry",
		"cannot find module providing package",
		"no required module provides package",
		"updates to go.mod needed",
	}
	for _, n := range needles {
		if strings.Contains(lower, n) {
			return true
		}
	}
	return false
}

func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return "", err
	}
	if info.Size() == 0 {
		return "", errors.New("empty file")
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil)), nil
}

func measureToolchain(ctx context.Context, goBin string, env []string, fallbackVersion string, runner BuildCommandRunner) (string, string) {
	ver := strings.TrimSpace(fallbackVersion)
	if runner == nil {
		if out, _, err := defaultBuildCommandRunner(ctx, "", env, []string{goBin, "version"}); err == nil {
			if s := strings.TrimSpace(string(out)); s != "" {
				ver = s
			}
		}
	}
	if resolved, err := exec.LookPath(goBin); err == nil {
		if sha, err := sha256File(resolved); err == nil {
			return sha, ver
		}
	}
	sum := sha256.Sum256([]byte(goBin + "\n" + ver))
	return "sha256:" + hex.EncodeToString(sum[:]), ver
}

func publishArtifactFile(src, dst string) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(dst), ".fakpack-stage-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	in, err := os.Open(src)
	if err != nil {
		_ = tmp.Close()
		return err
	}
	if _, err := io.Copy(tmp, in); err != nil {
		_ = in.Close()
		_ = tmp.Close()
		return err
	}
	_ = in.Close()
	if err := tmp.Chmod(0o755); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, dst); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func firstNonEmpty(a, b string) string {
	if s := strings.TrimSpace(a); s != "" {
		return s
	}
	return strings.TrimSpace(b)
}
