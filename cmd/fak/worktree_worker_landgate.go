package main

import (
	"context"
	"os"

	"github.com/anthony-chaudhary/fak/internal/buildlease"
	"github.com/anthony-chaudhary/fak/internal/landgate"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
	"github.com/anthony-chaudhary/fak/internal/workerworktree"
)

// worktreeWorkerLandVerify is the public worker land's verify hook. It runs the
// land gates (gofmt, no-window exec, blocking deleted-path refs, and go test for
// the packages that read changed or deleted non-Go paths; a reader red already
// on base is advisory), then compiles only the packages the candidate touches.
// The whole-module build measured 4m28s, so the full ./... build moved to ci-fast.
func worktreeWorkerLandVerify(wtPath string) (bool, string) {
	if blocking := landgate.Blocking(landgate.Check(wtPath, worktreeWorkerReaderGoTest)); len(blocking) > 0 {
		return false, "land gate refused: " + landgate.Format(blocking)
	}
	pkgs, err := landgate.TouchedPackages(wtPath)
	if err != nil {
		return false, "land gate refused: cannot list touched packages: " + err.Error()
	}
	if len(pkgs) == 0 {
		return true, ""
	}
	ok, out := worktreeWorkerGoRun(wtPath, []string{"test", "-run=^$", "-count=1", "-trimpath", "-buildvcs=false", "-timeout", "4m"}, pkgs)
	if ok {
		return true, ""
	}
	return false, worktreeWorkerBuildFailureDetail([]byte(out))
}

// worktreeWorkerReaderGoTest runs go test over the reader packages, narrowed to the
// -run selector landgate computed (empty runs every test), and returns the raw
// transcript so landgate can name failing packages and classify them against base.
func worktreeWorkerReaderGoTest(dir string, pkgs []string, run string) (bool, string) {
	args := []string{"test", "-count=1", "-trimpath", "-buildvcs=false", "-timeout", "4m"}
	if run != "" {
		args = append(args, "-run", run)
	}
	return worktreeWorkerGoRun(dir, args, pkgs)
}

// worktreeWorkerGoRun runs go with goArgs over pkgs in the same isolated build
// environment and host verification lease as the go build check.
func worktreeWorkerGoRun(dir string, goArgs []string, pkgs []string) (bool, string) {
	env, err := workerworktree.EnsureBuildDirs(dir)
	if err != nil {
		return false, "prepare isolated Go build directories: " + err.Error()
	}
	lease, err := buildlease.Acquire(context.Background(), buildlease.Options{
		Label:    "fak worktree worker land go",
		Workload: buildlease.WorkloadVerification,
		Borrow:   true,
	})
	if err != nil {
		return false, "acquire host verification build lease: " + err.Error()
	}
	defer lease.Release()
	cmd := windowgate.Command("go", append(append([]string(nil), goArgs...), pkgs...)...)
	cmd.Dir = dir
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.Env = lease.ApplyEnv(worktreeWorkerGoBuildVerifyEnv(os.Environ(), env, os.UserCacheDir, worktreeWorkerSharedGoCache, worktreeWorkerPathInCheckout))
	out, err := cmd.CombinedOutput()
	if err == nil {
		return true, ""
	}
	return false, string(out)
}
