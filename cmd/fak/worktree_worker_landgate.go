package main

import (
	"context"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/buildlease"
	"github.com/anthony-chaudhary/fak/internal/landgate"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
	"github.com/anthony-chaudhary/fak/internal/workerworktree"
)

// worktreeWorkerLandVerify is the public worker land's verify hook. It runs the
// land gates (gofmt, no-window exec, blocking deleted-path refs, and tests for
// the packages that read changed or deleted non-Go paths) before the go build
// check. Any refusal fails the candidate before trunk CAS.
func worktreeWorkerLandVerify(wtPath string) (bool, string) {
	if refusals := landgate.Check(wtPath, worktreeWorkerReaderGoTest); len(refusals) > 0 {
		return false, "land gate refused: " + landgate.Format(refusals)
	}
	return worktreeWorkerGoBuildVerify(wtPath)
}

// worktreeWorkerReaderGoTest runs go test over the reader packages in the same
// isolated build environment and host verification lease as the go build check.
func worktreeWorkerReaderGoTest(dir string, pkgs []string) (bool, string) {
	env, err := workerworktree.EnsureBuildDirs(dir)
	if err != nil {
		return false, "prepare isolated Go build directories: " + err.Error()
	}
	lease, err := buildlease.Acquire(context.Background(), buildlease.Options{
		Label:    "fak worktree worker land reader tests",
		Workload: buildlease.WorkloadVerification,
		Borrow:   true,
	})
	if err != nil {
		return false, "acquire host verification build lease: " + err.Error()
	}
	defer lease.Release()
	args := append([]string{"test", "-count=1", "-trimpath", "-buildvcs=false", "-timeout", "4m"}, pkgs...)
	cmd := windowgate.Command("go", args...)
	cmd.Dir = dir
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.Env = lease.ApplyEnv(worktreeWorkerGoBuildVerifyEnv(os.Environ(), env, os.UserCacheDir, worktreeWorkerSharedGoCache, worktreeWorkerPathInCheckout))
	out, err := cmd.CombinedOutput()
	if err == nil {
		return true, ""
	}
	return false, worktreeWorkerBuildFailureDetail([]byte(strings.TrimSpace(string(out))))
}
