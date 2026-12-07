package main

import "github.com/anthony-chaudhary/fak/internal/witness"

const worktreeWorkerPublicDependencyRootEnv = witness.PublicDependencyRootEnv

func worktreeWorkerPinnedGoWork(wtPath string, environ []string) (string, func()) {
	return witness.PinnedGoWork(wtPath, environ)
}
