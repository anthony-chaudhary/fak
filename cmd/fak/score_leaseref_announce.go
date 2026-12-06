package main

import (
	"os"

	"github.com/anthony-chaudhary/fak/internal/leaseref"
)

func cmdLeaserefAnnounceScorecard(argv []string) {
	os.Exit(leaseref.RunAnnounceScorecard(os.Stdout, os.Stderr, argv, repoRoot()))
}
