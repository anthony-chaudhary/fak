package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestReleaseStatusMagicDefaults(t *testing.T) {
	var stderr bytes.Buffer
	opts, code := parseReleaseStatusFlags(&stderr, nil)
	if code != 0 {
		t.Fatalf("parseReleaseStatusFlags code = %d, stderr = %s", code, stderr.String())
	}
	if opts.LimitCommits != defaultReleaseStatusLimitCommits {
		t.Fatalf("LimitCommits = %d, want %d", opts.LimitCommits, defaultReleaseStatusLimitCommits)
	}
	if opts.StableWindowDays != defaultReleaseStatusStableWindowDays {
		t.Fatalf("StableWindowDays = %d, want %d", opts.StableWindowDays, defaultReleaseStatusStableWindowDays)
	}

	longSHA := strings.Repeat("a", 40)
	if got := releaseStatusShortSHA(longSHA); len(got) != releaseStatusShortSHALen {
		t.Fatalf("releaseStatusShortSHA len = %d, want %d", len(got), releaseStatusShortSHALen)
	}

	fm := releaseStatusFrontmatter("---\ncodename: alpha\ncandidate_sha: deadbeef\n---\nbody\n")
	if fm["codename"] != "alpha" || fm["candidate_sha"] != "deadbeef" {
		t.Fatalf("unexpected frontmatter: %+v", fm)
	}
}
