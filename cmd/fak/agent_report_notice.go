package main

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
)

const agentReportFileName = "agent-report.json"

var agentReportStateDir = filepath.Join(".fak", "agent")

func defaultAgentReportPath() string {
	cwd, err := os.Getwd()
	if err != nil {
		return agentReportFileName
	}
	if top, ok := gitCheckoutTop(cwd); ok {
		return filepath.Join(top, agentReportStateDir, agentReportFileName)
	}
	return agentReportFileName
}

func gitCheckoutTop(dir string) (string, bool) {
	ceilings := gitCeilingDirs()
	cur := filepath.Clean(dir)
	for {
		if _, err := os.Stat(filepath.Join(cur, ".git")); err == nil {
			return cur, true
		}
		parent := filepath.Dir(cur)
		if parent == cur || ceilings[parent] {
			return "", false
		}
		cur = parent
	}
}

func gitCeilingDirs() map[string]bool {
	set := map[string]bool{}
	for _, d := range filepath.SplitList(os.Getenv("GIT_CEILING_DIRECTORIES")) {
		if d != "" {
			set[filepath.Clean(d)] = true
		}
	}
	return set
}

func writeAgentReport(path string, data []byte, perm os.FileMode) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return os.WriteFile(path, data, perm)
}

// announceAgentReport tells the caller, in plain words, that `fak agent` just
// left a file behind and exactly where it landed (#5473).
//
// The notice resolves the path to an absolute one and names the flag that
// redirects it. It goes to stderr on purpose: the report on stdout is a
// published transcript (GETTING-STARTED.md, docs/fak/tutorial.md,
// examples/agent-ab/EXAMPLE-OUTPUT.md) and is what a script would parse, so this
// is additive and cannot break either. Nothing about the file's location,
// contents, or schema changes — an explicit --out is still honoured verbatim.
func announceAgentReport(w io.Writer, out string) {
	shown := out
	if abs, err := filepath.Abs(out); err == nil {
		shown = abs
	}
	fmt.Fprintf(w, "fak agent: wrote the run report to %s (pass --out PATH to write it elsewhere)\n", shown)
}
