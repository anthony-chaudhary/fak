package landgate

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// maxOutputDetail bounds a go test transcript carried in a refusal or advisory.
const maxOutputDetail = 1200

// Bounded trims a transcript to its head and tail for a refusal detail.
func Bounded(output string) string {
	s := strings.TrimSpace(output)
	if len(s) <= maxOutputDetail {
		return s
	}
	return s[:maxOutputDetail/2] + " ... [elided] ... " + s[len(s)-maxOutputDetail/2:]
}

// exportBase materializes the first parent of HEAD (the base the candidate lands
// on) into a fresh temp directory. It uses read-tree plus checkout-index, not
// git archive: checkout-index applies the same line-ending and attribute filters
// as the candidate's checkout, so a base red that depends on CRLF materialization
// reproduces on base instead of looking new. The temp index is private and the
// shared root is never touched. The caller removes the returned directory.
func exportBase(dir string) (string, error) {
	out, err := os.MkdirTemp("", "landgate-base-")
	if err != nil {
		return "", err
	}
	idxDir, err := os.MkdirTemp("", "landgate-idx-")
	if err != nil {
		os.RemoveAll(out)
		return "", err
	}
	defer os.RemoveAll(idxDir)
	env := append(os.Environ(), "GIT_INDEX_FILE="+filepath.Join(idxDir, "index"))
	run := func(args ...string) error {
		cmd := exec.Command("git", args...)
		cmd.Dir = dir
		cmd.Env = env
		if msg, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("git %s: %v: %s", args[0], err, strings.TrimSpace(string(msg)))
		}
		return nil
	}
	if err := run("read-tree", "HEAD^"); err != nil {
		os.RemoveAll(out)
		return "", err
	}
	prefix := filepath.ToSlash(out) + "/"
	if err := run("checkout-index", "-a", "--prefix="+prefix); err != nil {
		os.RemoveAll(out)
		return "", err
	}
	return out, nil
}

// pkgFailure is one failing package from a go test transcript, with the test
// names printed as "--- FAIL: <name>" before its "FAIL\t<pkg>" line. A build
// failure or a package with no named test has an empty Tests list.
type pkgFailure struct {
	Pkg   string
	Tests []string
}

// parseFailures attributes each "--- FAIL: <name>" line to the next "FAIL\t<pkg>"
// line, which is how go test prints a package's failures.
func parseFailures(output string) []pkgFailure {
	var out []pkgFailure
	var pending []string
	for _, line := range strings.Split(output, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "--- FAIL: ") {
			if fields := strings.Fields(trimmed); len(fields) >= 3 {
				pending = append(pending, fields[2])
			}
			continue
		}
		if strings.HasPrefix(line, "FAIL\t") {
			fields := strings.Fields(line)
			if len(fields) < 2 {
				continue
			}
			out = append(out, pkgFailure{Pkg: fields[1], Tests: uniqueStrings(pending)})
			pending = nil
		}
	}
	return out
}

func uniqueStrings(in []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, s := range in {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

// classifyReaderRed splits a candidate's failing reader packages into reds new
// relative to base (blocking) and reds already failing on base (advisory). Each
// finding names its package and tests. Anything that cannot be classified fails
// closed: it blocks.
func classifyReaderRed(dir string, plan []ReaderRun, candOutput string, goTest GoTestFunc) []Refusal {
	pkgs := planPkgs(plan)
	candFailed := parseFailures(candOutput)
	if len(candFailed) == 0 {
		return []Refusal{{Gate: GateReaderTests, Detail: "go test failed for reader packages " + strings.Join(pkgs, " ") + " with no attributable FAIL line (fail closed): " + Bounded(candOutput)}}
	}
	base, err := exportBase(dir)
	if err != nil {
		return []Refusal{{Gate: GateReaderTests, Detail: "cannot export base to classify reader reds (fail closed): " + err.Error() + "; red: " + describeFailures(candFailed)}}
	}
	defer os.RemoveAll(base)
	baseOK, baseOutput := runReaders(goTest, base, plan)
	if !baseOK && TimedOut(baseOutput) {
		// A budget kill on base says nothing about the candidate: never call it new red.
		return []Refusal{timeoutRefusal(pkgs, "base")}
	}
	baseTests := map[string]map[string]bool{}
	if !baseOK {
		baseFailed := parseFailures(baseOutput)
		if len(baseFailed) == 0 {
			return []Refusal{{Gate: GateReaderTests, Detail: "base reader run red without an attributable FAIL line (fail closed): " + Bounded(baseOutput)}}
		}
		for _, bf := range baseFailed {
			set := map[string]bool{}
			for _, t := range bf.Tests {
				set[t] = true
			}
			baseTests[bf.Pkg] = set
		}
	}
	var newRed, preexisting []pkgFailure
	for _, cf := range candFailed {
		bset, failsOnBase := baseTests[cf.Pkg]
		if !failsOnBase {
			newRed = append(newRed, cf)
			continue
		}
		if len(cf.Tests) == 0 {
			preexisting = append(preexisting, cf)
			continue
		}
		var fresh []string
		for _, t := range cf.Tests {
			if !bset[t] {
				fresh = append(fresh, t)
			}
		}
		if len(fresh) > 0 {
			newRed = append(newRed, pkgFailure{Pkg: cf.Pkg, Tests: fresh})
		} else {
			preexisting = append(preexisting, cf)
		}
	}
	var out []Refusal
	if len(newRed) > 0 {
		out = append(out, Refusal{Gate: GateReaderTests, Detail: "newly red vs base: " + describeFailures(newRed) + "; output: " + Bounded(candOutput)})
	}
	if len(preexisting) > 0 {
		out = append(out, Refusal{Gate: GateReaderPreexisting, Detail: "already present on base, does not block: " + describeFailures(preexisting), Advisory: true})
	}
	return out
}

// describeFailures names each failing package and its tests, e.g.
// "pkg/a (TestX, TestY); pkg/b (build failed or no named test)".
func describeFailures(fs []pkgFailure) string {
	parts := make([]string, 0, len(fs))
	for _, f := range fs {
		if len(f.Tests) == 0 {
			parts = append(parts, f.Pkg+" (no named test: build or setup failure)")
			continue
		}
		parts = append(parts, f.Pkg+" ("+strings.Join(f.Tests, ", ")+")")
	}
	return strings.Join(parts, "; ")
}

// timeoutMarkers are the go test transcript signatures of a reader run killed by
// its budget (-timeout panic, or the runner's kill) rather than a test verdict.
var timeoutMarkers = []string{"panic: test timed out", "signal: killed", "[killed]"}

// TimedOut reports whether a go test transcript is a budget kill. A kill prints no
// "--- FAIL" line for the tests in flight, so it must never be attributed as a red.
func TimedOut(output string) bool {
	for _, m := range timeoutMarkers {
		if strings.Contains(output, m) {
			return true
		}
	}
	return false
}

// timeoutRefusal is the retryable infra verdict for a killed reader run. It blocks
// the land (fail closed) but is not a regression, so it never names a red test.
func timeoutRefusal(pkgs []string, side string) Refusal {
	return Refusal{Gate: GateReaderTimeout, Detail: "reader tests were killed by their budget on " + side + " (" + strings.Join(pkgs, " ") + "); retryable infra verdict, not a regression"}
}
