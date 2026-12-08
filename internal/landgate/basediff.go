package landgate

import (
	"archive/tar"
	"fmt"
	"io"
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

// exportBase materializes the first parent of HEAD (the base the candidate
// lands on) into a fresh temp directory with git archive. It is read-only
// with respect to the candidate and the shared root; the caller removes it.
func exportBase(dir string) (string, error) {
	out, err := os.MkdirTemp("", "landgate-base-")
	if err != nil {
		return "", err
	}
	cmd := exec.Command("git", "archive", "--format=tar", "HEAD^")
	cmd.Dir = dir
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		os.RemoveAll(out)
		return "", err
	}
	if err := cmd.Start(); err != nil {
		os.RemoveAll(out)
		return "", err
	}
	extractErr := extractTar(stdout, out)
	waitErr := cmd.Wait()
	if extractErr != nil || waitErr != nil {
		os.RemoveAll(out)
		return "", fmt.Errorf("git archive HEAD^: extract=%v wait=%v", extractErr, waitErr)
	}
	return out, nil
}

// extractTar writes regular files and directories from a tar stream under dst,
// refusing any entry that would escape dst.
func extractTar(r io.Reader, dst string) error {
	tr := tar.NewReader(r)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		name := filepath.Clean(filepath.FromSlash(h.Name))
		if name == "." || filepath.IsAbs(name) || strings.HasPrefix(name, ".."+string(filepath.Separator)) || name == ".." {
			return fmt.Errorf("tar entry escapes export root: %q", h.Name)
		}
		target := filepath.Join(dst, name)
		switch h.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return err
			}
			f, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
			if err != nil {
				return err
			}
			if _, err := io.Copy(f, tr); err != nil {
				f.Close()
				return err
			}
			if err := f.Close(); err != nil {
				return err
			}
		default:
			// Symlinks and submodules are not needed to run a reader package's test.
		}
	}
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
func classifyReaderRed(dir string, pkgs []string, candOutput string, goTest GoTestFunc) []Refusal {
	candFailed := parseFailures(candOutput)
	if len(candFailed) == 0 {
		return []Refusal{{Gate: GateReaderTests, Detail: "go test failed for reader packages " + strings.Join(pkgs, " ") + " with no attributable FAIL line (fail closed): " + Bounded(candOutput)}}
	}
	base, err := exportBase(dir)
	if err != nil {
		return []Refusal{{Gate: GateReaderTests, Detail: "cannot export base to classify reader reds (fail closed): " + err.Error() + "; red: " + describeFailures(candFailed)}}
	}
	defer os.RemoveAll(base)
	baseOK, baseOutput := goTest(base, pkgs)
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
