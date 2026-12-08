package landgate

import (
	"archive/tar"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

// maxOutputDetail bounds a go test transcript carried in a refusal or advisory.
const maxOutputDetail = 1200

// FailedPackages returns the import paths named by "FAIL\t<pkg>" lines in a go
// test transcript. A package that fails to build is named the same way.
func FailedPackages(output string) []string {
	seen := map[string]bool{}
	var out []string
	for _, line := range strings.Split(output, "\n") {
		if !strings.HasPrefix(line, "FAIL\t") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		if !seen[fields[1]] {
			seen[fields[1]] = true
			out = append(out, fields[1])
		}
	}
	sort.Strings(out)
	return out
}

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

// classifyReaderRed splits a candidate's failing reader packages into reds new
// relative to base (blocking) and reds already present on base (advisory). Any
// base run that cannot be classified fails closed: every candidate red blocks.
func classifyReaderRed(dir string, pkgs []string, candOutput string, goTest GoTestFunc) []Refusal {
	candFailed := FailedPackages(candOutput)
	if len(candFailed) == 0 {
		return []Refusal{{Gate: GateReaderTests, Detail: "go test failed for reader packages " + strings.Join(pkgs, " ") + ": " + Bounded(candOutput)}}
	}
	base, err := exportBase(dir)
	if err != nil {
		return []Refusal{{Gate: GateReaderTests, Detail: "cannot export base to classify reader reds (fail closed): " + err.Error() + "; red: " + strings.Join(candFailed, " ")}}
	}
	defer os.RemoveAll(base)
	baseOK, baseOutput := goTest(base, pkgs)
	baseFailed := map[string]bool{}
	if !baseOK {
		baseList := FailedPackages(baseOutput)
		if len(baseList) == 0 {
			return []Refusal{{Gate: GateReaderTests, Detail: "base reader run red without a classifiable package (fail closed): " + Bounded(baseOutput)}}
		}
		for _, p := range baseList {
			baseFailed[p] = true
		}
	}
	var newRed, preexisting []string
	for _, p := range candFailed {
		if baseFailed[p] {
			preexisting = append(preexisting, p)
		} else {
			newRed = append(newRed, p)
		}
	}
	var out []Refusal
	if len(newRed) > 0 {
		out = append(out, Refusal{Gate: GateReaderTests, Detail: "reader packages newly red vs base " + strings.Join(newRed, " ") + ": " + Bounded(candOutput)})
	}
	if len(preexisting) > 0 {
		out = append(out, Refusal{Gate: GateReaderPreexisting, Detail: "already present on base, does not block: " + strings.Join(preexisting, " "), Advisory: true})
	}
	return out
}
