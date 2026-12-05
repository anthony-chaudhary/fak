package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

// GoPackage is the subset of `go list -json` fields used for scope closure.
type GoPackage struct {
	ImportPath   string   `json:"ImportPath"`
	Dir          string   `json:"Dir"`
	Imports      []string `json:"Imports"`
	TestImports  []string `json:"TestImports"`
	XTestImports []string `json:"XTestImports"`
}

func runScope(args []string, in io.Reader, out io.Writer) error {
	fs := flag.NewFlagSet("scope", flag.ContinueOnError)
	base := fs.String("base", "", "base commit SHA")
	head := fs.String("head", "HEAD", "head commit SHA")
	repo := fs.String("repo", ".", "repository root directory")
	modeFile := fs.String("mode-file", "", "optional path to write scope mode (scoped or full)")
	if err := fs.Parse(args); err != nil {
		return err
	}

	pkgs, err := loadGoPackages(in, *repo)
	if err != nil {
		return err
	}

	changed, failClosed := gitChangedFiles(*repo, *base, *head)
	affected, mode := ScopePackages(pkgs, *repo, changed, failClosed)

	if *modeFile != "" {
		if err := os.WriteFile(*modeFile, []byte(mode+"\n"), 0o644); err != nil {
			return err
		}
	}
	for _, p := range affected {
		fmt.Fprintln(out, p)
	}
	return nil
}

func loadGoPackages(in io.Reader, repo string) ([]GoPackage, error) {
	var data []byte
	if in != nil && !isTerminalStdin(in) {
		var err error
		data, err = io.ReadAll(in)
		if err != nil {
			return nil, err
		}
	}
	if len(bytes.TrimSpace(data)) == 0 {
		cmd := exec.Command("go", "list", "-json", "./...")
		windowgate.ConfigureBackgroundCommand(cmd)
		cmd.Dir = repo
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			return nil, fmt.Errorf("go list -json ./...: %w (%s)", err, strings.TrimSpace(stderr.String()))
		}
		data = out
	}
	return decodeGoList(bytes.NewReader(data))
}

func isTerminalStdin(r io.Reader) bool {
	if r != os.Stdin {
		return false
	}
	stat, err := os.Stdin.Stat()
	if err != nil {
		return false
	}
	return (stat.Mode() & os.ModeCharDevice) != 0
}

func decodeGoList(r io.Reader) ([]GoPackage, error) {
	var pkgs []GoPackage
	dec := json.NewDecoder(r)
	for {
		var p GoPackage
		if err := dec.Decode(&p); err != nil {
			if err == io.EOF {
				break
			}
			return nil, err
		}
		if p.ImportPath != "" {
			pkgs = append(pkgs, p)
		}
	}
	return pkgs, nil
}

func isZeroSHA(sha string) bool {
	s := strings.TrimSpace(sha)
	if s == "" {
		return true
	}
	for i := 0; i < len(s); i++ {
		if s[i] != '0' {
			return false
		}
	}
	return true
}

func gitChangedFiles(repo, base, head string) ([]string, bool) {
	base = strings.TrimSpace(base)
	head = strings.TrimSpace(head)
	if isZeroSHA(base) || isZeroSHA(head) {
		return nil, true
	}
	if !gitCommitExists(repo, base) || !gitCommitExists(repo, head) {
		return nil, true
	}
	cmd := exec.Command("git", "-C", repo, "diff", "--name-only", base+".."+head)
	windowgate.ConfigureBackgroundCommand(cmd)
	out, err := cmd.Output()
	if err != nil {
		return nil, true
	}
	var files []string
	for _, line := range strings.Split(string(out), "\n") {
		if f := strings.TrimSpace(line); f != "" {
			files = append(files, filepath.ToSlash(f))
		}
	}
	return files, false
}

func gitCommitExists(repo, rev string) bool {
	cmd := exec.Command("git", "-C", repo, "rev-parse", "--verify", "--quiet", rev+"^{commit}")
	windowgate.ConfigureBackgroundCommand(cmd)
	return cmd.Run() == nil
}

func isDocOnlyFile(f string) bool {
	if f == "llms.txt" {
		return true
	}
	if strings.HasPrefix(f, "docs/") || strings.HasPrefix(f, ".agents/") || strings.HasPrefix(f, ".claude/") {
		return true
	}
	return strings.HasSuffix(strings.ToLower(f), ".md")
}

func isFailClosedFile(f string) bool {
	switch f {
	case "go.mod", "go.sum", "go.work", "go.work.sum",
		".github/workflows/ci-fast.yml",
		".github/ci-fast-package-weights.json":
		return true
	}
	return false
}

// ScopePackages maps changed files to owning packages and computes the
// reverse-dependency closure across Imports, TestImports, and XTestImports.
// It fails closed to the full package list (mode "full") when forceFull is
// true or when a changed non-doc file cannot be safely scoped to a package.
func ScopePackages(pkgs []GoPackage, repoDir string, changedFiles []string, forceFull bool) ([]string, string) {
	pkgSet := make(map[string]bool, len(pkgs))
	var allPkgs []string
	pkgByDir := make(map[string]string, len(pkgs))

	absRepo, err := filepath.Abs(repoDir)
	if err != nil {
		absRepo = repoDir
	}

	for _, p := range pkgs {
		if p.ImportPath == "" {
			continue
		}
		if !pkgSet[p.ImportPath] {
			pkgSet[p.ImportPath] = true
			allPkgs = append(allPkgs, p.ImportPath)
		}
		if p.Dir != "" {
			var rel string
			if filepath.IsAbs(p.Dir) {
				if r, err := filepath.Rel(absRepo, p.Dir); err == nil {
					rel = filepath.ToSlash(filepath.Clean(r))
				}
			} else {
				rel = filepath.ToSlash(filepath.Clean(p.Dir))
			}
			if rel != "" && !strings.HasPrefix(rel, "..") {
				pkgByDir[rel] = p.ImportPath
			}
		}
	}
	sort.Strings(allPkgs)

	if forceFull {
		return allPkgs, "full"
	}

	seeds := map[string]bool{}
	for _, raw := range changedFiles {
		f := strings.TrimPrefix(filepath.ToSlash(strings.TrimSpace(raw)), "./")
		if f == "" {
			continue
		}
		if isDocOnlyFile(f) {
			continue
		}
		if isFailClosedFile(f) {
			return allPkgs, "full"
		}
		dir := path.Dir(f)
		if strings.HasSuffix(f, ".go") {
			owner, ok := pkgByDir[dir]
			if !ok {
				return allPkgs, "full"
			}
			seeds[owner] = true
			continue
		}
		if owner, ok := owningPackageForAsset(f, dir, pkgByDir); ok {
			seeds[owner] = true
			continue
		}
		return allPkgs, "full"
	}

	if len(seeds) == 0 {
		return nil, "scoped"
	}

	revDeps := make(map[string][]string)
	for _, p := range pkgs {
		if p.ImportPath == "" {
			continue
		}
		seenImp := map[string]bool{}
		for _, list := range [][]string{p.Imports, p.TestImports, p.XTestImports} {
			for _, imp := range list {
				if pkgSet[imp] && !seenImp[imp] {
					seenImp[imp] = true
					revDeps[imp] = append(revDeps[imp], p.ImportPath)
				}
			}
		}
	}

	affected := make(map[string]bool, len(seeds))
	queue := make([]string, 0, len(seeds))
	for s := range seeds {
		affected[s] = true
		queue = append(queue, s)
	}
	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		for _, caller := range revDeps[curr] {
			if !affected[caller] {
				affected[caller] = true
				queue = append(queue, caller)
			}
		}
	}

	out := make([]string, 0, len(affected))
	for p := range affected {
		out = append(out, p)
	}
	sort.Strings(out)
	return out, "scoped"
}

func owningPackageForAsset(file, dir string, pkgByDir map[string]string) (string, bool) {
	if dir != "." {
		if owner, ok := pkgByDir[dir]; ok {
			return owner, true
		}
	}
	for cur := dir; cur != "." && cur != "/"; cur = path.Dir(cur) {
		base := path.Base(cur)
		parent := path.Dir(cur)
		if base == "testdata" {
			if owner, ok := pkgByDir[parent]; ok {
				return owner, true
			}
		}
	}
	return "", false
}
