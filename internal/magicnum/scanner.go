package magicnum

import (
	"bytes"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

func Scan(opts Options) (*Report, error) {
	if len(opts.Repos) == 0 {
		return nil, fmt.Errorf("magicnum: at least one repo spec is required")
	}
	minDup := opts.MinDuplicate
	if minDup <= 0 {
		minDup = 2
	}

	var allFindings []Finding
	scannedFiles := 0
	pkgSet := make(map[string]bool)

	for _, spec := range opts.Repos {
		absRoot, err := filepath.Abs(spec.Root)
		if err != nil {
			return nil, fmt.Errorf("magicnum: resolve root %q: %w", spec.Root, err)
		}
		repoName := spec.Name
		if repoName == "" {
			repoName = filepath.Base(absRoot)
		}

		fset := token.NewFileSet()
		err = filepath.WalkDir(absRoot, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			rel, err := filepath.Rel(absRoot, path)
			if err != nil {
				return err
			}
			rel = filepath.ToSlash(rel)
			base := d.Name()

			if d.IsDir() {
				if rel != "." && shouldSkipDir(base) {
					return filepath.SkipDir
				}
				return nil
			}

			if shouldSkipFile(base) {
				return nil
			}

			src, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			if isGeneratedSource(src) {
				return nil
			}

			file, err := parser.ParseFile(fset, path, src, parser.ParseComments)
			if err != nil {
				return nil
			}
			if hasGeneratedComment(file) {
				return nil
			}

			scannedFiles++
			pkgDir := filepath.ToSlash(filepath.Dir(rel))
			pkgSet[repoName+":"+pkgDir] = true

			findings := extractFileFindings(fset, file, repoName, pkgDir, rel)
			allFindings = append(allFindings, findings...)
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("magicnum: walk %q: %w", absRoot, err)
		}
	}

	return buildReport(allFindings, scannedFiles, len(pkgSet), minDup), nil
}

func shouldSkipDir(name string) bool {
	if strings.HasPrefix(name, "_scratch") {
		return true
	}
	switch name {
	case "fak", "fleet-runs", ".worktrees", ".git", "vendor", "node_modules":
		return true
	}
	return false
}

func shouldSkipFile(name string) bool {
	if !strings.HasSuffix(name, ".go") {
		return true
	}
	if strings.HasSuffix(name, "_test.go") || strings.HasSuffix(name, ".pb.go") {
		return true
	}
	return false
}

func isGeneratedSource(src []byte) bool {
	limit := len(src)
	if limit > 1024 {
		limit = 1024
	}
	return bytes.Contains(src[:limit], []byte("// Code generated"))
}

func hasGeneratedComment(file *ast.File) bool {
	for _, cg := range file.Comments {
		if cg.Pos() > file.Package {
			break
		}
		for _, c := range cg.List {
			if strings.Contains(c.Text, "Code generated") {
				return true
			}
		}
	}
	return false
}

func buildReport(findings []Finding, totalFiles, totalPackages, minDup int) *Report {
	if findings == nil {
		findings = []Finding{}
	}
	sort.Slice(findings, func(i, j int) bool {
		a, b := findings[i], findings[j]
		if a.Repo != b.Repo {
			return a.Repo < b.Repo
		}
		if a.Package != b.Package {
			return a.Package < b.Package
		}
		if a.File != b.File {
			return a.File < b.File
		}
		if a.Line != b.Line {
			return a.Line < b.Line
		}
		return a.Column < b.Column
	})

	byCat := make(map[Category]int)
	repoMap := make(map[string]*RepoSummary)
	repoPkgSeen := make(map[string]map[string]bool)
	pkgMap := make(map[string]*PackageSummary)

	type dupKey struct {
		literal  string
		category Category
	}
	type dupAcc struct {
		count int
		repos map[string]bool
		pkgs  map[string]bool
		first string
	}
	dupMap := make(map[dupKey]*dupAcc)

	for _, f := range findings {
		byCat[f.Category]++

		rs, ok := repoMap[f.Repo]
		if !ok {
			rs = &RepoSummary{
				Repo:       f.Repo,
				ByCategory: make(map[Category]int),
			}
			repoMap[f.Repo] = rs
			repoPkgSeen[f.Repo] = make(map[string]bool)
		}
		rs.Total++
		rs.ByCategory[f.Category]++
		if !repoPkgSeen[f.Repo][f.Package] {
			repoPkgSeen[f.Repo][f.Package] = true
			rs.Packages++
		}

		pkKey := f.Repo + ":" + f.Package
		ps, ok := pkgMap[pkKey]
		if !ok {
			ps = &PackageSummary{
				Repo:       f.Repo,
				Package:    f.Package,
				ByCategory: make(map[Category]int),
			}
			pkgMap[pkKey] = ps
		}
		ps.Total++
		ps.ByCategory[f.Category]++

		dk := dupKey{literal: f.Literal, category: f.Category}
		da, ok := dupMap[dk]
		if !ok {
			da = &dupAcc{
				repos: make(map[string]bool),
				pkgs:  make(map[string]bool),
				first: fmt.Sprintf("%s:%d", f.File, f.Line),
			}
			dupMap[dk] = da
		}
		da.count++
		da.repos[f.Repo] = true
		da.pkgs[f.Repo+":"+f.Package] = true
	}

	repos := make([]RepoSummary, 0, len(repoMap))
	for _, rs := range repoMap {
		repos = append(repos, *rs)
	}
	sort.Slice(repos, func(i, j int) bool {
		return repos[i].Repo < repos[j].Repo
	})

	packages := make([]PackageSummary, 0, len(pkgMap))
	for _, ps := range pkgMap {
		packages = append(packages, *ps)
	}
	sort.Slice(packages, func(i, j int) bool {
		if packages[i].Repo != packages[j].Repo {
			return packages[i].Repo < packages[j].Repo
		}
		return packages[i].Package < packages[j].Package
	})

	duplicates := make([]DuplicateLiteral, 0)
	for dk, da := range dupMap {
		if da.count < minDup {
			continue
		}
		rList := sortedKeys(da.repos)
		pList := sortedKeys(da.pkgs)
		duplicates = append(duplicates, DuplicateLiteral{
			Literal:  dk.literal,
			Category: dk.category,
			Count:    da.count,
			Repos:    rList,
			Packages: pList,
			Sample:   da.first,
		})
	}
	sort.Slice(duplicates, func(i, j int) bool {
		if duplicates[i].Count != duplicates[j].Count {
			return duplicates[i].Count > duplicates[j].Count
		}
		if duplicates[i].Category != duplicates[j].Category {
			return duplicates[i].Category < duplicates[j].Category
		}
		return duplicates[i].Literal < duplicates[j].Literal
	})

	return &Report{
		Summary: Summary{
			TotalFindings: len(findings),
			TotalFiles:    totalFiles,
			TotalPackages: totalPackages,
			ByCategory:    byCat,
		},
		Repos:      repos,
		Packages:   packages,
		Duplicates: duplicates,
		Findings:   findings,
	}
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func FormatJSON(r *Report) ([]byte, error) {
	return json.MarshalIndent(r, "", "  ")
}

func FormatSummary(r *Report) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Magic Number Audit: %d findings across %d files (%d packages)\n",
		r.Summary.TotalFindings, r.Summary.TotalFiles, r.Summary.TotalPackages)

	cats := []Category{
		CategoryTimeoutDuration,
		CategoryRetryBackoff,
		CategoryCapacityBudget,
		CategoryThresholdWeight,
		CategoryPortNetwork,
		CategoryOtherMagic,
	}
	b.WriteString("Categories:")
	for _, c := range cats {
		fmt.Fprintf(&b, " %s=%d", c, r.Summary.ByCategory[c])
	}
	b.WriteString("\n")

	if len(r.Repos) > 0 {
		b.WriteString("\nRepos:\n")
		for _, rs := range r.Repos {
			fmt.Fprintf(&b, "  - %s: %d findings (%d packages)\n", rs.Repo, rs.Total, rs.Packages)
		}
	}

	if len(r.Packages) > 0 {
		topPkgs := append([]PackageSummary(nil), r.Packages...)
		sort.Slice(topPkgs, func(i, j int) bool {
			if topPkgs[i].Total != topPkgs[j].Total {
				return topPkgs[i].Total > topPkgs[j].Total
			}
			if topPkgs[i].Repo != topPkgs[j].Repo {
				return topPkgs[i].Repo < topPkgs[j].Repo
			}
			return topPkgs[i].Package < topPkgs[j].Package
		})
		limit := len(topPkgs)
		if limit > 15 {
			limit = 15
		}
		b.WriteString("\nTop Packages:\n")
		for _, ps := range topPkgs[:limit] {
			fmt.Fprintf(&b, "  - %s/%s: %d\n", ps.Repo, ps.Package, ps.Total)
		}
	}

	if len(r.Duplicates) > 0 {
		limit := len(r.Duplicates)
		if limit > 15 {
			limit = 15
		}
		b.WriteString("\nTop Duplicated Literals:\n")
		for _, d := range r.Duplicates[:limit] {
			fmt.Fprintf(&b, "  - %s (%s): %d occurrences (sample %s)\n", d.Literal, d.Category, d.Count, d.Sample)
		}
	}

	return b.String()
}
