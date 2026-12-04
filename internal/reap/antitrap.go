package reap

import (
	"bytes"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

const defaultModulePath = "github.com/anthony-chaudhary/fak"

var skipWalkDirs = map[string]bool{
	".git":         true,
	".worktrees":   true,
	"_scratch":     true,
	"node_modules": true,
	"vendor":       true,
	".archive":     true,
}

func shouldSkipDir(rel string, name string) bool {
	if skipWalkDirs[name] {
		return true
	}
	if filepath.ToSlash(rel) == "docs/_witnesses" {
		return true
	}
	return false
}

func resolveRoot(root string) string {
	if root == "" {
		root = "."
	}
	abs, err := filepath.Abs(root)
	if err != nil {
		return filepath.ToSlash(filepath.Clean(root))
	}
	return filepath.ToSlash(abs)
}

func detectPeerRoot(root, peerRoot string) string {
	if peerRoot != "" {
		return filepath.ToSlash(peerRoot)
	}
	candidate := filepath.Join(filepath.FromSlash(root), "..", "fak-private")
	info, err := os.Stat(candidate)
	if err == nil && info.IsDir() {
		abs, err := filepath.Abs(candidate)
		if err == nil {
			return filepath.ToSlash(abs)
		}
		return filepath.ToSlash(candidate)
	}
	return ""
}

func normalizeTarget(root, target string) string {
	t := strings.TrimSpace(target)
	t = filepath.ToSlash(t)
	rootSlash := filepath.ToSlash(root)
	if strings.HasPrefix(t, rootSlash+"/") {
		t = strings.TrimPrefix(t, rootSlash+"/")
	}
	t = strings.TrimPrefix(t, "./")
	t = strings.TrimPrefix(t, "/")
	t = path.Clean(t)
	if t == "." {
		return ""
	}
	return t
}

func readModulePath(root string) string {
	data, err := os.ReadFile(filepath.Join(filepath.FromSlash(root), "go.mod"))
	if err != nil {
		return defaultModulePath
	}
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "module ") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				return fields[1]
			}
		}
	}
	return defaultModulePath
}

type indexedGoFile struct {
	repo         string
	relPath      string
	pkgDir       string
	hasBuildTag  bool
	imports      []string
	embeds       []indexedEmbed
	reflectLines []indexedLine
}

type indexedEmbed struct {
	line     int
	patterns []string
}

type indexedLine struct {
	line int
	text string
}

type indexedSurfaceFile struct {
	relPath string
	lines   []string
}

type repoIndex struct {
	root         string
	peerRoot     string
	modPath      string
	goFiles      []indexedGoFile
	surfaceFiles []indexedSurfaceFile
	architest    []string
	pkgWeights   map[string][]string
	mdFiles      []indexedSurfaceFile
}

var buildTagSuffixes = []string{
	"_linux.go", "_darwin.go", "_windows.go", "_freebsd.go",
	"_amd64.go", "_arm64.go", "_386.go", "_cuda.go", "_metal.go",
	"_wip.go", "_unix.go",
}

func hasBuildConstraint(relPath string, head []byte) bool {
	low := strings.ToLower(relPath)
	for _, suf := range buildTagSuffixes {
		if strings.HasSuffix(low, suf) {
			return true
		}
	}
	for _, line := range bytes.Split(head, []byte("\n")) {
		trimmed := strings.TrimSpace(string(line))
		if strings.HasPrefix(trimmed, "//go:build") || strings.HasPrefix(trimmed, "// +build") {
			return true
		}
		if strings.HasPrefix(trimmed, "package ") {
			break
		}
	}
	return false
}

func buildRepoIndex(root, peerRoot string) (*repoIndex, error) {
	idx := &repoIndex{
		root:       root,
		peerRoot:   peerRoot,
		modPath:    readModulePath(root),
		pkgWeights: make(map[string][]string),
	}
	if err := idx.scanGoRepo("fak", root); err != nil {
		return nil, err
	}
	if peerRoot != "" {
		_ = idx.scanGoRepo("fak-private", peerRoot)
	}
	idx.scanSurfaces()
	idx.scanCompanions()
	return idx, nil
}

func (idx *repoIndex) scanGoRepo(repoName, repoRoot string) error {
	fset := token.NewFileSet()
	rootOS := filepath.FromSlash(repoRoot)
	return filepath.WalkDir(rootOS, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		relOS, err := filepath.Rel(rootOS, p)
		if err != nil {
			return nil
		}
		rel := filepath.ToSlash(relOS)
		if d.IsDir() {
			if rel != "." && shouldSkipDir(rel, d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(rel, ".go") {
			return nil
		}
		data, err := os.ReadFile(p)
		if err != nil {
			return nil
		}
		gf := indexedGoFile{
			repo:        repoName,
			relPath:     rel,
			pkgDir:      path.Dir(rel),
			hasBuildTag: hasBuildConstraint(rel, data),
		}
		fileAST, parseErr := parser.ParseFile(fset, p, data, parser.ImportsOnly)
		if parseErr == nil && fileAST != nil {
			for _, imp := range fileAST.Imports {
				val, unqErr := strconv.Unquote(imp.Path.Value)
				if unqErr == nil {
					gf.imports = append(gf.imports, val)
				}
			}
		}
		lines := strings.Split(string(data), "\n")
		for i, line := range lines {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, "//go:embed ") {
				pats := strings.Fields(strings.TrimPrefix(trimmed, "//go:embed "))
				if len(pats) > 0 {
					gf.embeds = append(gf.embeds, indexedEmbed{line: i + 1, patterns: pats})
				}
			}
			if strings.Contains(line, "MethodByName") || strings.Contains(line, "Register") {
				gf.reflectLines = append(gf.reflectLines, indexedLine{line: i + 1, text: line})
			}
		}
		idx.goFiles = append(idx.goFiles, gf)
		return nil
	})
}

func (idx *repoIndex) scanSurfaces() {
	rootOS := filepath.FromSlash(idx.root)
	exact := []string{
		"Makefile",
		"cmd/fak/verbs_gen.go",
		"internal/devindex/verbs.go",
	}
	for _, rel := range exact {
		if data, err := os.ReadFile(filepath.Join(rootOS, filepath.FromSlash(rel))); err == nil {
			idx.surfaceFiles = append(idx.surfaceFiles, indexedSurfaceFile{
				relPath: rel,
				lines:   strings.Split(string(data), "\n"),
			})
		}
	}
	globPatterns := []string{
		".github/workflows/*.yml",
		".claude/skills/*/SKILL.md",
		".agents/skills/*/SKILL.md",
	}
	for _, pat := range globPatterns {
		matches, err := filepath.Glob(filepath.Join(rootOS, filepath.FromSlash(pat)))
		if err != nil {
			continue
		}
		for _, m := range matches {
			relOS, err := filepath.Rel(rootOS, m)
			if err != nil {
				continue
			}
			if data, err := os.ReadFile(m); err == nil {
				idx.surfaceFiles = append(idx.surfaceFiles, indexedSurfaceFile{
					relPath: filepath.ToSlash(relOS),
					lines:   strings.Split(string(data), "\n"),
				})
			}
		}
	}
}

func (idx *repoIndex) scanCompanions() {
	rootOS := filepath.FromSlash(idx.root)
	if data, err := os.ReadFile(filepath.Join(rootOS, filepath.FromSlash("internal/architest/architest_test.go"))); err == nil {
		idx.architest = strings.Split(string(data), "\n")
	}
	if matches, err := filepath.Glob(filepath.Join(rootOS, ".github", "*-package-weights.json")); err == nil {
		for _, m := range matches {
			relOS, err := filepath.Rel(rootOS, m)
			if err != nil {
				continue
			}
			if data, err := os.ReadFile(m); err == nil {
				idx.pkgWeights[filepath.ToSlash(relOS)] = strings.Split(string(data), "\n")
			}
		}
	}
	for _, topDoc := range []string{"README.md", "INDEX.md"} {
		if data, err := os.ReadFile(filepath.Join(rootOS, topDoc)); err == nil {
			idx.mdFiles = append(idx.mdFiles, indexedSurfaceFile{
				relPath: topDoc,
				lines:   strings.Split(string(data), "\n"),
			})
		}
	}
	docsDir := filepath.Join(rootOS, "docs")
	if info, err := os.Stat(docsDir); err == nil && info.IsDir() {
		_ = filepath.WalkDir(docsDir, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			relOS, err := filepath.Rel(rootOS, p)
			if err != nil {
				return nil
			}
			rel := filepath.ToSlash(relOS)
			if d.IsDir() {
				if shouldSkipDir(rel, d.Name()) {
					return filepath.SkipDir
				}
				return nil
			}
			if strings.HasSuffix(strings.ToLower(rel), ".md") {
				if data, err := os.ReadFile(p); err == nil {
					idx.mdFiles = append(idx.mdFiles, indexedSurfaceFile{
						relPath: rel,
						lines:   strings.Split(string(data), "\n"),
					})
				}
			}
			return nil
		})
	}
}

func CheckTargets(opts CheckOptions, targets []string) ([]CheckResult, error) {
	root := resolveRoot(opts.Root)
	peerRoot := detectPeerRoot(root, opts.PeerRoot)
	idx, err := buildRepoIndex(root, peerRoot)
	if err != nil {
		return nil, err
	}
	results := make([]CheckResult, 0, len(targets))
	for _, raw := range targets {
		target := normalizeTarget(root, raw)
		if target == "" {
			continue
		}
		results = append(results, idx.checkOne(target))
	}
	return results, nil
}

var mdLinkRe = regexp.MustCompile(`\]\(([^)#\s]+)`)

func (idx *repoIndex) checkOne(target string) CheckResult {
	res := CheckResult{
		Target: target,
	}
	if target == "internal/abi" || strings.HasPrefix(target, "internal/abi/") {
		res.Traps = append(res.Traps, TrapHit{
			Kind:   TrapFrozenABI,
			File:   target,
			Detail: "frozen ABI surface cannot be reaped",
		})
	}
	isPublicPkg := target == "pkg" || strings.HasPrefix(target, "pkg/")
	if isPublicPkg {
		res.Traps = append(res.Traps, TrapHit{
			Kind:   TrapPublicPkg,
			File:   target,
			Detail: "public pkg/ contract requires peer-repo verification",
		})
	}

	targetPkg := target
	if strings.HasSuffix(target, ".go") {
		targetPkg = path.Dir(target)
	}
	importTarget := idx.modPath + "/" + targetPkg

	for _, gf := range idx.goFiles {
		if gf.repo == "fak" && (gf.relPath == target || strings.HasPrefix(gf.relPath, target+"/")) {
			continue
		}
		for _, imp := range gf.imports {
			if imp == importTarget || strings.HasPrefix(imp, importTarget+"/") {
				res.Refs = append(res.Refs, RefHit{
					Repo:   gf.repo,
					File:   gf.relPath,
					Kind:   "go_import",
					Detail: "imports " + imp,
				})
				if gf.hasBuildTag {
					res.Traps = append(res.Traps, TrapHit{
						Kind:   TrapBuildTag,
						File:   gf.relPath,
						Detail: "build-tagged file imports " + imp,
					})
				}
				if isPublicPkg && gf.repo == "fak-private" {
					res.Traps = append(res.Traps, TrapHit{
						Kind:   TrapPublicPkg,
						File:   gf.relPath,
						Detail: "fak-private imports " + imp,
					})
				}
			}
		}
		for _, emb := range gf.embeds {
			for _, pat := range emb.patterns {
				joined := path.Clean(path.Join(gf.pkgDir, pat))
				if joined == target || strings.HasPrefix(target, joined+"/") || strings.HasPrefix(joined, target+"/") {
					res.Traps = append(res.Traps, TrapHit{
						Kind:   TrapGoEmbed,
						File:   gf.relPath,
						Line:   emb.line,
						Detail: "go:embed matches " + pat,
					})
					res.Refs = append(res.Refs, RefHit{
						Repo:   gf.repo,
						File:   gf.relPath,
						Line:   emb.line,
						Kind:   "go_embed",
						Detail: pat,
					})
					continue
				}
				if matched, _ := path.Match(joined, target); matched {
					res.Traps = append(res.Traps, TrapHit{
						Kind:   TrapGoEmbed,
						File:   gf.relPath,
						Line:   emb.line,
						Detail: "go:embed glob matches " + pat,
					})
					res.Refs = append(res.Refs, RefHit{
						Repo:   gf.repo,
						File:   gf.relPath,
						Line:   emb.line,
						Kind:   "go_embed",
						Detail: pat,
					})
				}
			}
		}
		for _, rl := range gf.reflectLines {
			if strings.Contains(rl.text, target) || (targetPkg != "." && strings.Contains(rl.text, targetPkg)) {
				res.Traps = append(res.Traps, TrapHit{
					Kind:   TrapReflectDispatch,
					File:   gf.relPath,
					Line:   rl.line,
					Detail: "dynamic dispatch/registry reference",
				})
			}
		}
	}

	idx.checkTargetInitFuncs(target, &res)

	for _, sf := range idx.surfaceFiles {
		if sf.relPath == target {
			continue
		}
		for i, line := range sf.lines {
			if strings.Contains(line, target) {
				res.Traps = append(res.Traps, TrapHit{
					Kind:   TrapSurfaceRef,
					File:   sf.relPath,
					Line:   i + 1,
					Detail: "surface reference to " + target,
				})
				res.Refs = append(res.Refs, RefHit{
					Repo:   "fak",
					File:   sf.relPath,
					Line:   i + 1,
					Kind:   "surface_ref",
					Detail: strings.TrimSpace(line),
				})
			}
		}
	}

	idx.findCompanions(target, targetPkg, &res)
	finalizeVerdict(&res)
	return res
}

func (idx *repoIndex) checkTargetInitFuncs(target string, res *CheckResult) {
	rootOS := filepath.FromSlash(idx.root)
	fullTarget := filepath.Join(rootOS, filepath.FromSlash(target))
	info, err := os.Stat(fullTarget)
	if err != nil {
		return
	}
	var goPaths []string
	if info.IsDir() {
		entries, err := os.ReadDir(fullTarget)
		if err != nil {
			return
		}
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(e.Name(), ".go") && !strings.HasSuffix(e.Name(), "_test.go") {
				goPaths = append(goPaths, filepath.Join(fullTarget, e.Name()))
			}
		}
	} else if strings.HasSuffix(target, ".go") {
		goPaths = append(goPaths, fullTarget)
	}
	fset := token.NewFileSet()
	for _, gp := range goPaths {
		f, err := parser.ParseFile(fset, gp, nil, 0)
		if err != nil || f == nil {
			continue
		}
		for _, decl := range f.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if ok && fn.Recv == nil && fn.Name.Name == "init" {
				relOS, _ := filepath.Rel(rootOS, gp)
				res.Traps = append(res.Traps, TrapHit{
					Kind:   TrapReflectDispatch,
					File:   filepath.ToSlash(relOS),
					Line:   fset.Position(fn.Pos()).Line,
					Detail: "target defines func init()",
				})
			}
		}
	}
}

func (idx *repoIndex) findCompanions(target, targetPkg string, res *CheckResult) {
	if strings.HasPrefix(targetPkg, "internal/") {
		pkgName := strings.TrimPrefix(targetPkg, "internal/")
		inTierMap := false
		keyPat := `"` + pkgName + `":`
		for i, line := range idx.architest {
			if strings.Contains(line, "var tier = map[string]int") {
				inTierMap = true
				continue
			}
			if inTierMap {
				if strings.TrimSpace(line) == "}" {
					break
				}
				if strings.Contains(line, keyPat) {
					res.Companions = append(res.Companions, CompanionSite{
						Kind:   "architest_tier",
						File:   "internal/architest/architest_test.go",
						Line:   i + 1,
						Detail: strings.TrimSpace(line),
					})
				}
			}
		}
	}

	fullPkg := idx.modPath + "/" + targetPkg
	weightFiles := make([]string, 0, len(idx.pkgWeights))
	for wf := range idx.pkgWeights {
		weightFiles = append(weightFiles, wf)
	}
	sort.Strings(weightFiles)
	for _, wf := range weightFiles {
		for i, line := range idx.pkgWeights[wf] {
			if strings.Contains(line, `"`+fullPkg+`"`) {
				res.Companions = append(res.Companions, CompanionSite{
					Kind:   "package_weight",
					File:   wf,
					Line:   i + 1,
					Detail: fullPkg,
				})
			}
		}
	}

	for _, mf := range idx.mdFiles {
		if mf.relPath == target {
			continue
		}
		dir := path.Dir(mf.relPath)
		for i, line := range mf.lines {
			for _, m := range mdLinkRe.FindAllStringSubmatch(line, -1) {
				link := m[1]
				resolved := path.Clean(path.Join(dir, link))
				if resolved == target || strings.TrimPrefix(link, "/") == target {
					res.Companions = append(res.Companions, CompanionSite{
						Kind:   "markdown_link",
						File:   mf.relPath,
						Line:   i + 1,
						Detail: link,
					})
				}
			}
		}
	}

	rootOS := filepath.FromSlash(idx.root)
	if strings.HasSuffix(target, ".go") && !strings.HasSuffix(target, "_test.go") {
		paired := strings.TrimSuffix(target, ".go") + "_test.go"
		if _, err := os.Stat(filepath.Join(rootOS, filepath.FromSlash(paired))); err == nil {
			res.Companions = append(res.Companions, CompanionSite{
				Kind:   "paired_test",
				File:   paired,
				Detail: "paired test file",
			})
		}
	} else if info, err := os.Stat(filepath.Join(rootOS, filepath.FromSlash(target))); err == nil && info.IsDir() {
		if entries, err := os.ReadDir(filepath.Join(rootOS, filepath.FromSlash(target))); err == nil {
			for _, e := range entries {
				if !e.IsDir() && strings.HasSuffix(e.Name(), "_test.go") {
					res.Companions = append(res.Companions, CompanionSite{
						Kind:   "paired_test",
						File:   path.Join(target, e.Name()),
						Detail: "package test file",
					})
				}
			}
		}
	}
}

func isLowRiskArtifact(target string) bool {
	low := strings.ToLower(target)
	return strings.HasSuffix(low, ".md") ||
		strings.HasSuffix(low, ".txt") ||
		strings.HasSuffix(low, ".json") ||
		strings.HasSuffix(low, ".yaml") ||
		strings.HasSuffix(low, ".yml") ||
		strings.Contains(low, "/testdata") ||
		strings.HasSuffix(low, "testdata")
}

func finalizeVerdict(res *CheckResult) {
	for _, t := range res.Traps {
		if t.Kind == TrapFrozenABI {
			res.Tier = R2
			res.Verdict = VerdictBlocked
			res.Reason = t.Detail
			return
		}
	}
	if len(res.Traps) > 0 {
		res.Tier = R2
		res.Verdict = VerdictHold
		res.Reason = res.Traps[0].Detail
		return
	}
	for _, r := range res.Refs {
		if r.Kind == "go_import" {
			res.Tier = R2
			res.Verdict = VerdictHold
			res.Reason = r.Repo + " " + r.File + ": " + r.Detail
			return
		}
	}
	if isLowRiskArtifact(res.Target) {
		res.Tier = R0
		res.Verdict = VerdictAllowR0
		res.Reason = "no traps or live references"
		return
	}
	res.Tier = R1
	res.Verdict = VerdictAllowR1
	res.Reason = "no traps or live references"
}
