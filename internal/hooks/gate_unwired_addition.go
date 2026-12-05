package hooks

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"
)

const unwiredAdditionGate = "UNWIRED_ADDITION"

// gateUnwiredAddition blocks newly added internal/*.go production files whose
// exported functions/types have zero references in any other non-test Go file
// (either in the same package or in any other staged non-test Go file).
// Intentional incomplete WIP must carry a `//go:build wip_<feature>` fence.
func gateUnwiredAddition(d *StagedDiff) ([]Finding, error) {
	var candidates []string
	seen := map[string]bool{}
	for _, raw := range d.AddedPaths {
		rel := strings.TrimPrefix(filepath.ToSlash(raw), "fak/")
		if seen[rel] {
			continue
		}
		if !isInternalProdGoCandidate(rel) {
			continue
		}
		seen[rel] = true
		candidates = append(candidates, rel)
	}
	sort.Strings(candidates)
	d.NoteCandidates(unwiredAdditionGate, len(candidates), "newly added internal production .go file(s) checked")
	if len(candidates) == 0 {
		return nil, nil
	}

	// Lazy cache of tokenized peer non-test .go files so multi-file commits do not re-parse.
	peerTokens := map[string]map[string]bool{}
	tokensFor := func(rel string) map[string]bool {
		if toks, ok := peerTokens[rel]; ok {
			return toks
		}
		body, ok := readStagedOrAddedBytes(d, rel)
		if !ok {
			peerTokens[rel] = nil
			return nil
		}
		toks := map[string]bool{}
		for _, code := range codeOnlyLines(string(body)) {
			for _, ident := range deadCodeIdentRE.FindAllString(code, -1) {
				toks[ident] = true
			}
		}
		peerTokens[rel] = toks
		return toks
	}

	var findings []Finding
	for _, rel := range candidates {
		body, ok := readStagedOrAddedBytes(d, rel)
		if !ok || len(body) == 0 {
			continue
		}
		if hasWIPOrIgnoreBuildTag(string(body)) {
			continue
		}
		syms, isMainOrInit, err := exportedTopLevelDecls(rel, body)
		if err != nil || isMainOrInit || len(syms) == 0 {
			continue
		}

		pkgDir := path.Dir(rel)
		peers := collectExternalProdPeers(d, rel, pkgDir)
		wired := false
		for _, peer := range peers {
			toks := tokensFor(peer)
			if len(toks) == 0 {
				continue
			}
			for _, sym := range syms {
				if toks[sym] {
					wired = true
					break
				}
			}
			if wired {
				break
			}
		}
		if wired {
			continue
		}

		findings = append(findings, Finding{
			Gate: unwiredAdditionGate,
			File: rel,
			Detail: fmt.Sprintf(
				"newly added %s declares %s with 0 production callers in %s or staged files — wire a real production caller in this commit, or fence incomplete WIP with `//go:build wip_<feature>` (ALLOW_UNWIRED_ADDITION=1 skips once)",
				rel, sampleSymbolNames(syms, 3), pkgDir),
		})
	}
	return findings, nil
}

func isInternalProdGoCandidate(rel string) bool {
	if !strings.HasPrefix(rel, "internal/") || !strings.HasSuffix(rel, ".go") || strings.HasSuffix(rel, "_test.go") {
		return false
	}
	if path.Base(rel) == "doc.go" || deadCodeExcluded(rel) {
		return false
	}
	return true
}

func readStagedOrAddedBytes(d *StagedDiff, rel string) ([]byte, bool) {
	if b, ok := d.FileBytes(rel); ok {
		return b, true
	}
	lines, ok := d.AddedByFile[rel]
	if !ok || len(lines) == 0 {
		return nil, false
	}
	var b strings.Builder
	for i, al := range lines {
		if i > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(al.Text)
	}
	return []byte(b.String()), true
}

func hasWIPOrIgnoreBuildTag(src string) bool {
	for _, raw := range strings.Split(src, "\n") {
		line := strings.TrimSpace(raw)
		if strings.HasPrefix(line, "package ") {
			break
		}
		if strings.HasPrefix(line, "//go:build ") || strings.HasPrefix(line, "// +build ") {
			if strings.Contains(line, "wip_") || strings.Contains(line, "ignore") {
				return true
			}
		}
	}
	return false
}

func exportedTopLevelDecls(rel string, src []byte) (syms []string, skip bool, err error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, rel, src, 0)
	if err != nil {
		return nil, false, err
	}
	if file.Name != nil && file.Name.Name == "main" {
		return nil, true, nil
	}
	seen := map[string]bool{}
	for _, decl := range file.Decls {
		switch d := decl.(type) {
		case *ast.FuncDecl:
			if d.Recv == nil && d.Name.Name == "init" {
				return nil, true, nil
			}
			if d.Recv == nil && d.Name.IsExported() && !seen[d.Name.Name] {
				seen[d.Name.Name] = true
				syms = append(syms, d.Name.Name)
			}
		case *ast.GenDecl:
			if d.Tok != token.TYPE {
				continue
			}
			for _, spec := range d.Specs {
				ts, ok := spec.(*ast.TypeSpec)
				if ok && ts.Name.IsExported() && !seen[ts.Name.Name] {
					seen[ts.Name.Name] = true
					syms = append(syms, ts.Name.Name)
				}
			}
		}
	}
	return syms, false, nil
}

func collectExternalProdPeers(d *StagedDiff, selfRel, pkgDir string) []string {
	peerSet := map[string]bool{}
	add := func(raw string) {
		rel := strings.TrimPrefix(filepath.ToSlash(raw), "fak/")
		if rel == "" || rel == selfRel || !strings.HasSuffix(rel, ".go") || strings.HasSuffix(rel, "_test.go") || deadCodeExcluded(rel) {
			return
		}
		peerSet[rel] = true
	}

	prefix := pkgDir + "/"
	for _, p := range d.IndexPaths {
		norm := strings.TrimPrefix(filepath.ToSlash(p), "fak/")
		if strings.HasPrefix(norm, prefix) && !strings.Contains(strings.TrimPrefix(norm, prefix), "/") {
			add(norm)
		}
	}
	if d.Root != "" {
		if entries, err := os.ReadDir(filepath.Join(d.Root, filepath.FromSlash(pkgDir))); err == nil {
			for _, e := range entries {
				if !e.IsDir() {
					add(path.Join(pkgDir, e.Name()))
				}
			}
		}
	}
	for _, p := range d.StagedPaths {
		add(p)
	}
	for p := range d.AddedByFile {
		add(p)
	}

	peers := make([]string, 0, len(peerSet))
	for p := range peerSet {
		peers = append(peers, p)
	}
	sort.Strings(peers)
	return peers
}

func sampleSymbolNames(syms []string, limit int) string {
	if len(syms) <= limit {
		return strings.Join(syms, ", ")
	}
	return fmt.Sprintf("%s (+%d more)", strings.Join(syms[:limit], ", "), len(syms)-limit)
}
