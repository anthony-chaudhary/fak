package commentgate

import (
	"bytes"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)

// Report summarizes staged Go comment-gate results.
type Report struct {
	Passed     bool          `json:"passed"`
	Files      []FileVerdict `json:"files,omitempty"`
	Violations []Violation   `json:"violations,omitempty"`
}

// FileVerdict records per-file metrics and admission status.
type FileVerdict struct {
	Path                 string `json:"path"`
	OldPath              string `json:"old_path,omitempty"`
	Status               string `json:"status"`
	IsTest               bool   `json:"is_test"`
	IsPublicPkg          bool   `json:"is_public_pkg"`
	Skipped              bool   `json:"skipped,omitempty"`
	SkipReason           string `json:"skip_reason,omitempty"`
	BaseProseLines       int    `json:"base_prose_lines"`
	NewProseLines        int    `json:"new_prose_lines"`
	AddedProseLines      int    `json:"added_prose_lines"`
	AddedExportedDocs    int    `json:"added_exported_docs,omitempty"`
	AddedMultiLineGroups int    `json:"added_multi_line_groups,omitempty"`
	Allowed              bool   `json:"allowed"`
	Reason               string `json:"reason,omitempty"`
}

// Violation describes one comment-gate refusal.
type Violation struct {
	Path   string `json:"path"`
	Line   int    `json:"line,omitempty"`
	Kind   string `json:"kind"`
	Detail string `json:"detail"`
}

// FileMetrics captures parsed comment metrics for one Go source file.
type FileMetrics struct {
	Path              string         `json:"path"`
	Generated         bool           `json:"generated"`
	IsTest            bool           `json:"is_test"`
	IsPublicPkg       bool           `json:"is_public_pkg"`
	ProseLines        int            `json:"prose_lines"`
	DirectiveLines    int            `json:"directive_lines"`
	Groups            []CommentGroup `json:"groups,omitempty"`
	ExportedDecls     int            `json:"exported_decls"`
	ExportedDeclNames []string       `json:"exported_decl_names,omitempty"`
	proseLinesList    []string
}

// CommentGroup describes one non-directive comment group.
type CommentGroup struct {
	StartLine     int    `json:"start_line"`
	EndLine       int    `json:"end_line"`
	ProseLines    int    `json:"prose_lines"`
	Text          string `json:"text"`
	IsDoc         bool   `json:"is_doc,omitempty"`
	ExportedDoc   bool   `json:"exported_doc,omitempty"`
	ExportedName  string `json:"exported_name,omitempty"`
	HasInlineCode bool   `json:"has_inline_code,omitempty"`
}

type stagedEntry struct {
	status  string
	oldPath string
	newPath string
}

var directivePrefixes = []string{
	"//go:",
	"// +build",
	"//+build",
	"//nolint",
	"// nolint",
	"//line ",
	"//export",
	"// fak-test:",
	"//fak-test:",
	"//enumlint:",
	"// enumlint:",
	"// fak-comment-ref:",
	"//fak-comment-ref:",
}

// CheckStaged audits all staged Added/Copied/Modified/Renamed Go files under root.
func CheckStaged(root string, env []string) (Report, error) {
	if root == "" {
		root = "."
	}
	entries, err := listStagedGo(root, env)
	if err != nil {
		return Report{}, err
	}
	rep := Report{Passed: true}
	for _, e := range entries {
		if isVendorPath(e.newPath) {
			rep.Files = append(rep.Files, FileVerdict{
				Path:       e.newPath,
				OldPath:    e.oldPath,
				Status:     e.status,
				Skipped:    true,
				SkipReason: "vendor",
				Allowed:    true,
			})
			continue
		}
		newSrc, err := readGitBlob(root, env, ":"+e.newPath)
		if err != nil {
			return Report{}, fmt.Errorf("read staged %s: %w", e.newPath, err)
		}
		newM, err := AnalyzeSource(e.newPath, newSrc)
		if err != nil {
			return Report{}, fmt.Errorf("analyze staged %s: %w", e.newPath, err)
		}
		if newM.Generated {
			rep.Files = append(rep.Files, FileVerdict{
				Path:        e.newPath,
				OldPath:     e.oldPath,
				Status:      e.status,
				IsTest:      newM.IsTest,
				IsPublicPkg: newM.IsPublicPkg,
				Skipped:     true,
				SkipReason:  "generated",
				Allowed:     true,
			})
			continue
		}
		var baseM FileMetrics
		if e.status != "A" {
			basePath := e.newPath
			if e.oldPath != "" {
				basePath = e.oldPath
			}
			baseSrc, ok, err := readGitBlobOptional(root, env, "HEAD:"+basePath)
			if err != nil {
				return Report{}, fmt.Errorf("read HEAD %s: %w", basePath, err)
			}
			if ok {
				baseM, err = AnalyzeSource(basePath, baseSrc)
				if err != nil {
					return Report{}, fmt.Errorf("analyze HEAD %s: %w", basePath, err)
				}
			}
		}
		verdict, viols := judgeDiff(e, baseM, newM)
		rep.Files = append(rep.Files, verdict)
		rep.Violations = append(rep.Violations, viols...)
	}
	rep.Passed = len(rep.Violations) == 0
	return rep, nil
}

// AnalyzeSource parses a Go file and counts prose vs directive comments.
func AnalyzeSource(rel string, src []byte) (FileMetrics, error) {
	norm := strings.TrimPrefix(filepath.ToSlash(rel), "./")
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, norm, src, parser.ParseComments)
	if err != nil {
		return FileMetrics{}, err
	}
	lines := bytes.Split(src, []byte("\n"))
	exportedDocs, exportedNames := collectExportedDocs(file)
	m := FileMetrics{
		Path:              norm,
		IsTest:            strings.HasSuffix(norm, "_test.go"),
		IsPublicPkg:       isPublicPkgPath(norm),
		ExportedDecls:     len(exportedNames),
		ExportedDeclNames: exportedNames,
	}
	for _, cg := range file.Comments {
		if isGeneratedGroup(cg) {
			m.Generated = true
		}
		if isExemptHeader(cg, file) {
			m.DirectiveLines += countGroupRawLines(cg)
			continue
		}
		var proseTexts []string
		var startLine, endLine int
		hasInline := false
		for _, c := range cg.List {
			if isDirectiveComment(c.Text) {
				m.DirectiveLines += countCommentRawLines(c.Text)
				continue
			}
			pos := fset.PositionFor(c.Pos(), false)
			endPos := fset.PositionFor(c.End(), false)
			if startLine == 0 || pos.Line < startLine {
				startLine = pos.Line
			}
			if endPos.Line > endLine {
				endLine = endPos.Line
			}
			if lineHasCodeBefore(lines, pos.Line, pos.Column) {
				hasInline = true
			}
			for _, ln := range splitCommentLines(c.Text) {
				proseTexts = append(proseTexts, ln)
				m.proseLinesList = append(m.proseLinesList, ln)
				m.ProseLines++
			}
		}
		if len(proseTexts) == 0 {
			continue
		}
		expName, isExpDoc := exportedDocs[cg]
		isDoc := isExpDoc || cg == file.Doc
		m.Groups = append(m.Groups, CommentGroup{
			StartLine:     startLine,
			EndLine:       endLine,
			ProseLines:    len(proseTexts),
			Text:          strings.Join(proseTexts, "\n"),
			IsDoc:         isDoc,
			ExportedDoc:   isExpDoc,
			ExportedName:  expName,
			HasInlineCode: hasInline,
		})
	}
	return m, nil
}

func judgeDiff(e stagedEntry, baseM, newM FileMetrics) (FileVerdict, []Violation) {
	addedLines := diffMultisetCount(baseM.proseLinesList, newM.proseLinesList)
	addedGroups := diffAddedGroups(baseM.Groups, newM.Groups)
	baseExported := make(map[string]bool, len(baseM.ExportedDeclNames))
	for _, name := range baseM.ExportedDeclNames {
		baseExported[name] = true
	}

	var multiLineGroups []CommentGroup
	var inlineWithExported []CommentGroup
	exportedDocAllowed := 0
	for _, g := range addedGroups {
		if g.ProseLines >= 2 {
			if !isInPlaceLegacyMultiLineEdit(g, baseM.Groups, baseM.proseLinesList) {
				multiLineGroups = append(multiLineGroups, g)
			}
			continue
		}
		if newM.IsPublicPkg && g.ExportedDoc && !g.HasInlineCode && !baseExported[g.ExportedName] {
			exportedDocAllowed++
		} else if g.HasInlineCode {
			inlineWithExported = append(inlineWithExported, g)
		}
	}

	effectiveAdded := addedLines - exportedDocAllowed
	if effectiveAdded < 0 {
		effectiveAdded = 0
	}

	v := FileVerdict{
		Path:                 newM.Path,
		OldPath:              e.oldPath,
		Status:               e.status,
		IsTest:               newM.IsTest,
		IsPublicPkg:          newM.IsPublicPkg,
		BaseProseLines:       baseM.ProseLines,
		NewProseLines:        newM.ProseLines,
		AddedProseLines:      addedLines,
		AddedExportedDocs:    exportedDocAllowed,
		AddedMultiLineGroups: len(multiLineGroups),
		Allowed:              true,
	}

	var viols []Violation
	if newM.IsTest {
		if addedLines > 0 {
			v.Allowed = false
			v.Reason = fmt.Sprintf("test file added %d prose comment line(s); 0 allowed", addedLines)
			line := firstAddedLine(addedGroups)
			viols = append(viols, Violation{
				Path:   newM.Path,
				Line:   line,
				Kind:   "test_prose_comment",
				Detail: v.Reason,
			})
		}
		return v, viols
	}

	if newM.IsPublicPkg && exportedDocAllowed > 0 && len(inlineWithExported) > 0 {
		v.Allowed = false
		v.Reason = fmt.Sprintf("public pkg file added %d inline prose comment(s) alongside exported doc comments", len(inlineWithExported))
		for _, g := range inlineWithExported {
			viols = append(viols, Violation{
				Path:   newM.Path,
				Line:   g.StartLine,
				Kind:   "inline_prose_comment",
				Detail: "inline prose comments are disallowed in pkg/* when adding exported doc comments",
			})
		}
	}

	if len(multiLineGroups) > 0 {
		v.Allowed = false
		v.Reason = fmt.Sprintf("added %d multi-line prose comment group(s)", len(multiLineGroups))
		for _, g := range multiLineGroups {
			viols = append(viols, Violation{
				Path:   newM.Path,
				Line:   g.StartLine,
				Kind:   "multiline_prose_comment",
				Detail: fmt.Sprintf("comment group spans %d lines (max 1)", g.ProseLines),
			})
		}
	}
	if effectiveAdded > 1 {
		v.Allowed = false
		msg := fmt.Sprintf("added %d non-exempt prose comment line(s) (max 1)", effectiveAdded)
		if v.Reason == "" {
			v.Reason = msg
		} else {
			v.Reason += "; " + msg
		}
		viols = append(viols, Violation{
			Path:   newM.Path,
			Line:   firstAddedLine(addedGroups),
			Kind:   "excess_prose_comments",
			Detail: msg,
		})
	}
	return v, viols
}

func firstAddedLine(groups []CommentGroup) int {
	if len(groups) == 0 {
		return 0
	}
	return groups[0].StartLine
}

func diffMultisetCount(base, curr []string) int {
	counts := make(map[string]int, len(base))
	for _, s := range base {
		counts[s]++
	}
	added := 0
	for _, s := range curr {
		if counts[s] > 0 {
			counts[s]--
			continue
		}
		added++
	}
	return added
}

func diffAddedGroups(base, curr []CommentGroup) []CommentGroup {
	counts := make(map[string]int, len(base))
	for _, g := range base {
		counts[g.Text]++
	}
	var added []CommentGroup
	for _, g := range curr {
		if counts[g.Text] > 0 {
			counts[g.Text]--
			continue
		}
		added = append(added, g)
	}
	return added
}

func isInPlaceLegacyMultiLineEdit(g CommentGroup, baseGroups []CommentGroup, baseLines []string) bool {
	if g.ProseLines < 2 || len(baseGroups) == 0 {
		return false
	}
	gLines := strings.Split(g.Text, "\n")
	if diffMultisetCount(baseLines, gLines) > 1 {
		return false
	}
	for _, bg := range baseGroups {
		if bg.ProseLines < 2 || g.ProseLines > bg.ProseLines {
			continue
		}
		if diffMultisetCount(strings.Split(bg.Text, "\n"), gLines) <= 1 {
			return true
		}
	}
	return false
}

func collectExportedDocs(file *ast.File) (map[*ast.CommentGroup]string, []string) {
	docs := make(map[*ast.CommentGroup]string)
	var names []string
	for _, decl := range file.Decls {
		switch d := decl.(type) {
		case *ast.FuncDecl:
			if d.Name != nil && ast.IsExported(d.Name.Name) {
				names = append(names, d.Name.Name)
				if d.Doc != nil {
					docs[d.Doc] = d.Name.Name
				}
			}
		case *ast.GenDecl:
			var genFirstExported string
			for _, spec := range d.Specs {
				switch s := spec.(type) {
				case *ast.TypeSpec:
					if ast.IsExported(s.Name.Name) {
						names = append(names, s.Name.Name)
						if genFirstExported == "" {
							genFirstExported = s.Name.Name
						}
						if s.Doc != nil {
							docs[s.Doc] = s.Name.Name
						}
					}
				case *ast.ValueSpec:
					var specFirst string
					for _, id := range s.Names {
						if ast.IsExported(id.Name) {
							names = append(names, id.Name)
							if specFirst == "" {
								specFirst = id.Name
							}
							if genFirstExported == "" {
								genFirstExported = id.Name
							}
						}
					}
					if s.Doc != nil && specFirst != "" {
						docs[s.Doc] = specFirst
					}
				}
			}
			if d.Doc != nil && genFirstExported != "" {
				docs[d.Doc] = genFirstExported
			}
		}
	}
	return docs, names
}

func isPublicPkgPath(norm string) bool {
	return strings.HasPrefix(norm, "pkg/") || strings.Contains(norm, "/pkg/")
}

func isVendorPath(norm string) bool {
	return strings.HasPrefix(norm, "vendor/") || strings.Contains(norm, "/vendor/")
}

func isGeneratedGroup(cg *ast.CommentGroup) bool {
	for _, c := range cg.List {
		if strings.Contains(c.Text, "Code generated ") && strings.Contains(c.Text, "DO NOT EDIT.") {
			return true
		}
	}
	return false
}

func isExemptHeader(cg *ast.CommentGroup, file *ast.File) bool {
	if cg.End() >= file.Package {
		return false
	}
	if isGeneratedGroup(cg) {
		return true
	}
	text := cg.Text()
	for _, marker := range []string{"Copyright", "SPDX-License-Identifier", "Licensed under", "Apache License", "MIT License"} {
		if strings.Contains(text, marker) {
			return true
		}
	}
	return false
}

func isDirectiveComment(text string) bool {
	trimmed := strings.TrimSpace(text)
	for _, p := range directivePrefixes {
		if strings.HasPrefix(trimmed, p) {
			return true
		}
	}
	return false
}

func countGroupRawLines(cg *ast.CommentGroup) int {
	n := 0
	for _, c := range cg.List {
		n += countCommentRawLines(c.Text)
	}
	return n
}

func countCommentRawLines(text string) int {
	return strings.Count(text, "\n") + 1
}

func splitCommentLines(text string) []string {
	raw := strings.Split(text, "\n")
	out := make([]string, 0, len(raw))
	for _, ln := range raw {
		out = append(out, strings.TrimSpace(ln))
	}
	return out
}

func lineHasCodeBefore(lines [][]byte, lineNum, col int) bool {
	if lineNum < 1 || lineNum > len(lines) || col <= 1 {
		return false
	}
	ln := lines[lineNum-1]
	idx := col - 1
	if idx > len(ln) {
		idx = len(ln)
	}
	return len(bytes.TrimSpace(ln[:idx])) > 0
}

func listStagedGo(root string, env []string) ([]stagedEntry, error) {
	out, err := runGit(root, env, "diff", "--cached", "--name-status", "-z", "--diff-filter=ACMR")
	if err != nil {
		return nil, err
	}
	if len(out) == 0 {
		return nil, nil
	}
	parts := bytes.Split(out, []byte{0})
	var entries []stagedEntry
	for i := 0; i < len(parts); {
		if len(parts[i]) == 0 {
			i++
			continue
		}
		status := string(parts[i])
		i++
		if i >= len(parts) {
			break
		}
		var e stagedEntry
		e.status = status
		if strings.HasPrefix(status, "R") || strings.HasPrefix(status, "C") {
			e.oldPath = filepath.ToSlash(string(parts[i]))
			i++
			if i >= len(parts) {
				break
			}
			e.newPath = filepath.ToSlash(string(parts[i]))
			i++
		} else {
			e.newPath = filepath.ToSlash(string(parts[i]))
			i++
		}
		if strings.HasSuffix(e.newPath, ".go") {
			entries = append(entries, e)
		}
	}
	return entries, nil
}

func readGitBlob(root string, env []string, spec string) ([]byte, error) {
	return runGit(root, env, "show", spec)
}

func readGitBlobOptional(root string, env []string, spec string) ([]byte, bool, error) {
	cmd := exec.Command("git", "-C", root, "show", spec)
	sysproc.ConfigureBackground(cmd)
	if len(env) > 0 {
		cmd.Env = env
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			return nil, false, nil
		}
		return nil, false, fmt.Errorf("git show %s: %w: %s", spec, err, strings.TrimSpace(stderr.String()))
	}
	return stdout.Bytes(), true, nil
}

func runGit(root string, env []string, args ...string) ([]byte, error) {
	full := append([]string{"-C", root}, args...)
	cmd := exec.Command("git", full...)
	sysproc.ConfigureBackground(cmd)
	if len(env) > 0 {
		cmd.Env = env
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("git %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(stderr.String()))
	}
	return stdout.Bytes(), nil
}
