package debtlane

// scan_surface_evidence.go holds the per-surface evidence inspectors for the non-Go
// repository surfaces (cmd/, tools/, skills, workflows, examples, docs, and unrecognized
// source-bearing roots). Split out of scan.go to keep that file under the god-file ceiling;
// same package, no API change.

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

func inspectCmdEvidence(cmdDir, unitOfWork, laneName string) (Evidence, []FindingProvenance) {
	var ev Evidence
	var findings []FindingProvenance
	fset := token.NewFileSet()

	_ = filepath.WalkDir(cmdDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			rel, _ := filepath.Rel(cmdDir, path)
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceCmd),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", walkErr),
			})
			return nil
		}
		if d.IsDir() {
			if path != cmdDir && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		data, err := os.ReadFile(path)
		rel, _ := filepath.Rel(cmdDir, path)
		if err != nil {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceCmd),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", err),
			})
			return nil
		}
		if isGeneratedArtifact(path, data) {
			return nil
		}
		name := d.Name()
		if !strings.HasSuffix(name, ".go") {
			return nil
		}

		if strings.HasSuffix(name, "_test.go") {
			testNode, err := parser.ParseFile(fset, path, data, 0)
			if err == nil {
				hasRealTests := false
				for _, decl := range testNode.Decls {
					fn, ok := decl.(*ast.FuncDecl)
					if !ok {
						continue
					}
					if strings.HasPrefix(fn.Name.Name, "Test") && fn.Body != nil && len(fn.Body.List) > 0 {
						hasRealTests = true
					}
					if strings.HasPrefix(fn.Name.Name, "Benchmark") {
						if isSubstantiveBenchmark(fn) {
							ev.Benchmarked = true
						}
					}
				}
				if hasRealTests {
					ev.HasTests = true
					ev.TestFilesCount++
				}
			}
			return nil
		}

		ev.FilesCount++
		ev.CodeLines += countNonEmptyLines(data)
		ev.HasCode = true
		if node, parseErr := parser.ParseFile(fset, path, data, parser.ParseComments); parseErr == nil {
			inspectGoModularity(fset, path, data, node, laneName, &ev)
		} else {
			inspectGoModularity(fset, path, data, nil, laneName, &ev)
		}
		stubs := countStubMarkers(path)
		if stubs > 0 {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimStubDebt),
				Surface:   string(SurfaceCmd),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("stub debt: %d unimplemented/TODO marker(s) found", stubs),
			})
			ev.ModularityDeficit = true
		}
		return nil
	})

	if ev.GodFilesCount > 0 || ev.GodFuncsCount > 0 || ev.HasModelHardcoding {
		ev.ModularityDeficit = true
	}
	if ev.HasCode {
		ev.Integrated = true
		if ev.HasTests {
			ev.Dogfooded = true
		}
	}

	return ev, findings
}

func inspectToolEvidence(toolsDir, unitOfWork, laneName string) (Evidence, []FindingProvenance) {
	var ev Evidence
	var findings []FindingProvenance
	hasStubs := false
	fset := token.NewFileSet()

	_ = filepath.WalkDir(toolsDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			rel, _ := filepath.Rel(toolsDir, path)
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceTools),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", walkErr),
			})
			return nil
		}
		if d.IsDir() {
			if path != toolsDir && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		data, err := os.ReadFile(path)
		rel, _ := filepath.Rel(toolsDir, path)
		if err != nil {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceTools),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", err),
			})
			return nil
		}
		if isGeneratedArtifact(path, data) {
			return nil
		}

		name := d.Name()
		if strings.HasSuffix(name, ".go") {
			isTest := strings.HasSuffix(name, "_test.go")
			if isTest {
				testNode, err := parser.ParseFile(fset, path, data, 0)
				if err == nil {
					thinCount := 0
					testCount := 0
					for _, decl := range testNode.Decls {
						fn, ok := decl.(*ast.FuncDecl)
						if !ok || fn.Body == nil {
							continue
						}
						if strings.HasPrefix(fn.Name.Name, "Test") {
							testCount++
							if !hasTestAssertions(fn.Body) {
								thinCount++
							}
						}
					}
					if testCount > 0 && thinCount == testCount {
						findings = append(findings, FindingProvenance{
							Dimension: string(DimThinTests),
							Surface:   string(SurfaceTools),
							Lane:      laneName,
							Path:      filepath.Join(unitOfWork, rel),
							Severity:  "warning",
							Message:   fmt.Sprintf("thin test hazard: %d test function(s) contain zero assertions", thinCount),
						})
					} else if testCount > 0 {
						ev.HasTests = true
						ev.TestFilesCount++
					}
				}
				return nil
			}
			ev.FilesCount++
			ev.CodeLines += countNonEmptyLines(data)
			ev.HasCode = true
			if node, parseErr := parser.ParseFile(fset, path, data, parser.ParseComments); parseErr == nil {
				inspectGoModularity(fset, path, data, node, laneName, &ev)
			} else {
				inspectGoModularity(fset, path, data, nil, laneName, &ev)
			}
			stubs := countStubMarkers(path)
			if stubs > 0 {
				hasStubs = true
				findings = append(findings, FindingProvenance{
					Dimension: string(DimStubDebt),
					Surface:   string(SurfaceTools),
					Lane:      laneName,
					Path:      filepath.Join(unitOfWork, rel),
					Severity:  "warning",
					Message:   fmt.Sprintf("stub debt: %d unimplemented/TODO marker(s) found", stubs),
				})
			}
		} else if strings.HasSuffix(name, ".py") {
			isTest := strings.HasSuffix(name, "_test.py") || strings.HasPrefix(name, "test_")
			if isTest {
				ev.HasTests = true
				ev.TestFilesCount++
				return nil
			}
			ev.FilesCount++
			ev.CodeLines += countNonEmptyLines(data)
			ev.HasCode = true
			content := string(data)
			if strings.Contains(content, "TODO") || strings.Contains(content, "FIXME") || strings.Contains(content, "panic(") {
				hasStubs = true
				findings = append(findings, FindingProvenance{
					Dimension: string(DimStubDebt),
					Surface:   string(SurfaceTools),
					Lane:      laneName,
					Path:      filepath.Join(unitOfWork, rel),
					Severity:  "warning",
					Message:   "stub debt: TODO or placeholder found in tool script",
				})
			}
		} else if strings.HasSuffix(name, ".sh") || strings.HasSuffix(name, ".ps1") {
			ev.FilesCount++
			ev.CodeLines += countNonEmptyLines(data)
			ev.HasCode = true
		}
		return nil
	})

	if ev.GodFilesCount > 0 || ev.GodFuncsCount > 0 || ev.HasModelHardcoding {
		ev.ModularityDeficit = true
	}
	if ev.HasCode {
		if ev.HasTests && !hasStubs {
			ev.Integrated = true
			ev.Dogfooded = true
		} else if hasStubs {
			ev.ModularityDeficit = true
		}
	}

	return ev, findings
}

func inspectSkillEvidence(skillDir, unitOfWork, laneName string) (Evidence, []FindingProvenance) {
	var ev Evidence
	var findings []FindingProvenance

	var skillMdData []byte
	var skillMdFound bool

	_ = filepath.WalkDir(skillDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			rel, _ := filepath.Rel(skillDir, path)
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceSkills),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", walkErr),
			})
			return nil
		}
		if d.IsDir() {
			if path != skillDir && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		data, err := os.ReadFile(path)
		rel, _ := filepath.Rel(skillDir, path)
		if err != nil {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceSkills),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", err),
			})
			return nil
		}
		if strings.EqualFold(d.Name(), "SKILL.md") && strings.Contains(string(data), "generated-by: fak project-assets sync") {
			skillMdData = data
			skillMdFound = true
			return nil
		}
		if isGeneratedArtifact(path, data) {
			return nil
		}
		ev.FilesCount++
		ev.CodeLines += countNonEmptyLines(data)
		if strings.EqualFold(d.Name(), "SKILL.md") {
			skillMdData = data
			skillMdFound = true
		}
		return nil
	})

	if skillMdFound {
		if strings.Contains(string(skillMdData), "generated-by: fak project-assets sync") {
			ev.Generated = true
		}
		ev.HasCode = true
		content := string(skillMdData)
		if strings.HasPrefix(content, "---\n") {
			ev.Integrated = true
		} else {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimWiringStatus),
				Surface:   string(SurfaceSkills),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, "SKILL.md"),
				Severity:  "critical",
				Message:   "missing YAML frontmatter in SKILL.md",
			})
		}

		if strings.Contains(content, "## Verification") || strings.Contains(content, "## Witness") ||
			strings.Contains(content, "go test") || strings.Contains(content, "python tools/") {
			ev.HasTests = true
			ev.TestFilesCount = 1
			ev.Dogfooded = true
		} else {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimProofStatus),
				Surface:   string(SurfaceSkills),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, "SKILL.md"),
				Severity:  "warning",
				Message:   "missing verification or witness commands in SKILL.md",
			})
		}

		if strings.Contains(content, "TODO") || strings.Contains(content, "FIXME") {
			ev.ModularityDeficit = true
			findings = append(findings, FindingProvenance{
				Dimension: string(DimStubDebt),
				Surface:   string(SurfaceSkills),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, "SKILL.md"),
				Severity:  "warning",
				Message:   "stub debt: TODO or placeholder found in SKILL.md",
			})
		}
	}

	return ev, findings
}

func inspectWorkflowEvidence(wfDir, unitOfWork, laneName string) (Evidence, []FindingProvenance) {
	var ev Evidence
	var findings []FindingProvenance
	hasUnboundedTimeout := false

	_ = filepath.WalkDir(wfDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			rel, _ := filepath.Rel(wfDir, path)
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceWorkflows),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", walkErr),
			})
			return nil
		}
		if d.IsDir() {
			if path != wfDir && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".yml") && !strings.HasSuffix(d.Name(), ".yaml") {
			return nil
		}
		data, err := os.ReadFile(path)
		rel, _ := filepath.Rel(wfDir, path)
		if err != nil {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceWorkflows),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", err),
			})
			return nil
		}
		if isGeneratedArtifact(path, data) {
			return nil
		}
		ev.FilesCount++
		ev.CodeLines += countNonEmptyLines(data)
		ev.HasCode = true

		content := string(data)
		if !strings.Contains(content, "timeout-minutes:") {
			hasUnboundedTimeout = true
			findings = append(findings, FindingProvenance{
				Dimension: string(DimBlastRadius),
				Surface:   string(SurfaceWorkflows),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   "unbounded CI job timeout: workflow job missing timeout-minutes",
			})
		}
		return nil
	})

	if ev.HasCode {
		if !hasUnboundedTimeout {
			ev.Integrated = true
			ev.HasTests = true
			ev.Dogfooded = true
			ev.TestFilesCount = ev.FilesCount
		} else {
			ev.ModularityDeficit = true
		}
	}

	return ev, findings
}

func inspectExampleEvidence(exDir, unitOfWork, laneName string) (Evidence, []FindingProvenance) {
	var ev Evidence
	var findings []FindingProvenance
	hasStubs := false

	_ = filepath.WalkDir(exDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			rel, _ := filepath.Rel(exDir, path)
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceExamples),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", walkErr),
			})
			return nil
		}
		if d.IsDir() {
			if path != exDir && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		data, err := os.ReadFile(path)
		rel, _ := filepath.Rel(exDir, path)
		if err != nil {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceExamples),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", err),
			})
			return nil
		}
		if isGeneratedArtifact(path, data) {
			return nil
		}
		ev.FilesCount++
		ev.CodeLines += countNonEmptyLines(data)
		ev.HasCode = true

		content := string(data)
		if strings.Contains(content, "TODO") || strings.Contains(content, "panic(\"not implemented\")") {
			hasStubs = true
			findings = append(findings, FindingProvenance{
				Dimension: string(DimStubDebt),
				Surface:   string(SurfaceExamples),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   "stub debt: unimplemented/TODO marker found in example",
			})
		}
		return nil
	})

	if ev.HasCode {
		if !hasStubs && ev.CodeLines >= 20 {
			ev.Integrated = true
			ev.HasTests = true
			ev.Dogfooded = true
		} else if hasStubs {
			ev.ModularityDeficit = true
		}
	}

	return ev, findings
}

func inspectDocEvidence(docsDir, unitOfWork, laneName string) (Evidence, []FindingProvenance) {
	var ev Evidence
	var findings []FindingProvenance
	hasStubs := false

	_ = filepath.WalkDir(docsDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			rel, _ := filepath.Rel(docsDir, path)
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceDocs),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", walkErr),
			})
			return nil
		}
		if d.IsDir() {
			if path != docsDir && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		data, err := os.ReadFile(path)
		rel, _ := filepath.Rel(docsDir, path)
		if err != nil {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(SurfaceDocs),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", err),
			})
			return nil
		}
		if isGeneratedArtifact(path, data) {
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".md") && !strings.HasSuffix(d.Name(), ".rst") && !strings.HasSuffix(d.Name(), ".txt") {
			return nil
		}
		ev.FilesCount++
		ev.CodeLines += countNonEmptyLines(data)
		ev.HasCode = true

		content := strings.TrimSpace(string(data))
		lines := strings.Split(content, "\n")
		if len(lines) < 10 && (strings.Contains(content, "TODO") || strings.Contains(content, "stub")) {
			hasStubs = true
			findings = append(findings, FindingProvenance{
				Dimension: string(DimStubDebt),
				Surface:   string(SurfaceDocs),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   "stub doc: documentation file is an unfinished placeholder stub",
			})
		}
		return nil
	})

	if ev.HasCode {
		ev.Documented = true
		if !hasStubs {
			ev.Integrated = true
			ev.HasTests = true
			ev.Dogfooded = true
		} else {
			ev.ModularityDeficit = true
		}
	}

	return ev, findings
}

func inspectUnsupportedRootEvidence(dir, unitOfWork, laneName string) (Evidence, []FindingProvenance) {
	var ev Evidence
	var findings []FindingProvenance

	surface := classifySurface(unitOfWork)

	findings = append(findings, FindingProvenance{
		Dimension: string(DimCoverageDebt),
		Surface:   string(surface),
		Lane:      laneName,
		Path:      unitOfWork,
		Severity:  "warning",
		Message:   fmt.Sprintf("unsupported surface root: directory %s is not a recognized repository surface", unitOfWork),
	})

	_ = filepath.WalkDir(dir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			rel, _ := filepath.Rel(dir, path)
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(surface),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", walkErr),
			})
			return nil
		}
		if d.IsDir() {
			if path != dir && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		data, err := os.ReadFile(path)
		rel, _ := filepath.Rel(dir, path)
		if err != nil {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(surface),
				Lane:      laneName,
				Path:      filepath.Join(unitOfWork, rel),
				Severity:  "warning",
				Message:   fmt.Sprintf("unreadable file: %v", err),
			})
			return nil
		}
		if isGeneratedArtifact(path, data) {
			return nil
		}
		ev.FilesCount++
		ev.CodeLines += countNonEmptyLines(data)
		ev.HasCode = true
		return nil
	})

	return ev, findings
}

func inferRepoFromRoot(root string) string {
	if filepath.Base(filepath.Clean(root)) == "fak-private" {
		return "fak-private"
	}
	if data, err := os.ReadFile(filepath.Join(root, "dos.toml")); err == nil {
		for _, line := range strings.Split(string(data), "\n") {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, "#") {
				continue
			}
			if idx := strings.Index(trimmed, "#"); idx >= 0 {
				trimmed = strings.TrimSpace(trimmed[:idx])
			}
			if strings.HasPrefix(trimmed, "repository") && strings.Contains(trimmed, "=") {
				parts := strings.SplitN(trimmed, "=", 2)
				val := strings.Trim(strings.TrimSpace(parts[1]), `"' `)
				if val == "fak-private" || val == "fak" {
					return val
				}
			}
		}
	}
	return "fak"
}

func isStandardSurfaceRoot(name string) bool {
	return name == "internal" || name == "pkg" || name == "platform" || name == "cmd" ||
		name == "tools" || name == ".claude" || name == ".agents" || name == ".github" ||
		name == "examples" || name == "docs"
}

// isSourceBearingRoot reports whether a directory tree contains at least one
// first-party source file. Unrecognized roots that hold only data (notes, JSON
// dumps, logs) are not units-of-work and must not be charged an unsupported-root
// debt lane.
func isSourceBearingRoot(dir string) bool {
	sourceExts := map[string]bool{
		".go": true, ".py": true, ".sh": true, ".ps1": true, ".ts": true,
		".tsx": true, ".js": true, ".jsx": true, ".rs": true, ".c": true,
		".h": true, ".cc": true, ".cpp": true, ".java": true, ".rb": true,
	}
	found := false
	_ = filepath.WalkDir(dir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil || found {
			return nil
		}
		if d.IsDir() {
			if path != dir && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if sourceExts[strings.ToLower(filepath.Ext(d.Name()))] {
			found = true
		}
		return nil
	})
	return found
}

func buildExpandedSurfaceLane(laneName, repoName, unitOfWork string, crit Criticality, weight, maturity float64, rung string, ev Evidence) DebtLane {
	bounds := DefaultBoundsAndLimits(crit)
	lane := DebtLane{
		Lane:           laneName,
		Repo:           repoName,
		UnitOfWork:     unitOfWork,
		Criticality:    crit,
		Weight:         weight,
		Maturity:       maturity,
		MaturityRung:   rung,
		TargetMaturity: bounds.TargetCeiling,
		Evidence:       ev,
		Bounds:         bounds,
	}
	recomputeLane(&lane)
	return lane
}

func discoverExpandedSurfaces(root string) ([]DebtLane, []FindingProvenance) {
	var extra []DebtLane
	var allFindings []FindingProvenance
	repoName := inferRepoFromRoot(root)

	// 1. cmd/
	cmdDir := filepath.Join(root, "cmd")
	if entries, err := os.ReadDir(cmdDir); err == nil {
		for _, e := range entries {
			if !e.IsDir() || shouldSkipDir(e.Name()) {
				continue
			}
			unitPath := filepath.Join("cmd", e.Name())
			absDir := filepath.Join(cmdDir, e.Name())
			if dirContainsGoFiles(absDir) {
				laneName := "cmd_" + e.Name()
				ev, findings := inspectCmdEvidence(absDir, unitPath, laneName)
				allFindings = append(allFindings, findings...)
				score, rung := EvaluateMaturityCurve(ev)
				extra = append(extra, buildExpandedSurfaceLane(laneName, repoName, unitPath, CriticalityEnabling, 2.0, score, rung, ev))
			}
		}
	}

	// 2. tools/
	toolsDir := filepath.Join(root, "tools")
	if info, err := os.Stat(toolsDir); err == nil && info.IsDir() {
		ev, findings := inspectToolEvidence(toolsDir, "tools", "tools")
		if ev.HasCode || len(findings) > 0 {
			allFindings = append(allFindings, findings...)
			score, rung := EvaluateMaturityCurve(ev)
			extra = append(extra, buildExpandedSurfaceLane("tools", repoName, "tools", CriticalityStewardship, 1.5, score, rung, ev))
		}
	}

	// 3. skills/ (.claude/skills and .agents/skills)
	seenSkills := make(map[string]bool)
	for _, skillsRel := range []string{filepath.Join(".claude", "skills"), filepath.Join(".agents", "skills")} {
		skillsDir := filepath.Join(root, skillsRel)
		entries, err := os.ReadDir(skillsDir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if !e.IsDir() || shouldSkipDir(e.Name()) {
				continue
			}
			skillDir := filepath.Join(skillsDir, e.Name())
			unitPath := filepath.Join(skillsRel, e.Name())
			laneName := "skill_" + e.Name()
			if seenSkills[laneName] {
				laneName = "skill_" + strings.ReplaceAll(skillsRel, string(filepath.Separator), "_") + "_" + e.Name()
			}
			seenSkills[laneName] = true

			ev, findings := inspectSkillEvidence(skillDir, unitPath, laneName)
			if ev.Generated {
				continue
			}
			allFindings = append(allFindings, findings...)
			score, rung := EvaluateMaturityCurve(ev)
			extra = append(extra, buildExpandedSurfaceLane(laneName, repoName, unitPath, CriticalityStewardship, 1.5, score, rung, ev))
		}
	}

	// 4. workflows/ (.github/workflows)
	wfDir := filepath.Join(root, ".github", "workflows")
	if info, err := os.Stat(wfDir); err == nil && info.IsDir() {
		unitPath := filepath.Join(".github", "workflows")
		ev, findings := inspectWorkflowEvidence(wfDir, unitPath, "workflows")
		if ev.HasCode || len(findings) > 0 {
			allFindings = append(allFindings, findings...)
			score, rung := EvaluateMaturityCurve(ev)
			extra = append(extra, buildExpandedSurfaceLane("workflows", repoName, unitPath, CriticalityStewardship, 1.5, score, rung, ev))
		}
	}

	// 5. examples/
	exDir := filepath.Join(root, "examples")
	if info, err := os.Stat(exDir); err == nil && info.IsDir() {
		ev, findings := inspectExampleEvidence(exDir, "examples", "examples")
		if ev.HasCode || len(findings) > 0 {
			allFindings = append(allFindings, findings...)
			score, rung := EvaluateMaturityCurve(ev)
			extra = append(extra, buildExpandedSurfaceLane("examples", repoName, "examples", CriticalityPeripheral, 1.0, score, rung, ev))
		}
	}

	// 6. docs/
	docsDir := filepath.Join(root, "docs")
	if info, err := os.Stat(docsDir); err == nil && info.IsDir() {
		ev, findings := inspectDocEvidence(docsDir, "docs", "docs")
		if ev.HasCode || len(findings) > 0 {
			allFindings = append(allFindings, findings...)
			score, rung := EvaluateMaturityCurve(ev)
			extra = append(extra, buildExpandedSurfaceLane("docs", repoName, "docs", CriticalityStewardship, 1.5, score, rung, ev))
		}
	}

	// 7. Unsupported roots
	if entries, err := os.ReadDir(root); err == nil {
		for _, e := range entries {
			if !e.IsDir() || shouldSkipDir(e.Name()) {
				continue
			}
			name := e.Name()
			if isStandardSurfaceRoot(name) {
				continue
			}
			absDir := filepath.Join(root, name)
			if !isSourceBearingRoot(absDir) {
				continue
			}
			ev, findings := inspectUnsupportedRootEvidence(absDir, name, name)
			allFindings = append(allFindings, findings...)
			extra = append(extra, buildExpandedSurfaceLane(name, repoName, name, CriticalityStewardship, 1.5, 0.0, "stub", ev))
		}
	}

	return extra, allFindings
}
