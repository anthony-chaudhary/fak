package agentreadinessscore

import (
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/claimcheck"
	"github.com/anthony-chaudhary/fak/internal/mathx"
)

// gather reads the git-tracked tree and runs every pure KPI.
func gather(root string) ([]KPI, map[string]int) {
	inputs := readGatherInputs(root)
	trackedList, present := inputs.trackedList, inputs.present
	texts, pasteTexts := inputs.texts, inputs.pasteTexts
	agentsText := texts[agentsFile]

	// discover
	configPresent := map[string]bool{}
	for _, c := range agentConfigs {
		configPresent[c.label] = anyPresent(present, c.paths)
	}
	llmsPresent := present(llmsFile)
	llmsFullPresent := present(llmsFullFile)
	var llmsDrift []string
	if llmsPresent {
		llmsDrift = llmsMapDriftDefects(root, texts[llmsFile])
	}
	idEvidence, idMissing := findIdentityEvidence(texts)
	var deadLinks []string
	for _, doc := range orientationDocs {
		if !present(doc) {
			continue
		}
		for _, l := range localLinks(safeRead(root, doc), doc, root) {
			if !l.exists {
				deadLinks = append(deadLinks, doc+" -> "+l.target)
			}
		}
	}

	// adopt
	fcFound, fcWhere := findFirstCommand(texts)
	instFound, instWhere := findInstallOneliner(texts)
	claimsPresent := present(claimsFile)
	claimRecords, claimViolations := readHonestyLedger(root, claimsPresent)
	recipePresent := map[string]bool{}
	for _, r := range requiredRecipes {
		recipePresent[r.label] = anyPresent(present, r.paths)
	}
	codexPresent := present(codexFile)
	codexText := ""
	if codexPresent {
		codexText = safeRead(root, codexFile)
	}

	// build
	scaffold := present(leafScaffold)
	extending := present(extendingFile)
	contributing := present(contribFile)
	contributingLinked := has(agentsText, contribFile) || has(texts["README.md"], contribFile)
	greenGate := has(agentsText, greenGateTokens...)
	guardMissing := missingGuardrails(agentsText)

	var toolFiles []string
	toolSet := map[string]bool{}
	toolRe := regexp.MustCompile(`tools/[^/]*scorecard[^/]*\.py$`)
	goScoreRe := regexp.MustCompile(`cmd/fak/[^/]*score[^/]*\.go$`)
	addTool := func(rel string) {
		if toolSet[rel] {
			return
		}
		if toolRe.MatchString(rel) && !strings.HasSuffix(rel, "_test.py") {
			toolSet[rel] = true
			toolFiles = append(toolFiles, rel)
			return
		}
		if goScoreRe.MatchString(rel) && !strings.HasSuffix(rel, "_test.go") {
			txt := safeRead(root, rel)
			if strings.Contains(txt, "flag.NewFlagSet") || strings.Contains(txt, "scorecardCmdSetup") {
				toolSet[rel] = true
				toolFiles = append(toolFiles, rel)
			}
		}
	}
	for _, f := range trackedList {
		addTool(f)
	}
	for _, pat := range []string{filepath.Join("tools", "*scorecard*.py"), filepath.Join("cmd", "fak", "*score*.go")} {
		if matches, _ := filepath.Glob(filepath.Join(root, pat)); matches != nil {
			for _, m := range matches {
				if relOS, err := filepath.Rel(root, m); err == nil {
					addTool(filepath.ToSlash(relOS))
				}
			}
		}
	}
	sort.Strings(toolFiles)
	jsonTools := 0
	var missingJSON []string
	for _, f := range toolFiles {
		if toolHasJSON(safeRead(root, f)) {
			jsonTools++
		} else {
			missingJSON = append(missingJSON, f)
		}
	}

	// paste-and-run success facts
	badPaths := badFencedPaths(pasteTexts, root)
	fcrFound, fcrPolicyOK, fcrPolicyRef, fcrNeedsKey := firstCommandFacts(texts, root)
	sellsMake := has(agentsText, "make ci")
	windowsBridge := has(agentsText, windowsBridgeTokens...)

	// executable-truth facts
	mainGoText := ""
	if present(mainGo) {
		mainGoText = safeRead(root, mainGo)
	}
	verbs := dispatchVerbs(mainGoText)
	unknownVerbs := unknownCommandVerbs(pasteTexts, verbs)
	recipeTexts := map[string]string{}
	for rel, txt := range pasteTexts {
		if strings.HasPrefix(rel, pasteDocsGlob+"/") && !strings.HasSuffix(rel, "/README.md") {
			recipeTexts[rel] = txt
		}
	}
	for _, r := range requiredRecipes {
		for _, p := range r.paths {
			if strings.HasSuffix(p, ".md") {
				if _, ok := recipeTexts[p]; !ok && present(p) {
					recipeTexts[p] = safeRead(root, p)
				}
			}
		}
	}
	deadRecipe := deadRecipeLinks(root, recipeTexts)
	configIntegrity := agentConfigIntegrity(root)

	// hardened bar
	dosText := ""
	if present(dosToml) {
		dosText = safeRead(root, dosToml)
	}
	reasonTokens := dosReasonTokens(dosText)
	var recoveryParts []string
	for _, d := range refusalRecoveryDocs {
		if present(d) {
			recoveryParts = append(recoveryParts, safeRead(root, d))
		}
	}
	recoveryText := strings.Join(recoveryParts, "\n")
	unmappedReasons := queryBackedRefusalRecovery(reasonTokens, dosText, recoveryText)
	qsFound, qsSignal := quickstartSignal(texts)
	goModText := ""
	if present(goModFile) {
		goModText = safeRead(root, goModFile)
	}
	goDirective := goDirectiveRe.MatchString(goModText)
	goDocNamed := false
	for _, d := range toolchainDocs {
		if goVersDocRe.MatchString(texts[d]) {
			goDocNamed = true
			break
		}
	}

	kpis := []KPI{
		kpiAgentsEntrypoint(agentsText, present(agentsFile)),
		kpiAgentConfig(missingAgentConfigs(configPresent)),
		kpiLLMSMapWithDrift(llmsPresent, llmsFullPresent, llmsDrift),
		kpiIdentityStatementWithEvidence(idEvidence, idMissing),
		kpiEntryLinksResolve(deadLinks),
		kpiFirstCommand(fcFound, fcWhere),
		kpiFirstCommandRuns(fcrFound, fcrPolicyOK, fcrPolicyRef, fcrNeedsKey),
		kpiInstallOneliner(instFound, instWhere),
		kpiHonestyLedger(claimsPresent, claimRecords, claimViolations),
		kpiIntegrationRecipes(missingRecipes(recipePresent)),
		kpiCodexRecipeCurrent(codexRecipeGaps(codexText, codexPresent)),
		kpiFencedPathsResolve(badPaths),
		kpiCommandVerbsResolve(unknownVerbs),
		kpiRecipeLinksResolve(deadRecipe),
		kpiAgentConfigValid(configIntegrity),
		kpiExtensionScaffold(scaffold, extending),
		kpiGuardrailsSurfaced(guardMissing),
		kpiContributorContract(contributing, contributingLinked, greenGate),
		kpiPlatformGuidanceConsistent(sellsMake, windowsBridge),
		kpiMachineConsumable(jsonTools, len(toolFiles), missingJSON),
		kpiRefusalRecoveryMapped(unmappedReasons, len(reasonTokens)),
		kpiQuickstartSuccessSignal(qsFound, qsSignal),
		kpiToolchainPinned(goDirective, goDocNamed),
		launchEntryContractKPI(root),
	}

	substantiveConfigs := 0
	for _, cfg := range frontierHarnessConfigs {
		var chosen string
		for _, p := range cfg.paths {
			if present(p) {
				chosen = p
				break
			}
		}
		if chosen != "" && len(strings.TrimSpace(safeRead(root, chosen))) >= configMinChars {
			substantiveConfigs++
		}
	}
	substantiveRecipes := 0
	for _, txt := range recipeTexts {
		if isSubstantiveRecipe(txt) {
			substantiveRecipes++
		}
	}
	facts := map[string]int{
		"integration_recipes": substantiveRecipes,
		"harness_configs":     substantiveConfigs,
		"refusal_recoveries":  mathx.MaxInt(0, len(reasonTokens)-len(unmappedReasons)),
		"machine_consumable":  jsonTools,
	}
	return kpis, facts
}

func readHonestyLedger(root string, present bool) (int, []string) {
	if !present {
		return 0, nil
	}
	rep, err := claimcheck.LintLedgerFile(filepath.Join(root, claimsFile))
	if err != nil {
		return 0, []string{claimsFile + ": cannot read honesty ledger: " + err.Error()}
	}
	defects := make([]string, 0, len(rep.Violations))
	for _, violation := range rep.Violations {
		path := violation.Path
		if path == "" {
			path = claimsFile
		}
		defects = append(defects, fmt.Sprintf("%s:%d: %s: %s", path, violation.N, violation.Rule, violation.Detail))
	}
	return rep.Capability, defects
}

type gatherInputs struct {
	trackedList []string
	present     func(string) bool
	texts       map[string]string
	pasteTexts  map[string]string
}

func readGatherInputs(root string) gatherInputs {
	trackedList := gitLines([]string{"ls-files"}, root)
	tracked := map[string]bool{}
	for _, f := range trackedList {
		tracked[f] = true
	}
	present := func(rel string) bool {
		return tracked[rel] || fileExists(root, rel)
	}

	readDocs := map[string]bool{}
	for _, set := range [][]string{identityDocs, firstCommandDocs, installDocs, orientationDocs, pasteDocs, {agentsFile, "README.md"}} {
		for _, d := range set {
			readDocs[d] = true
		}
	}
	texts := map[string]string{}
	for d := range readDocs {
		texts[d] = safeRead(root, d)
	}

	pasteTexts := map[string]string{}
	for _, d := range pasteDocs {
		pasteTexts[d] = texts[d]
	}
	if matches, _ := filepath.Glob(filepath.Join(root, filepath.FromSlash(pasteDocsGlob), "*.md")); matches != nil {
		for _, md := range matches {
			relOS, err := filepath.Rel(root, md)
			if err != nil {
				continue
			}
			rel := filepath.ToSlash(relOS)
			pasteTexts[rel] = safeRead(root, rel)
		}
	}
	return gatherInputs{
		trackedList: trackedList,
		present:     present,
		texts:       texts,
		pasteTexts:  pasteTexts,
	}
}

var (
	llmsVersionClaimRe = regexp.MustCompile(`(?m)(?:Version:\s*\*\*v?([0-9]+\.[0-9]+\.[0-9]+)\*\*|` + "`fak`" + `\s+v([0-9]+\.[0-9]+\.[0-9]+)|cmd/fak@v([0-9]+\.[0-9]+\.[0-9]+))`)
	llmsXDepCountRe    = regexp.MustCompile(`(?i)\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:` + "`" + `)?golang\.org/x(?:` + "`" + `)?\s+dependenc(?:y|ies)\b`)
	goModXDepRe        = regexp.MustCompile(`(?m)^\s*(?:require\s+)?(golang\.org/x/[A-Za-z0-9_.\-]+)`)
)

func wordOrIntCount(tok string) (int, bool) {
	switch strings.ToLower(strings.TrimSpace(tok)) {
	case "zero":
		return 0, true
	case "one":
		return 1, true
	case "two":
		return 2, true
	case "three":
		return 3, true
	case "four":
		return 4, true
	case "five":
		return 5, true
	case "six":
		return 6, true
	case "seven":
		return 7, true
	case "eight":
		return 8, true
	case "nine":
		return 9, true
	case "ten":
		return 10, true
	}
	var n int
	if _, err := fmt.Sscanf(tok, "%d", &n); err == nil {
		return n, true
	}
	return 0, false
}

// llmsMapDriftDefects cross-checks llms.txt version claims against VERSION and
// golang.org/x dependency count claims against go.mod.
func llmsMapDriftDefects(root, llmsText string) []string {
	var defects []string
	version := strings.TrimSpace(safeRead(root, "VERSION"))
	if version != "" {
		for _, m := range llmsVersionClaimRe.FindAllStringSubmatch(llmsText, -1) {
			claimed := m[1]
			if claimed == "" {
				claimed = m[2]
			}
			if claimed == "" {
				claimed = m[3]
			}
			if claimed != "" && claimed != version {
				defects = append(defects, fmt.Sprintf("llms.txt states version %s, but VERSION is %s", claimed, version))
			}
		}
	}
	goMod := safeRead(root, goModFile)
	if goMod != "" {
		seen := map[string]bool{}
		for _, m := range goModXDepRe.FindAllStringSubmatch(goMod, -1) {
			seen[m[1]] = true
		}
		if len(seen) > 0 {
			for _, m := range llmsXDepCountRe.FindAllStringSubmatch(llmsText, -1) {
				if claimed, ok := wordOrIntCount(m[1]); ok && claimed != len(seen) {
					defects = append(defects, fmt.Sprintf("llms.txt states %d golang.org/x dependency/ies, but go.mod has %d", claimed, len(seen)))
				}
			}
		}
	}
	return dedup(defects)
}
