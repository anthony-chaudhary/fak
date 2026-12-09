package devcmd

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/anthony-chaudhary/fak/internal/categorybaseline"
	"github.com/anthony-chaudhary/fak/internal/hooks"
	"github.com/anthony-chaudhary/fak/internal/issuepolicy"
)

// issueCreateRunner is the injectable gh-argv executor behind runIssueCreateWith — same
// shape as taskHandoffRunner (taskmgr.go:174) so a nil runner can default straight to the
// existing runTaskHandoffGH (taskmgr.go:343) instead of a second exec.Command wrapper.
type issueCreateRunner func(args []string) (stdout, stderr string, ok bool)

const maxIssueTitleRunes = 256

var issueCreateHeadingRE = regexp.MustCompile(`^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$`)

// issueCreateShiftLeftScope makes the two scope decisions explicit before an issue
// reaches GitHub. Legacy headings remain accepted, but newly filed contracts use the
// names that state the decision an author must make rather than generic containers.
func issueCreateShiftLeftScope(body string) (string, error) {
	lines := strings.Split(strings.ReplaceAll(body, "\r\n", "\n"), "\n")
	type decision struct {
		line  int
		level string
		value string
	}
	var core, boundary []decision
	for i, raw := range lines {
		m := issueCreateHeadingRE.FindStringSubmatch(raw)
		if m == nil {
			continue
		}
		heading := strings.ToLower(strings.Join(strings.Fields(strings.Trim(m[2], "`*_:# ")), " "))
		if heading != "core through-line" && heading != "in scope" && heading != "gold-plating boundary" && heading != "out of scope" {
			continue
		}
		end := len(lines)
		for j := i + 1; j < len(lines); j++ {
			if issueCreateHeadingRE.MatchString(lines[j]) {
				end = j
				break
			}
		}
		valueLines := make([]string, 0, end-i-1)
		for _, line := range lines[i+1 : end] {
			trimmed := strings.TrimSpace(line)
			if trimmed == "" || (strings.HasPrefix(trimmed, "<!--") && strings.HasSuffix(trimmed, "-->")) {
				continue
			}
			valueLines = append(valueLines, trimmed)
		}
		d := decision{line: i, level: m[1], value: strings.TrimSpace(strings.Join(valueLines, "\n"))}
		if heading == "core through-line" || heading == "in scope" {
			core = append(core, d)
		} else {
			boundary = append(boundary, d)
		}
	}
	if len(core) != 1 || len(boundary) != 1 {
		return "", fmt.Errorf("default issue contracts require exactly one ## Core through-line and one ## Gold-plating boundary (legacy In scope/Out of scope are accepted; use --raw-body only for a deliberate non-contract issue)")
	}
	if core[0].value == "" {
		return "", fmt.Errorf("Core through-line is empty: name the shortest change -> real seam -> observable outcome -> witness path")
	}
	if boundary[0].value == "" {
		return "", fmt.Errorf("Gold-plating boundary is empty: name tempting work the outcome and witness still work without, or state why none exists")
	}
	lines[core[0].line] = core[0].level + " Core through-line"
	lines[boundary[0].line] = boundary[0].level + " Gold-plating boundary"
	return strings.Join(lines, "\n"), nil
}

// issueCreateResult is the --json shape: the rendered gh argv is always included (even on
// a dry run) so a caller can see exactly what would run or did run.
type issueCreateResult struct {
	OK     bool                   `json:"ok"`
	DryRun bool                   `json:"dry_run"`
	Title  string                 `json:"title"`
	Repo   string                 `json:"repo,omitempty"`
	Labels []string               `json:"labels,omitempty"`
	Args   []string               `json:"args"`
	URL    string                 `json:"url,omitempty"`
	Error  string                 `json:"error,omitempty"`
	Scrub  issueScrubVerdictJSON  `json:"scrub"`
	Dedupe *issueCreateDedupeJSON `json:"dedupe,omitempty"`
}

func runIssueCreate(stdout, stderr io.Writer, argv []string) int {
	return runIssueCreateWith(stdout, stderr, argv, nil)
}

func issueCreateClassifyBody(body, category, layer string, registry categorybaseline.Registry) (string, error) {
	category = strings.ToLower(strings.TrimSpace(category))
	layer = strings.ToLower(strings.TrimSpace(layer))
	hasMetadata := regexp.MustCompile(`(?im)^##\s+(Category|Layer)\s*$`).MatchString(body)
	if category == "" && layer == "" && !hasMetadata {
		return body, nil
	}
	if category == "" && layer == "" {
		return "", fmt.Errorf("body already contains Category/Layer metadata; pass it through --category and --layer so it can be validated")
	}
	if category == "" {
		return "", fmt.Errorf("--layer requires --category")
	}
	var declaration *categorybaseline.Category
	for i := range registry.Categories {
		if registry.Categories[i].Name == category {
			declaration = &registry.Categories[i]
			break
		}
	}
	if declaration != nil {
		if layer == "" {
			return "", fmt.Errorf("category %q is baseline-governed; --layer is required", category)
		}
		known := false
		for _, candidate := range declaration.Layers {
			known = known || candidate == layer
		}
		if !known {
			return "", fmt.Errorf("layer %q is not declared for category %q (known: %s)", layer, category, strings.Join(declaration.Layers, ","))
		}
	}
	if layer == "" {
		return "", fmt.Errorf("--category requires --layer")
	}
	if hasMetadata {
		return "", fmt.Errorf("body already contains Category/Layer metadata; pass it only through --category and --layer")
	}
	return strings.TrimRight(body, "\r\n") + "\n\n## Category\n\n" + category + "\n\n## Layer\n\n" + layer + "\n", nil
}

// issueCreateCompanionRoots returns the (public, private) companion roots
// used to classify the paths a draft issue declares. The public root comes
// from ResolveCompanionRoots; an explicit --private-root directory wins for
// the private root.
func issueCreateCompanionRoots(explicitPrivateRoot string) (string, string) {
	pubRoot, privRoot := ResolveCompanionRoots()
	if r := strings.TrimSpace(explicitPrivateRoot); r != "" {
		privRoot = r
	}
	return pubRoot, privRoot
}

// issueCreateClassifyRoutingPath classifies one declared path against the
// two companion roots. A path that exists under both roots, or under
// neither, carries no repository signal.
func issueCreateClassifyRoutingPath(p, pubRoot, privRoot string) issuepolicy.PathRepoClass {
	under := func(root string) bool {
		if root == "" {
			return false
		}
		_, err := os.Stat(filepath.Join(root, p))
		return err == nil
	}
	pub, priv := under(pubRoot), under(privRoot)
	switch {
	case pub && priv:
		return issuepolicy.PathBoth
	case pub:
		return issuepolicy.PathPublicOnly
	case priv:
		return issuepolicy.PathPrivateOnly
	default:
		return issuepolicy.PathNeither
	}
}

// issueCreateOwningRepo derives the companion repository that owns the
// paths a draft issue declares. It is definitive only when at least one
// path resolves and every resolvable path agrees. The paths come from the
// same CandidateFromIssueDraft source the discoverability audit reads, so
// the two never disagree about which paths the draft declares.
func issueCreateOwningRepo(title, body, pubRoot, privRoot string) (issuepolicy.CompanionRepo, bool) {
	c := issuepolicy.CandidateFromIssueDraft(issuepolicy.IssueDraft{Title: title, Body: body})
	classes := make([]issuepolicy.PathRepoClass, 0, len(c.Paths))
	for _, p := range c.Paths {
		classes = append(classes, issueCreateClassifyRoutingPath(p, pubRoot, privRoot))
	}
	return issuepolicy.OwnCompanionRepo(classes)
}

// runIssueCreateWith is fak's smooth, structurally-ungated path for filing one GitHub
// issue: it shells to `gh issue create` from the trusted fak binary (runner defaults to
// runTaskHandoffGH, taskmgr.go:343-351) rather than the model proposing raw `gh issue
// create` via Bash — which is exactly the invocation internal/adjudicator/reversibility.go
// deliberately escalates (REQUIRE_WITNESS/ESCALATE, by design, not a false positive). A
// compiled verb shelling out internally was never in scope for that classifier, the same
// way `fak commit`/`fak sync push` already sidestep the `git push` family. The runner
// param exists purely so tests can inject a fake and assert on the built gh argv without
// ever invoking real gh.
func runIssueCreateWith(stdout, stderr io.Writer, argv []string, runner issueCreateRunner) int {
	fs := flag.NewFlagSet("issue create", flag.ContinueOnError)
	fs.SetOutput(stderr)
	title := fs.String("title", "", "issue title (required)")
	body := fs.String("body", "", "issue body text (exactly one of --body/--body-file)")
	bodyFile := fs.String("body-file", "", "path to a file containing the issue body")
	labels := fs.String("labels", "", "comma-separated labels")
	estimatePoints := fs.Float64("estimate-points", 0, "project-work estimate points (required when body lacks Work estimate)")
	parentBaselinePoints := fs.Float64("parent-baseline-points", 0, "parent production-scope baseline points (required when body lacks Overall completion contribution)")
	contributionPoints := fs.Float64("contribution-points", 0, "parent contribution points (default: estimate-points)")
	completionStandard := fs.String("completion-standard", "production", "production|integrated|staging|development|demo|prototype|experiment|research")
	targetEnvelope := fs.String("target-envelope", "", "production target envelope entries (required unless body declares them)")
	witnessedEnvelope := fs.String("witnessed-envelope", "", "directly witnessed envelope entries (required unless body declares them)")
	rawBody := fs.Bool("raw-body", false, "do not append/review project-work metadata (only for non-dispatchable administrative issues)")
	privateRoot := fs.String("private-root", "", "path to the private companion repo root (default: FAK_PRIVATE_DIR or FAK_PRIVATE_ROOT env, else sibling ../fak-private)")
	category := fs.String("category", "", "explicit category for baseline-aware dispatch")
	layer := fs.String("layer", "", "ordered layer within --category")
	repo := fs.String("repo", "", "owner/name override (default: gh infers from cwd)")
	auditDiscoverability := fs.Bool("audit-discoverability", true, "audit issue discoverability for orchestrator wave admission before creation")
	noAuditDiscoverability := fs.Bool("no-audit-discoverability", false, "bypass discoverability audit check")
	allowNonDispatchable := fs.Bool("allow-non-dispatchable", false, "allow filing issues that land in triage or subdivide queues")
	dryRun := fs.Bool("dry-run", false, "render the issue + gh argv without calling gh")
	dedupeChecked := fs.Bool("dedupe-checked", false, "run a bounded write-time near-duplicate pre-check against the open backlog")
	dedupeCap := fs.Int("dedupe-cap", 0, "bound the backlog scan (0 = issuefanout.DefaultDedupeCap)")
	dedupeThreshold := fs.Float64("dedupe-threshold", 0, "similarity floor (0 = issuededup.DefaultThreshold)")
	dedupeWarnOnly := fs.Bool("dedupe-warn-only", false, "warn on a near-duplicate instead of refusing")
	asJSON := fs.Bool("json", false, "emit the machine-readable result")
	if !parseFlags(fs, argv) {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintf(stderr, "fak-dev issue create: unexpected argument %q\n", fs.Arg(0))
		return 2
	}
	*title = strings.Join(strings.Fields(*title), " ")
	if *title == "" {
		fmt.Fprintln(stderr, "fak-dev issue create: --title is required")
		return 2
	}
	*title = hooks.ScrubHardwareNames(*title)
	if n := utf8.RuneCountInString(*title); n > maxIssueTitleRunes {
		fmt.Fprintf(stderr, "fak-dev issue create: --title is %d runes, exceeding GitHub's %d-rune limit\n", n, maxIssueTitleRunes)
		return 2
	}
	if strings.TrimSpace(*body) != "" && strings.TrimSpace(*bodyFile) != "" {
		fmt.Fprintln(stderr, "fak-dev issue create: pass exactly one of --body or --body-file")
		return 2
	}
	resolvedBody := *body
	if strings.TrimSpace(*bodyFile) != "" {
		b, err := os.ReadFile(*bodyFile)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev issue create: read --body-file: %v\n", err)
			return 2
		}
		resolvedBody = string(b)
	}
	resolvedBody = hooks.ScrubHardwareNames(resolvedBody)
	if strings.TrimSpace(resolvedBody) == "" {
		fmt.Fprintln(stderr, "fak-dev issue create: --body or --body-file is required")
		return 2
	}
	// Leak-scrub gate (fak-private #931): before ANY gh POST and before every other
	// contract assay — including the dry run, whose out-of-repo output can contain the
	// title/body and render locally. Publish-only-when-clean, fail-closed when the
	// scrubber is absent; --raw-body bypasses project metadata, never this gate.
	result := &issueCreateResult{DryRun: *dryRun, Title: *title, Repo: *repo}
	if code, refused := runIssueCreateScrubGate(stdout, stderr, result, *privateRoot, *title, resolvedBody, *asJSON); refused {
		return code
	}
	processCause := issuepolicy.AssessProcessCause(resolvedBody)
	if !processCause.Valid {
		fmt.Fprintf(stderr, "fak-dev issue create: invalid process cause: %s\n", strings.Join(processCause.Errors, "; "))
		return 2
	}

	if !*rawBody {
		var ok bool
		resolvedBody, ok = applyIssueCreateContractBody(stderr, *title, resolvedBody, issuepolicy.ProjectWorkAuthoring{
			EstimatePoints: *estimatePoints, ParentBaseline: *parentBaselinePoints,
			ContributionPoints: *contributionPoints, CompletionStandard: *completionStandard,
			TargetEnvelope: *targetEnvelope, WitnessedEnvelope: *witnessedEnvelope,
		})
		if !ok {
			return 2
		}
	}
	classifiedBody, err := issueCreateClassifyBody(resolvedBody, *category, *layer, categorybaseline.Load("."))
	if err != nil {
		fmt.Fprintf(stderr, "fak-dev issue create: %v\n", err)
		return 2
	}
	resolvedBody = classifiedBody
	processCause = issuepolicy.AssessProcessCause(resolvedBody)
	if !processCause.Valid {
		fmt.Fprintf(stderr, "fak-dev issue create: invalid process cause: %s\n", strings.Join(processCause.Errors, "; "))
		return 2
	}

	if strings.TrimSpace(*repo) == "" {
		pubRoot, privRoot := issueCreateCompanionRoots(*privateRoot)
		if owning, ok := issueCreateOwningRepo(*title, resolvedBody, pubRoot, privRoot); ok {
			*repo = owning.Name()
			result.Repo = *repo
		}
	}

	labelList := issueFanoutSplit(*labels)
	if !*rawBody {
		labelList = issueCreateShiftLeftLabels(*title, resolvedBody, labelList)
	}
	labelList, err = issueCreateProcessCauseLabels(labelList, processCause.Primary)
	if err != nil {
		fmt.Fprintf(stderr, "fak-dev issue create: %v\n", err)
		return 2
	}
	args := []string{"issue", "create", "--title", *title, "--body", resolvedBody}
	for _, l := range labelList {
		args = append(args, "--label", l)
	}
	if strings.TrimSpace(*repo) != "" {
		args = append(args, "--repo", *repo)
	}

	result.Labels = labelList
	result.Args = args

	if !*rawBody {
		if code, refused := issueCreateRunDedupeGate(stdout, stderr, result, nil, *dedupeChecked, *dedupeCap, *dedupeThreshold, *dedupeWarnOnly, *title, resolvedBody, *asJSON); refused {
			return code
		}
	}

	if *dryRun {
		result.OK = true
		if *asJSON {
			return encodeJSONOrFail(stdout, stderr, result, "fak-dev issue create")
		}
		fmt.Fprintf(stdout, "fak-dev issue create --dry-run: scrub clean; would run `gh %s`\n", strings.Join(args, " "))
		return 0
	}

	if *auditDiscoverability && !*noAuditDiscoverability && !*allowNonDispatchable && !*rawBody {
		if code, refused := checkIssueCreateDiscoverability(stdout, stderr, result, *title, resolvedBody, labelList, *repo, *asJSON); refused {
			return code
		}
	}

	if strings.TrimSpace(*repo) != "" {
		if code, refused := checkIssueCreateRepoBoundary(stdout, stderr, result, *privateRoot, *title, resolvedBody, *repo, *asJSON); refused {
			return code
		}
	}

	run := runner
	if run == nil {
		run = runTaskHandoffGH
	}
	out, errOut, ok := run(args)
	result.OK = ok
	result.URL = strings.TrimSpace(out)
	if !ok {
		result.Error = strings.TrimSpace(errOut)
		if *asJSON {
			encodeJSONOrFail(stdout, stderr, result, "fak-dev issue create")
		} else {
			fmt.Fprintf(stderr, "fak-dev issue create: gh failed: %s\n", result.Error)
		}
		return 1
	}
	issueCreateWriteBackFiledMarker(stderr, *bodyFile, *repo, result.URL)
	if *asJSON {
		return encodeJSONOrFail(stdout, stderr, result, "fak-dev issue create")
	}
	fmt.Fprintln(stdout, result.URL)
	return 0
}

func applyIssueCreateContractBody(stderr io.Writer, title, resolvedBody string, authoring issuepolicy.ProjectWorkAuthoring) (string, bool) {
	var err error
	resolvedBody, err = issueCreateShiftLeftScope(resolvedBody)
	if err != nil {
		fmt.Fprintf(stderr, "fak-dev issue create: %v\n", err)
		return "", false
	}
	frame := issuepolicy.AssessProblemFrame(issuepolicy.IssueDraft{Title: strings.TrimSpace(title), Body: resolvedBody})
	if !frame.Enforced {
		fmt.Fprintln(stderr, "fak-dev issue create: problem frame is incomplete: problem_frame_unclassified; repair: declare Centrality and P1-P4 with concrete evidence")
		return "", false
	}
	if !frame.Ready {
		fmt.Fprintf(stderr, "fak-dev issue create: problem frame is incomplete: %s; repair: %s\n", strings.Join(frame.Reasons, ","), strings.Join(frame.RepairActions, "; "))
		return "", false
	}
	resolvedBody, err = issuepolicy.AppendProjectWorkDefaults(resolvedBody, authoring)
	if err != nil {
		fmt.Fprintf(stderr, "fak-dev issue create: %v\n", err)
		return "", false
	}
	review := issuepolicy.ReviewIssueDraft(issuepolicy.IssueDraft{Title: strings.TrimSpace(title), Body: resolvedBody}, issuepolicy.Options{StrictProjectWork: true})
	if review.ProjectWork.Status != issuepolicy.ProjectWorkValid {
		fmt.Fprintf(stderr, "fak-dev issue create: generated project-work contract is %s: %s\n", review.ProjectWork.Status, strings.Join(review.ProjectWork.Invalid, "; "))
		return "", false
	}
	if review.OperatingEnvelope.Required && review.OperatingEnvelope.Status != issuepolicy.EnvelopeMet {
		fmt.Fprintf(stderr, "fak-dev issue create: generated production operating envelope is %s; gaps=%d invalid=%s\n", review.OperatingEnvelope.Status, len(review.OperatingEnvelope.Gaps), strings.Join(review.OperatingEnvelope.Invalid, "; "))
		return "", false
	}
	return resolvedBody, true
}

func checkIssueCreateDiscoverability(stdout, stderr io.Writer, result *issueCreateResult, title, resolvedBody string, labelList []string, repo string, asJSON bool) (int, bool) {
	draft := issuepolicy.IssueDraft{Title: title, Body: resolvedBody}
	for _, l := range labelList {
		draft.Labels = append(draft.Labels, issuepolicy.IssueLabel{Name: l})
	}
	audit := auditIssueDraftDiscoverability(draft, issuepolicy.Options{TargetPrivate: issueTargetRepoIsPrivate(repo)})
	if audit.Dispatchable {
		return 0, false
	}
	errMsg := fmt.Sprintf("issue is not dispatchable for wave orchestrator (placement: %s)", audit.Placement)
	fmt.Fprintf(stderr, "fak-dev issue create: %s\n", errMsg)
	if len(audit.MissingSections) > 0 {
		fmt.Fprintf(stderr, "  missing sections: %s\n", strings.Join(audit.MissingSections, ", "))
	}
	if len(audit.Reasons) > 0 {
		fmt.Fprintln(stderr, "  reasons:")
		for _, r := range audit.Reasons {
			fmt.Fprintf(stderr, "    - %s\n", r)
		}
	}
	if len(audit.RepairActions) > 0 {
		fmt.Fprintln(stderr, "  repair actions:")
		for i, a := range audit.RepairActions {
			fmt.Fprintf(stderr, "    %d. %s\n", i+1, a)
		}
	}
	fmt.Fprintln(stderr, "  (bypass with --no-audit-discoverability or --allow-non-dispatchable)")
	if asJSON {
		result.OK = false
		result.Error = errMsg
		encodeJSONOrFail(stdout, stderr, result, "fak-dev issue create")
	}
	return 3, true
}

func checkIssueCreateRepoBoundary(stdout, stderr io.Writer, result *issueCreateResult, privateRoot, title, resolvedBody, repo string, asJSON bool) (int, bool) {
	pubRoot, privRoot := issueCreateCompanionRoots(privateRoot)
	if owning, ok := issueCreateOwningRepo(title, resolvedBody, pubRoot, privRoot); ok &&
		issueTargetRepoIsPrivate(repo) != (owning == issuepolicy.RepoPrivate) {
		errMsg := fmt.Sprintf("declared paths belong to %s but --repo targets %s; pass --repo %s", owning.Name(), repo, owning.Name())
		fmt.Fprintf(stderr, "fak-dev issue create: %s\n", errMsg)
		if asJSON {
			result.OK = false
			result.Error = errMsg
			encodeJSONOrFail(stdout, stderr, result, "fak-dev issue create")
		}
		return 3, true
	}
	return 0, false
}

func issueCreateProcessCauseLabels(labels []string, primary string) ([]string, error) {
	want := issuepolicy.ProcessCauseLabel(primary)
	out := make([]string, 0, len(labels)+1)
	seenWant := false
	for _, label := range labels {
		label = strings.TrimSpace(label)
		if strings.HasPrefix(strings.ToLower(label), issuepolicy.ProcessCauseLabelPrefix) {
			if !strings.EqualFold(label, want) {
				return nil, fmt.Errorf("explicit process-cause label %q conflicts with body declaration %q", label, primary)
			}
			if seenWant {
				continue
			}
			seenWant = true
			label = want
		}
		out = append(out, label)
	}
	if !seenWant {
		out = append(out, want)
	}
	return out, nil
}

// issueCreateShiftLeftLabels derives and defaults canonical fleet labels from title and body
// when --labels is omitted or incomplete, shifting label derivation left to creation time.
func issueCreateShiftLeftLabels(title, body string, explicit []string) []string {
	var labels []string
	seen := make(map[string]bool)
	hasKind := false
	hasClass := false
	hasPriority := false
	hasGen := false

	add := func(l string) {
		l = strings.TrimSpace(l)
		if l == "" || seen[l] {
			return
		}
		seen[l] = true
		labels = append(labels, l)
		switch {
		case l == "enhancement" || l == "bug" || l == "documentation" || l == "performance" || l == "testing" || l == "build" || l == "research":
			hasKind = true
		case strings.HasPrefix(l, "class:"):
			hasClass = true
		case strings.HasPrefix(l, "priority/"):
			hasPriority = true
		case strings.HasPrefix(l, "gen/"):
			hasGen = true
		}
	}

	for _, l := range explicit {
		add(l)
	}

	lowerTitle := strings.ToLower(title)
	lowerBody := strings.ToLower(body)

	// 1. Kind from conventional commit prefix if not explicitly set
	if !hasKind {
		switch {
		case strings.HasPrefix(lowerTitle, "feat"):
			add("enhancement")
		case strings.HasPrefix(lowerTitle, "fix"):
			add("bug")
		case strings.HasPrefix(lowerTitle, "docs"):
			add("documentation")
		case strings.HasPrefix(lowerTitle, "perf"):
			add("performance")
		case strings.HasPrefix(lowerTitle, "test"):
			add("testing")
		case strings.HasPrefix(lowerTitle, "build") || strings.HasPrefix(lowerTitle, "ci"):
			add("build")
		case strings.HasPrefix(lowerTitle, "research"):
			add("research")
		default:
			add("enhancement")
		}
	}

	// 2. Class: default to class:dev if no class:* label set
	if !hasClass {
		add("class:dev")
	}

	// 3. Priority: default to priority/P1 if not explicitly set
	if !hasPriority {
		add("priority/P1")
	}

	// 4. Generation: fix/docs are gen/now, otherwise gen/next
	if !hasGen {
		if strings.HasPrefix(lowerTitle, "fix") || strings.HasPrefix(lowerTitle, "docs") {
			add("gen/now")
		} else {
			add("gen/next")
		}
	}

	// 5. Area from conventional commit scope in title e.g. type(scope):
	if start := strings.Index(lowerTitle, "("); start != -1 {
		if end := strings.Index(lowerTitle[start:], ")"); end != -1 {
			scope := lowerTitle[start+1 : start+end]
			switch scope {
			case "compute", "cuda", "gpu":
				add("compute")
			case "model", "moe", "loader":
				add("model")
			case "cachemeta", "kv", "radixkv":
				add("compute")
			case "gateway", "serve", "proxy":
				add("agentic-serving")
			case "cmd", "dispatch", "taskmgr":
				add("dispatch")
			case "bench":
				add("benchmark")
			case "security", "guard", "adjudicator":
				add("security")
			}
		}
	}

	// 6. Keywords from title/body for domain tags if explicit was empty
	if len(explicit) == 0 {
		text := lowerTitle + " " + lowerBody
		if strings.Contains(text, "cuda") {
			add("cuda")
		}
		if strings.Contains(text, "moe") || strings.Contains(text, "expert") {
			add("moe")
		}
		if strings.Contains(text, "quant") {
			add("quantization")
		}
		if strings.Contains(text, "pagedattention") || strings.Contains(text, "kv cache") || strings.Contains(text, "kv-cache") {
			add("pagedattention")
		}
	}

	return labels
}
