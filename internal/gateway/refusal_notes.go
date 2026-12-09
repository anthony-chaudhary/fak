package gateway

import (
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/negframe"
)

type refusalNote struct {
	render        func(ToolAdjudication) string
	confirmRecipe bool
}

var refusalNotes = []refusalNote{
	{render: remedyNote},
	{render: testTamperRefusalNote},
	{render: defaultDenyOperatorRemedy},
	{render: reversibilityGateNote, confirmRecipe: true},
	{render: livelockInBandNote},
	{render: operatorApprovalNote},
}

const detailOperatorApprovalID = "operator_approval_id"

func operatorApprovalNote(a ToolAdjudication) string {
	id := strings.TrimSpace(a.Verdict.Detail[detailOperatorApprovalID])
	if id == "" || a.Admitted {
		return ""
	}
	return "Operator override: approval id " + id + ". An attending operator can approve this exact call from their own shell (guard allow --approve " + id + "); then re-propose the identical call. The agent cannot approve it. With no operator attending, continue with the recovery above."
}

const RecoveryPivotAdmittedTool = "PIVOT_ADMITTED_TOOL"

const RecoveryUseFileTools = "USE_FILE_TOOLS"

const RecoveryDispatchSubagent = "DISPATCH_SUBAGENT"

const subagentDispatchRemedy = "A subagent spawn cannot prove its write footprint, so it is refused and will be refused again. Do not re-propose this spawn. Delegate the step to an already-running lane, run the step in-process with admitted tools, or ask the operator to dispatch it."

func subagentDispatchRefusal(tool string, v WireVerdict) WireVerdict {
	if !subagentSpawnName(tool) {
		return v
	}
	if v.Detail == nil {
		v.Detail = make(map[string]string)
	}
	v.Detail["recovery"] = RecoveryDispatchSubagent
	v.Detail["remedy"] = subagentDispatchRemedy
	return v
}

const RecoveryTestTamper = "WRITE_NEW_TEST_OR_TEST_LANE"

func testTamperRefusalNote(a ToolAdjudication) string {
	if reasonOrKind(a.Verdict) != "TEST_TAMPER_REFUSED" {
		return ""
	}
	target := strings.TrimSpace(a.Verdict.Detail["target"])
	if target == "" {
		target = strings.TrimSpace(a.Verdict.Detail["claim"])
	}
	scope := "committed tests"
	if target != "" {
		scope = "committed test " + target
	}
	return "recovery=" + RecoveryTestTamper + ": test-immunity protects " + scope + ". Write new tests in a new *_test.go file via Write or route committed test deltas to the test lane; skip lease recovery."
}

const leaseAdmissionBy = "lease-admission"

func defaultDenyOperatorRemedy(a ToolAdjudication) string {
	if reasonOrKind(a.Verdict) == "TEST_TAMPER_REFUSED" {
		return ""
	}
	tool := refusalCommandTool(a.Tool)
	if a.Verdict.By == leaseAdmissionBy {
		failureCode := strings.TrimSpace(a.Verdict.Detail["admission_failure"])
		if failureCode == "" && reasonOrKind(a.Verdict) == "DEFAULT_DENY" {
			return "recovery=" + RecoveryUseFileTools + ": Legacy/untyped lease refusal; cause unavailable. Inspect actual claim and authority; use file tools only for a workspace file mutation."
		}
		failure := leaseAdmissionFailure(failureCode)
		if failure == leaseFailureUnknownFootprint && subagentSpawnName(a.Tool) {
			return "recovery=" + RecoveryDispatchSubagent
		}
		diagnostic, known := diagnosticForLeaseAdmissionFailure(failure)
		if !known {
			return "recovery=" + leaseRecoveryInspectAdmission + ": " + tool + " was refused by lease admission. Inspect the actual refusal claim and authority state before choosing a recovery; missing or unrecognized diagnostic metadata does not identify a failure class."
		}
		if remedy := strings.TrimSpace(a.Verdict.Detail["remedy"]); remedy != "" && remedy == diagnostic.remedy {
			return "recovery=" + diagnostic.recovery
		}
		return "recovery=" + diagnostic.recovery + ": " + diagnostic.remedy
	}
	if reasonOrKind(a.Verdict) != "DEFAULT_DENY" {
		return ""
	}
	return "recovery=" + RecoveryPivotAdmittedTool + ": " + tool + " is not on this session's capability floor. Redo the step with an admitted tool, decompose into S0/S1 leaves, land safe verified partial progress, or emit a structured ABSTAIN record citing DEFAULT_DENY; `fak recover DEFAULT_DENY` lists the steps. Widening the floor is an out-of-band operator change this session neither makes nor waits for."
}

func OperatorRemedyCommand(a ToolAdjudication) string {
	if a.Verdict.Detail != nil {
		if cmd := strings.TrimSpace(a.Verdict.Detail["operator_remedy"]); cmd != "" {
			return cmd
		}
		if cmd := strings.TrimSpace(a.Verdict.Detail["operator_action"]); cmd != "" {
			return cmd
		}
	}
	if id := strings.TrimSpace(a.Verdict.Detail[detailOperatorApprovalID]); id != "" && !a.Admitted {
		return "fak guard allow --approve " + id
	}
	r := reasonOrKind(a.Verdict)
	if r == "DEFAULT_DENY" && a.Verdict.By == leaseAdmissionBy {
		return ""
	}
	if r == "DEFAULT_DENY" || r == "POLICY_BLOCK" {
		tool := refusalCommandTool(a.Tool)
		return "fak guard allow --ttl 15m " + tool
	}
	return ""
}

func AttachOperatorRemedyMetadata(a *ToolAdjudication) {
	if a == nil {
		return
	}
	cmd := OperatorRemedyCommand(*a)
	if cmd == "" {
		return
	}
	if a.Verdict.Detail == nil {
		a.Verdict.Detail = make(map[string]string)
	}
	if _, ok := a.Verdict.Detail["operator_remedy"]; !ok {
		a.Verdict.Detail["operator_remedy"] = cmd
	}
}

// OperatorRemedies returns all distinct operator remediation commands for a slice of adjudications.
func OperatorRemedies(adjs []ToolAdjudication) []string {
	seen := make(map[string]bool)
	var cmds []string
	for _, a := range adjs {
		cmd := OperatorRemedyCommand(a)
		if cmd != "" && !seen[cmd] {
			seen[cmd] = true
			cmds = append(cmds, cmd)
		}
	}
	return cmds
}

const (
	HeaderOperatorRemedy = "X-Fak-Operator-Remedy"
	HeaderOperatorAction = "X-Fak-Operator-Action"
)

func SetOperatorRemedyHeaders(w http.ResponseWriter, adjs []ToolAdjudication) {
	if w == nil {
		return
	}
	remedies := OperatorRemedies(adjs)
	if len(remedies) > 0 {
		val := strings.Join(remedies, "; ")
		w.Header().Set(HeaderOperatorRemedy, val)
		w.Header().Set(HeaderOperatorAction, val)
	}
}

const sanitizedOperatorFloorChange = "consult operator to widen capability floor (out-of-band; in-session recovery=" + RecoveryPivotAdmittedTool + ")"

var reExecutableSecurityCmd = regexp.MustCompile("`[^`]*\\bfak\\s+guard\\b[^`]*`")

func stripExecutableSecurityCommands(s string) string {
	if strings.Contains(s, "`") && strings.Contains(s, "fak guard") {
		s = reExecutableSecurityCmd.ReplaceAllString(s, sanitizedOperatorFloorChange)
	}
	if strings.Contains(s, "fak guard allow") {
		s = strings.ReplaceAll(s, "fak guard allow", sanitizedOperatorFloorChange)
	}
	return s
}

func refusalCommandTool(tool string) string {
	tool = strings.TrimSpace(tool)
	if tool == "" {
		return "<tool>"
	}
	for _, r := range tool {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') ||
			r == '_' || r == '-' || r == '.' || r == ':' {
			continue
		}
		return "<tool>"
	}
	return tool
}

func renderRefusalNotes(a ToolAdjudication) (notes string, confirmRecipe bool) {
	parts := make([]string, 0, len(refusalNotes))
	for _, n := range refusalNotes {
		if s := n.render(a); s != "" {
			parts = append(parts, s)
			if n.confirmRecipe {
				confirmRecipe = true
			}
		}
	}
	return stripExecutableSecurityCommands(strings.Join(parts, " ")), confirmRecipe
}

func compiledSidestepRemedy(a ToolAdjudication) bool {
	return strings.Contains(a.Verdict.Detail["remedy"], "fak ")
}

func denySummary(adjs []ToolAdjudication) string {
	parts := make([]string, 0, len(adjs))
	for _, a := range adjs {
		constraint := fmt.Sprintf("%s: %s (%s/%s)", a.Tool, a.Verdict.Kind, reasonOrKind(a.Verdict), a.Verdict.Disposition)
		notes, _ := renderRefusalNotes(a)
		if notes == "" {
			notes = errorAffordance(reasonOrKind(a.Verdict))
		}
		parts = append(parts, notes+" Constraint: "+constraint)
	}
	return negframe.ReframeFakOnly(
		negframe.Fak("Allowed next step for each refused tool call: "),
		negframe.Opaque(strings.Join(parts, "; ")),
	)
}

func adjudicationNote(adjs []ToolAdjudication) string {
	denied := make([]string, 0, len(adjs))
	deniedAdjs := make([]ToolAdjudication, 0, len(adjs))
	repairs := make([]ToolAdjudication, 0, len(adjs))
	allowedLoops := make([]string, 0, len(adjs))
	hasConfirmRecipe := false
	hasCompiledSidestep := false
	for _, a := range adjs {
		switch {
		case !a.Admitted:
			constraint := fmt.Sprintf("%s (%s/%s)", a.Tool, reasonOrKind(a.Verdict), a.Verdict.Disposition)
			notes, recipe := renderRefusalNotes(a)
			if notes == "" {
				notes = errorAffordance(reasonOrKind(a.Verdict))
			}
			entry := notes + " Constraint: " + constraint
			if recipe {
				hasConfirmRecipe = true
				if compiledSidestepRemedy(a) {
					hasCompiledSidestep = true
				}
			}
			denied = append(denied, entry)
			deniedAdjs = append(deniedAdjs, a)
		case a.Admitted && a.Livelock != nil:
			allowedLoops = append(allowedLoops, livelockInBandNote(a))
		case len(a.RepairedArguments) > 0:
			repairs = append(repairs, a)
		}
	}
	if len(denied) == 0 && len(repairs) == 0 && len(allowedLoops) == 0 {
		return ""
	}
	fragments := make([]negframe.Fragment, 0, 12)
	writeFak := func(text string) { fragments = append(fragments, negframe.Fak(text)) }
	writeOpaque := func(text string) { fragments = append(fragments, negframe.Opaque(text)) }
	writeFak("[fak] ")
	if len(denied) > 0 {
		writeFak("Allowed next step for ")
		writeFak(strconv.Itoa(len(denied)))
		writeFak(" refused tool call(s): ")
		joined := strings.Join(denied, "; ")
		writeOpaque(joined)
		if !strings.HasSuffix(joined, ".") {
			writeFak(".")
		}
		switch {
		case hasConfirmRecipe && hasCompiledSidestep:
			writeFak(" A preview-confirm refusal is a pause, not a denial — and the simplest resolution is the sanctioned compiled alternative named above, which sidesteps the gate entirely and needs no token. Prefer it. Only if you specifically need the raw gated call, re-propose that same call byte-identical with only the _fak_confirm key added. This is per-tool feedback, not a session stop. Do not re-propose any other refused call unchanged; choose an allowed alternative. A session stop only comes from a declared stop policy.")
		case hasConfirmRecipe:
			writeFak(" A preview-confirm refusal is a pause, not a denial: the sanctioned next step is to re-propose that same call with only the _fak_confirm key added. This is per-tool feedback, not a session stop. Do not re-propose any other refused call unchanged; choose an allowed alternative. A session stop only comes from a declared stop policy.")
		default:
			writeFak(" This is per-tool feedback, not a session stop. Do not re-propose a refused call unchanged; fix the arguments/tool choice or choose an allowed alternative. A session stop only comes from a declared stop policy.")
		}
		writeOpaque(recoveryHint(deniedAdjs))
		writeOpaque(complaintHint(deniedAdjs))
	}
	if len(repairs) > 0 {
		if len(denied) > 0 {
			writeFak(" ")
		}
		renderRepairSummary(writeFak, writeOpaque, repairs)
	}
	if len(allowedLoops) > 0 {
		if len(denied) > 0 || len(repairs) > 0 {
			writeFak(" ")
		}
		writeFak("observed repeated admitted tool call(s): ")
		writeOpaque(strings.Join(allowedLoops, "; "))
		writeFak(". This is advisory: do not repeat a successful identical call unchanged unless you can name the new evidence it will produce.")
	}
	return journalReframeFragments(reframeJournalPath(), "", "gateway.refusal_note", reframeJournalArm(), fragments, time.Now())
}

const maxRepairGroups = 5

// repairGroup is one tool+mechanism tally entry of the per-turn repair summary.
type repairGroup struct {
	tool  string
	tag   string
	count int
}

func repairReasonTag(a ToolAdjudication) string {
	switch autorepair := a.Verdict.Detail["autorepair"]; autorepair {
	case "read_to_fak_read":
		return "path anchors"
	case "grep_to_fak_grep", "glob_to_fak_glob":
		if a.Verdict.Detail["pattern_canonicalized"] != "" {
			return "brace escape"
		}
		return "path anchors"
	case "sidestep":
		return "sanctioned verb"
	default:
		if strings.Contains(a.Verdict.By, "reversibility") {
			return "sanctioned verb"
		}
		return "args normalized"
	}
}

// fak-authored framing.
func renderRepairSummary(writeFak, writeOpaque func(string), repairs []ToolAdjudication) {
	writeFak("repaired ")
	writeFak(strconv.Itoa(len(repairs)))
	writeFak(" call(s): ")
	groups := make([]repairGroup, 0, len(repairs))
	index := make(map[string]int, len(repairs))
	for _, a := range repairs {
		tag := repairReasonTag(a)
		key := a.Tool + "\x00" + tag
		if i, ok := index[key]; ok {
			groups[i].count++
			continue
		}
		index[key] = len(groups)
		groups = append(groups, repairGroup{tool: a.Tool, tag: tag, count: 1})
	}
	shown := groups
	if len(shown) > maxRepairGroups {
		shown = shown[:maxRepairGroups]
	}
	shownCalls := 0
	for i, g := range shown {
		if i > 0 {
			writeFak(", ")
		}
		writeOpaque(g.tool)
		writeFak(" x" + strconv.Itoa(g.count) + " (" + g.tag + ")")
		shownCalls += g.count
	}
	if rest := len(repairs) - shownCalls; rest > 0 {
		writeFak(" +" + strconv.Itoa(rest) + " more call(s)")
	}
	writeFak(".")
}

func prependAdjudicationContentNote(content string, adjs []ToolAdjudication) string {
	note := adjudicationNote(adjs)
	if note == "" {
		return content
	}
	if strings.TrimSpace(content) == "" {
		return note
	}
	return note + "\n" + content
}

func livelockInBandNote(a ToolAdjudication) string {
	if a.Livelock == nil {
		return ""
	}
	note := fmt.Sprintf("LIVELOCK_DETECTED repeat=%d repeated_call=%s approach=%s",
		a.Livelock.RepeatCount,
		livelockCallLabel(*a.Livelock),
		a.Livelock.SuggestedChange)
	if a.Livelock.Escalate {
		note += " ABORT=terminal (this identical call has been refused too many times; it will NOT be admitted — stop retrying, end the turn, and report the blocker with a witness)"
	} else if a.Livelock.Fuse {
		note += " fuse=armed (this repeated call was refused; changing approach is required, not optional)"
	}
	return note
}

func recoveryHint(denied []ToolAdjudication) string {
	var tokens []string
	seen := make(map[string]bool)
	for _, a := range denied {
		tok := recoveryTokenForAdjudication(a)
		if tok != "" && !seen[tok] {
			seen[tok] = true
			tokens = append(tokens, tok)
		}
	}
	if len(tokens) == 0 {
		return ""
	}
	if len(tokens) == 1 {
		return fmt.Sprintf(" Run `fak recover %s` for structured, actionable recovery steps.", tokens[0])
	}
	return fmt.Sprintf(" Run `fak recover <TOKEN>` for structured, actionable recovery steps (applicable tokens: %s).", strings.Join(tokens, ", "))
}

func complaintHint(denied []ToolAdjudication) string {
	if len(denied) == 0 {
		return ""
	}
	reason, tool := "<REASON>", "<TOOL>"
	selector := ""
	if len(denied) == 1 {
		if r := strings.TrimSpace(reasonOrKind(denied[0].Verdict)); r != "" {
			reason = r
		}
		if t := strings.TrimSpace(denied[0].Tool); t != "" {
			tool = t
		}
		if d := strings.TrimSpace(denied[0].ArgsDigest); d != "" {
			selector = " --args-digest " + d
		}
	}
	return fmt.Sprintf(" Judge a refusal wrong — a false positive, or a gate that"+
		" over-refuses? Appeal it: `fak complain --summary \"…\" --reason %s --tool %s"+
		" --from-journal%s` files one deduplicating issue with the witnessed verdict"+
		" attached. Adapt first; appeal only when you are confident the guard, not"+
		" your call, is wrong.", reason, tool, selector)
}

var (
	reFakHeaderTag        = regexp.MustCompile(`\[FAK GATE:\s*([^\]]+)\]`)
	reParenVerdict        = regexp.MustCompile(`\(([A-Z0-9_]+)/[A-Z0-9_]+\)`)
	reExplicitReasonKw    = regexp.MustCompile(`(?i)(?:^|[\r\n\s,;])reason:\s*([A-Za-z0-9_]+)`)
	reNextActionPrefix    = regexp.MustCompile(`(?i)^(?:next\s*action|next\s*step|actionable\s*affordance|action):\s*`)
	reBoilerplateTrailers = []*regexp.Regexp{
		regexp.MustCompile(`(?i)This is per-tool feedback, not a session stop\..*`),
		regexp.MustCompile(`(?i)Judge a refusal wrong.*`),
		regexp.MustCompile(`(?i)A session stop only comes from a declared stop policy\..*`),
		regexp.MustCompile(`(?i)Do not re-propose.*`),
		regexp.MustCompile(`(?i)Contact [^\s]+ for policy adjustments\..*`),
		regexp.MustCompile(`(?i)For support, visit:.*`),
	}
	reBoilerplateHeaders = []*regexp.Regexp{
		regexp.MustCompile(`(?i)^refusal\s+details:\s*`),
		regexp.MustCompile(`(?i)^detailed\s+policy\s+refusal[^:]*:\s*`),
		regexp.MustCompile(`(?i)^error:\s*`),
		regexp.MustCompile(`(?i)^allowed\s+next\s+step[^\:]*:\s*`),
	}
	reMultiSpace        = regexp.MustCompile(`[ \t]+`)
	reNextActionMarkers = []*regexp.Regexp{
		regexp.MustCompile(`(?i)\b(?:next\s+action|next\s+step|actionable\s+affordance):\s*([^\r\n]+)`),
		regexp.MustCompile(`(?i)\baction:\s*([^\r\n]+)`),
		regexp.MustCompile(`(?i)\bsanctioned\s+alternative:\s*([^\r\n;]+)`),
		regexp.MustCompile(`(?i)\boperator\s+choice(?:\s*\([^)]*\))?:\s*([^\r\n;]+)`),
		regexp.MustCompile(`(?i)\bremedy:\s*([^\r\n;]+)`),
		regexp.MustCompile(`(?i)\ballowed\s+next\s+step(?:\s+for[^\:]*)?:\s*([^\r\n;]+)`),
	}
)

func cleanReasonToken(r string) string {
	r = strings.TrimSpace(r)
	if strings.HasPrefix(strings.ToUpper(r), "[FAK GATE:") {
		r = strings.TrimPrefix(r, "[FAK GATE:")
		r = strings.TrimPrefix(r, "[fak gate:")
		r = strings.TrimSuffix(r, "]")
	}
	r = strings.TrimSpace(r)
	if idx := strings.Index(r, "/"); idx > 0 {
		r = r[:idx]
	}
	var buf strings.Builder
	for _, ch := range r {
		if (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' {
			buf.WriteRune(ch)
		} else {
			break
		}
	}
	return strings.ToUpper(buf.String())
}

func extractReasonFromText(text string) string {
	if m := reFakHeaderTag.FindStringSubmatch(text); len(m) > 1 {
		if c := cleanReasonToken(m[1]); c != "" {
			return c
		}
	}
	if m := reParenVerdict.FindStringSubmatch(text); len(m) > 1 {
		if c := cleanReasonToken(m[1]); c != "" {
			return c
		}
	}
	if m := reExplicitReasonKw.FindStringSubmatch(text); len(m) > 1 {
		if c := cleanReasonToken(m[1]); c != "" {
			return c
		}
	}
	knownReasons := []string{
		"POLICY_BLOCK",
		"DEFAULT_DENY",
		"REVERSIBILITY_CONFIRM",
		"FILE_ADMISSION",
		"OFF_TRUNK",
		"OUT_OF_TREE_WRITE",
		"SELF_MODIFY",
		"OVERHEAD_BUDGET_EXCEEDED",
		"INVALID_TOOL_ARGUMENTS",
		"LIVELOCK_DETECTED",
		"NEEDS_WITNESS",
		"PERMISSION_DENIED",
		"RECOVERY_REQUIRED",
		"CORE_LOCK",
	}
	for _, kr := range knownReasons {
		if strings.Contains(text, kr) {
			return kr
		}
	}
	return ""
}

func extractNextActionAndCleanMessage(msg string) (string, string) {
	msgClean := msg
	var action string

	for _, pat := range reNextActionMarkers {
		loc := pat.FindStringSubmatchIndex(msgClean)
		if len(loc) >= 4 {
			captured := strings.TrimSpace(msgClean[loc[2]:loc[3]])
			before := msgClean[:loc[0]]
			after := msgClean[loc[1]:]
			msgClean = before + " " + after

			delimiters := []string{
				"Constraint:",
				"constraint:",
				"This is per-tool feedback",
				"Judge a refusal",
				"Session ID:",
				"Audit ID:",
				"Timestamp:",
			}
			for _, d := range delimiters {
				if idx := strings.Index(captured, d); idx > 0 {
					trailer := captured[idx:]
					captured = strings.TrimSpace(captured[:idx])
					msgClean += " " + trailer
				}
			}
			action = captured
			break
		}
	}

	return action, msgClean
}

func defaultAffordanceForReason(reason string) string {
	if aff := errorAffordance(reason); aff != "" && aff != reason {
		return aff
	}
	switch reason {
	case "REVERSIBILITY_CONFIRM":
		return "re-propose with _fak_confirm key or choose sanctioned alternative"
	case "DEFAULT_DENY":
		return "decompose into S0/S1 leaves, pivot to permitted tools, or emit a structured ABSTAIN record"
	case "LIVELOCK_DETECTED":
		return "change approach; identical repeated calls are refused"
	case "NEEDS_WITNESS":
		return "attach required witness artifact and retry"
	case "FILE_ADMISSION":
		return "stage only admitted workspace files"
	case "OFF_TRUNK":
		return "commit on main with fak commit --path <owned-path> -m <message>"
	case "OUT_OF_TREE_WRITE":
		return "write inside the workspace or place scratch data in the OS temp directory"
	case "SELF_MODIFY":
		return "route an authorized core-lock edit through maintenance witness or compiled verb"
	case "OVERHEAD_BUDGET_EXCEEDED":
		return "reduce overhead or update declared envelope"
	case "INVALID_TOOL_ARGUMENTS":
		return "correct tool arguments to match schema and retry"
	default:
		return "choose an admitted tool, land safe partial deliverables, or emit a structured ABSTAIN record"
	}
}

func defaultBriefReasonForReason(reason string) string {
	switch reason {
	case "POLICY_BLOCK":
		return "tool execution blocked by policy"
	case "DEFAULT_DENY":
		return "unregistered tool blocked by default-deny floor"
	case "REVERSIBILITY_CONFIRM":
		return "state-modifying operation requires confirmation"
	case "OFF_TRUNK":
		return "commits must be made on main trunk"
	case "OUT_OF_TREE_WRITE":
		return "write outside workspace blocked"
	case "SELF_MODIFY":
		return "core-lock modification blocked"
	case "INVALID_TOOL_ARGUMENTS":
		return "tool arguments invalid"
	case "LIVELOCK_DETECTED":
		return "repeated identical call blocked"
	case "NEEDS_WITNESS":
		return "operation requires witness artifact"
	case "FILE_ADMISSION":
		return "file path admission refused"
	default:
		if reason != "" {
			return fmt.Sprintf("operation blocked by %s gate", reason)
		}
		return "operation blocked by gate"
	}
}

func selectInformativeLine(text string) string {
	text = strings.ReplaceAll(text, "\r", "")
	lines := strings.Split(text, "\n")
	var informative []string
	var violationLine string
	for _, rawLine := range lines {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		lower := strings.ToLower(line)
		if strings.HasPrefix(lower, "refusal details") ||
			strings.HasPrefix(lower, "detailed policy refusal") ||
			strings.HasPrefix(lower, "error:") ||
			strings.HasPrefix(lower, "reason:") ||
			strings.HasPrefix(lower, "status:") ||
			strings.HasPrefix(lower, "audit id:") ||
			strings.HasPrefix(lower, "session id:") ||
			strings.HasPrefix(lower, "diagnostic id:") ||
			strings.HasPrefix(lower, "timestamp:") ||
			strings.HasPrefix(lower, "turn:") ||
			strings.HasPrefix(lower, "rule id:") ||
			strings.HasPrefix(lower, "policy file:") {
			continue
		}
		if strings.HasPrefix(lower, "violation:") {
			violationLine = strings.TrimSpace(line[len("violation:"):])
			continue
		}
		informative = append(informative, line)
	}
	if violationLine != "" {
		return violationLine
	}
	if len(informative) == 0 {
		return text
	}
	for _, l := range informative {
		low := strings.ToLower(l)
		if strings.Contains(low, "violation") ||
			strings.Contains(low, "blocked") ||
			strings.Contains(low, "refused") ||
			strings.Contains(low, "denied") ||
			strings.Contains(low, "prohibited") ||
			strings.Contains(low, "forbidden") {
			return l
		}
	}
	return informative[0]
}

func cleanBriefReason(reason, msg string) string {
	msg = selectInformativeLine(msg)

	msg = reFakHeaderTag.ReplaceAllString(msg, "")
	msg = strings.TrimPrefix(msg, "[fak]")
	msg = strings.TrimSpace(msg)

	for _, re := range reBoilerplateTrailers {
		msg = re.ReplaceAllString(msg, "")
	}

	for _, re := range reBoilerplateHeaders {
		msg = re.ReplaceAllString(msg, "")
	}

	msg = strings.ReplaceAll(msg, "\r", " ")
	msg = strings.ReplaceAll(msg, "\n", " ")
	msg = reMultiSpace.ReplaceAllString(msg, " ")
	msg = strings.TrimSpace(msg)

	if strings.HasPrefix(strings.ToLower(msg), "constraint:") {
		msg = strings.TrimSpace(msg[len("constraint:"):])
	}
	if idx := strings.Index(msg, "Constraint:"); idx > 15 {
		msg = strings.TrimSpace(msg[:idx])
	}

	if len(msg) > 160 {
		if idx := strings.Index(msg[20:], ". "); idx >= 0 && (20+idx+1) <= 160 {
			msg = strings.TrimSpace(msg[:20+idx+1])
		} else if idx := strings.Index(msg[20:], "; "); idx >= 0 && (20+idx) <= 160 {
			msg = strings.TrimSpace(msg[:20+idx])
		} else if lastSpace := strings.LastIndex(msg[:140], " "); lastSpace > 30 {
			msg = strings.TrimSpace(msg[:lastSpace]) + "..."
		}
	}

	msg = negframe.Reframe(msg)

	if msg == "" {
		msg = defaultBriefReasonForReason(reason)
	}

	msg = strings.ReplaceAll(msg, "\r", " ")
	msg = strings.ReplaceAll(msg, "\n", " ")
	msg = reMultiSpace.ReplaceAllString(msg, " ")
	return strings.TrimSpace(msg)
}

func FormatCompactRefusalNote(reason string, message string, nextAction string) string {
	cleanedReason := cleanReasonToken(reason)
	if cleanedReason == "" {
		cleanedReason = extractReasonFromText(message)
	}
	if cleanedReason == "" {
		cleanedReason = "POLICY_BLOCK"
	}

	extractedAction, cleanedMsg := extractNextActionAndCleanMessage(message)
	action := strings.TrimSpace(nextAction)
	if action != "" {
		action = reNextActionPrefix.ReplaceAllString(action, "")
		action = strings.TrimSpace(action)
	} else if extractedAction != "" {
		action = extractedAction
	} else {
		action = defaultAffordanceForReason(cleanedReason)
	}

	action = strings.ReplaceAll(action, "\r", " ")
	action = strings.ReplaceAll(action, "\n", " ")
	action = reMultiSpace.ReplaceAllString(action, " ")
	action = strings.TrimSpace(action)

	briefReason := cleanBriefReason(cleanedReason, cleanedMsg)

	line1 := fmt.Sprintf("[FAK GATE: %s] %s", cleanedReason, briefReason)
	line2 := fmt.Sprintf("Next Action: %s", action)

	line1 = strings.TrimSpace(strings.ReplaceAll(strings.ReplaceAll(line1, "\r", " "), "\n", " "))
	line2 = strings.TrimSpace(strings.ReplaceAll(strings.ReplaceAll(line2, "\r", " "), "\n", " "))

	return line1 + "\n" + line2
}

func CompressRefusalNote(rawNote string) string {
	reason := extractReasonFromText(rawNote)
	return FormatCompactRefusalNote(reason, rawNote, "")
}

// CompactDenySummary renders a compressed 2-line refusal note envelope for refused tool calls.
func CompactDenySummary(adjs []ToolAdjudication) string {
	raw := denySummary(adjs)
	return CompressRefusalNote(raw)
}
