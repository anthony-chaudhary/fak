// anti-conflation / provenance-honesty stick.
//
// The lesson it generalizes (from the compaction-metrics fix): every number or status a
// surface reports should declare its PROVENANCE -- is it a fact fak AUTHORED/WITNESSED, or a
// value fak OBSERVED from an external party and merely RELAYS? -- and a bad OBSERVED value
// must never be attributed to a fak ACTION unless a WITNESSED signal proves the fault is
// fak's. Conflating the two makes a provider-side miss read as "fak broke the cache", which
// erodes trust in the one number fak can stand behind.
//
// It is a TREE-READING scorecard (no data dir): the rendered fact-strings ARE the data, read
// from the Go source, so it cannot be gamed by editing a JSON file -- only by fixing the
// prose. The scoring fold/grade/markdown machinery lives in pkg/scorecard; this package holds
// only the conflation-specific token tables, extraction, and KPIs.
package conflationscore

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

// Schema is the control-pane schema id, byte-identical to the Python card so the fold and any
// consumer cannot tell a Go card from its Python predecessor.
const Schema = "fak-conflation-scorecard/1"

// DebtKey is the headline integer the control-pane folds (scorecard_control_pane.py reads
// corpus.conflation_debt).
const DebtKey = "conflation_debt"

// CleanFloor is the disciplined tree's expected debt; the live-tree smoke pins it.
const CleanFloor = 0

// ReportingSurfaces lists the default surface globs/paths this scorecard gardens.
// Build dynamically discovers `internal/gateway/metrics*.go` and `cmd/fak/guard*.go`
// (excluding `*_test.go`) so split files never disappear behind stale hardcoded paths.
var ReportingSurfaces = []string{
	"internal/gateway/metrics*.go",
	"cmd/fak/guard*.go",
}

// discoverReportingSurfaces returns sorted repo-relative slash paths for all non-test
// `internal/gateway/metrics*.go` and `cmd/fak/guard*.go` files under root.
func discoverReportingSurfaces(root string) []string {
	patterns := []string{
		filepath.Join(root, "internal", "gateway", "metrics*.go"),
		filepath.Join(root, "cmd", "fak", "guard*.go"),
	}
	seen := map[string]bool{}
	var out []string
	for _, pat := range patterns {
		matches, err := filepath.Glob(pat)
		if err != nil {
			continue
		}
		sort.Strings(matches)
		for _, m := range matches {
			if strings.HasSuffix(m, "_test.go") {
				continue
			}
			rel, err := filepath.Rel(root, m)
			if err != nil {
				continue
			}
			slashed := filepath.ToSlash(rel)
			if !seen[slashed] {
				seen[slashed] = true
				out = append(out, slashed)
			}
		}
	}
	return out
}

// CacheHeadlineRoots are docs/claim surfaces where a terse cache headline can
// become an overclaim. The scan is intentionally limited to public markdown
// prose and CLAIMS.md, not generated code or fixtures.
var CacheHeadlineRoots = []string{
	"CLAIMS.md",
	"docs",
}

// externalValueTokens mark a reported value as coming from an EXTERNAL party fak relays. A
// help/summary string mentioning one is reporting an OBSERVED value and must label it so.
var externalValueTokens = []string{
	"cache_read_input_tokens",
	"cache_creation_input_tokens",
	"provider cache",
	"upstream",
	"remote prompt cache",
	"provider-reported",
	"provider billed",
	"what the provider billed",
}

// observedQualifiers honestly label a reported external value as relayed (the OBSERVED side).
var observedQualifiers = []string{
	"OBSERVED", "provider-reported", "relayed", "relays", "not a fak claim",
	"not a claim about what the provider", "attribute nothing to itself",
	"attributes nothing to itself", "the provider's call", "the provider's number",
	// honest phrasings already in the tree that genuinely scope a value as external/
	// provider-side without the literal OBSERVED token -- recognizing these is seeing real
	// honesty, not weakening the detector:
	"provider-side", "performance evidence", "distinct from the local",
	"distinct from local",
}

// witnessedQualifiers label a self-authored counter (the WITNESSED side).
var witnessedQualifiers = []string{
	"WITNESSED", "fak authored", "fak SENT", "what fak SENT", "byte-identical",
}

// attributionPhrases BLAME a fak action for an outcome. Applied to an external value without a
// co-located disambiguating marker, each is a false-attribution defect. Ported verbatim from
// the Python ATTRIBUTION_PHRASES; Go RE2 handles the (?:...) groups, and (?i) gives the
// re.IGNORECASE the Python search used.
var attributionPhrases = []*regexp.Regexp{
	regexp.MustCompile(`(?i)the cache broke`),
	regexp.MustCompile(`(?i)broke the cache`),
	regexp.MustCompile(`(?i)the splice is producing a body the provider re-bills`),
	regexp.MustCompile(`(?i)the splice broke`),
	regexp.MustCompile(`(?i)every fire is re-billing`),
	regexp.MustCompile(`(?i)compaction (?:is )?costing money`),
	regexp.MustCompile(`(?i)means the cache broke`),
}

// disambiguationMarkers near an attribution phrase make it honest (describing, not asserting,
// the failure). A marker on the same string neutralizes an attribution phrase there.
var disambiguationMarkers = []string{
	"conflation", "is the conflation", "not something fak", "does NOT control",
	"does not control", "is NOT that bug", "is not that bug", "reading the crater",
	"reading a low", "unless", "provider-side", "only bail_reason", "the ONLY fak-fault",
}

// cacheHeadlineClaimPhrases catch the short, easy-to-overread cache claims that
// docs and CLAIMS.md must not publish without plane/provenance. They deliberately
// do not match every "cache hit" mention; the gate is for headline-like claims
// such as "99% cache-hit" and "cache win".
var cacheHeadlineClaimPhrases = []*regexp.Regexp{
	regexp.MustCompile(`(?i)\b~?\d{1,3}(?:\.\d+)?%\s+(?:\w+\s+){0,2}cache[- ]hit\b`),
	regexp.MustCompile(`(?i)\bcache[- ]hit\s+(?:0?\.\d+|\d{1,3}%)`),
	regexp.MustCompile(`(?i)\bcache\s+win(?:s)?\b`),
}

// cacheHeadlineProvenanceQualifiers name whether fak observed, witnessed, simulated, or
// forecast a terse cache claim. They are necessary but not sufficient: the same line must
// also name an owner/plane so "OBSERVED cache win" cannot hide whose cache did the work.
var cacheHeadlineProvenanceQualifiers = []string{
	"OBSERVED", "WITNESSED", "SIMULATED", "FORECAST", "modeled", "modelled",
	"provenance", "claims",
}

// cacheHeadlineOwnerQualifiers name the owner/plane of a terse cache claim. This is the
// item #1491/#Top-50 rule: a cache headline that does not say provider/fak/kernel/etc.
// lets the provider prompt-cache masquerade as fak-authored value.
var cacheHeadlineOwnerQualifiers = []string{
	"provider", "provider-cache", "provider cache", "cache_read", "cache_creation",
	"fak", "kernel", "KV", "context", "ctxplan", "resident", "external-engine", "SGLang",
	"compaction", "vDSO", "cost/latency", "rebate", "plane",
}

// cacheDollarPhrases catch a fak cache/compaction saving expressed in DOLLARS -- a "$" figure
// (literal like $0.42 or a format verb like $%.2f / $%d) or an explicit USD/dollars amount --
// as opposed to a raw token-equivalent count. A dollar figure is where the 0.1x-vs-1.0x
// valuation choice (#2794/#2798) becomes real money, so it is the figure that must name its
// basis. Deliberately narrow: a bare "$%s" env reference matches no number verb, and a plain
// token-equivalent count carries no "$" at all, so neither trips this.
var cacheDollarPhrases = []*regexp.Regexp{
	regexp.MustCompile(`(?i)\$\s?(?:\d|%[#+\-0-9.* ]*[dfgv])`),
	regexp.MustCompile(`(?i)\b\d+(?:\.\d+)?\s*(?:usd|us dollars|dollars)\b`),
}

// cacheSavingsContext marks a string as being about a cache/compaction SAVING, so a "$" in it
// is a cache-value dollar and not an unrelated amount (a budget envelope, a handoff env-var).
// Always AND-ed with a dollar figure, so breadth here is safe: any dollar-denominated saving
// SHOULD name its basis.
var cacheSavingsContext = []string{
	"cache", "compaction", "shed", "saving", "saved", "fak_share", "fak share",
}

// valuationBasisQualifiers name the basis a shed/compaction token's value was priced on -- the
// B3 enum from #2796 and its human phrasings (the multipliers, the marginal). A cache-value
// DOLLAR that names none of these hides whether it booked the shed token at 1.0x full-input or
// 0.1x cache-read marginal, which is exactly the ~7.7x warm overvaluation #2794/#2798 exist to
// kill. Owner alone (kpiCacheHeadlineProvenance) does not suffice: "fak compaction saved $0.42"
// names the owner yet still conceals the basis.
var valuationBasisQualifiers = []string{
	"valuation_basis", "valuation basis", "basis=",
	"FULL_INPUT", "full-input", "full input",
	"CACHE_READ_MARGINAL", "cache-read marginal", "cache read marginal", "cache-read-marginal",
	"BLENDED_MARGINAL", "blended-marginal", "blended marginal",
	"OBSERVED_NET", "observed-net", "observed net",
	"1.0x", "0.1x", "0.9x", "CacheReadMultiplier", "cache-read multiplier", "cache read multiplier",
}

// faultSignalNamed matches prose that names a single fak-fault signal (the "only X>0 is our
// bug" pattern), ported from the Python re.search with re.I.
var faultSignalNamed = regexp.MustCompile(`(?i)only\b.{0,40}\bis\s+(?:fak's|the\s+\w+\s+)?bug`)

// nonExternalUpstreamPhrases identify fak's own local-router or adjudication states that
// mention "upstream" without reporting an external provider value.
var nonExternalUpstreamPhrases = []string{
	"local-router upstream",
	"routed chat upstream",
	"upstream adjudication",
	"codex upstream auth",
	"upstream announced tool calls",
}

func isExternalValueString(s string) bool {
	if !scorecard.HasAny(s, externalValueTokens) {
		return false
	}
	if scorecard.HasAny(s, nonExternalUpstreamPhrases) &&
		!scorecard.HasAny(s, []string{
			"cache_read_input_tokens", "cache_creation_input_tokens",
			"provider cache", "remote prompt cache", "provider-reported",
			"provider billed", "what the provider billed",
		}) {
		return false
	}
	return true
}

// help/summary extraction regexes, ported from extract_help_strings. The Go string-literal
// backslashes mirror the Python raw strings; ([^"\\]|\\.)* captures a Go double-quoted string
// body with escapes.
var (
	reWriteHelp = regexp.MustCompile(`write(?:HelpType|Counter)\(\s*[^,]+,\s*"[^"]*",\s*"((?:[^"\\]|\\.)*)"`)
	reFprintf   = regexp.MustCompile(`Fprintf\(\s*&?\w+\s*,\s*"((?:[^"\\]|\\.)*)"`)
	reGuardRow  = regexp.MustCompile(`guardRow\(\s*"(?:[^"\\]|\\.)*"\s*,\s*(?:fmt\.Sprintf\(\s*)?"((?:[^"\\]|\\.)*)"`)
	reGuardNote = regexp.MustCompile(`guardNote\(\s*(?:fmt\.Sprintf\(\s*)?"((?:[^"\\]|\\.)*)"`)
)

// ExtractHelpStrings pulls the operator-facing fact-strings out of a reporting source file:
// the help arguments of writeHelpType/writeCounter, the format strings of exit-summary
// Fprintf calls, and guardRow/guardNote exit-summary builders.
func ExtractHelpStrings(text string) []string {
	var out []string
	for _, m := range reWriteHelp.FindAllStringSubmatch(text, -1) {
		out = append(out, unescape(m[1]))
	}
	for _, m := range reFprintf.FindAllStringSubmatch(text, -1) {
		s := unescape(m[1])
		low := strings.ToLower(s)
		if strings.Contains(s, "fak guard:") || strings.Contains(low, "compaction") || strings.Contains(low, "cache") {
			out = append(out, s)
		}
	}
	for _, m := range reGuardRow.FindAllStringSubmatch(text, -1) {
		out = append(out, unescape(m[1]))
	}
	for _, m := range reGuardNote.FindAllStringSubmatch(text, -1) {
		out = append(out, unescape(m[1]))
	}
	return out
}

type cacheHeadlineLine struct {
	Line int
	Text string
}

func extractCacheHeadlineLines(text string) []cacheHeadlineLine {
	var out []cacheHeadlineLine
	inFence := false
	for i, raw := range strings.Split(text, "\n") {
		line := strings.TrimSpace(raw)
		if strings.HasPrefix(line, "```") || strings.HasPrefix(line, "~~~") {
			inFence = !inFence
			continue
		}
		if inFence || line == "" {
			continue
		}
		if cacheHeadlineClaim(line) {
			out = append(out, cacheHeadlineLine{Line: i + 1, Text: line})
		}
	}
	return out
}

func unescape(s string) string {
	s = strings.ReplaceAll(s, `\"`, `"`)
	s = strings.ReplaceAll(s, `\n`, " ")
	s = strings.ReplaceAll(s, `\t`, " ")
	return s
}

// kpiProvenanceLabeled (HARD): every help/summary string reporting an EXTERNAL value must
// carry an OBSERVED-side qualifier so a reader knows fak is relaying, not asserting, it.
// Fails closed on 0/0 (ZERO_SURFACE_EXAMINED) so stale surface lists cannot score 100.
func kpiProvenanceLabeled(surfaces map[string][]string) scorecard.KPI {
	var defects []string
	totalExternal := 0
	for _, path := range sortedKeys(surfaces) {
		sid := lastSegment(path)
		for _, s := range surfaces[path] {
			if isExternalValueString(s) {
				totalExternal++
				if !scorecard.HasAny(s, observedQualifiers) {
					defects = append(defects, sid+": external value reported without an OBSERVED/provider-relayed qualifier: \""+scorecard.Clip(s, 90)+"\"")
				}
			}
		}
	}
	if totalExternal == 0 {
		defects = append(defects, "ZERO_SURFACE_EXAMINED: 0 external-value reporting strings found across reporting surfaces (0/0 vacuous pass refused)")
		return scorecard.KPI{
			Key: "provenance_labeled", Group: "honesty", Score: 0.0,
			Detail:  detailCounts(0, 0, "external-value strings carry a provenance label"),
			Defects: defects,
		}
	}
	score := 100.0
	if len(defects) > 0 {
		score = 100.0 * (1 - float64(len(defects))/float64(totalExternal))
		if score < 0 {
			score = 0
		}
	}
	return scorecard.KPI{
		Key: "provenance_labeled", Group: "honesty", Score: score,
		Detail:  detailCounts(totalExternal-len(defects), totalExternal, "external-value strings carry a provenance label"),
		Defects: defects,
	}
}

// kpiNoFalseAttribution (HARD): no help/summary prose may blame a fak ACTION for a bad
// OBSERVED value unless a co-located marker disambiguates it.
func kpiNoFalseAttribution(surfaces map[string][]string) scorecard.KPI {
	var defects []string
	for _, path := range sortedKeys(surfaces) {
		sid := lastSegment(path)
		for _, s := range surfaces[path] {
			for _, pat := range attributionPhrases {
				if pat.MatchString(s) {
					if !scorecard.HasAny(s, disambiguationMarkers) {
						defects = append(defects, sid+": attributes an observed miss to a fak action with no disambiguation: \""+scorecard.Clip(s, 90)+"\"")
					}
					break
				}
			}
		}
	}
	score := 100.0
	detail := "no observed-miss-blamed-on-fak prose"
	if len(defects) > 0 {
		score = 0.0
		detail = scorecard.CountNoun(len(defects), "false-attribution string")
	}
	return scorecard.KPI{
		Key: "no_false_attribution", Group: "honesty", Score: score,
		Detail: detail, Defects: defects,
	}
}

// kpiFaultSignalIsolated (SOFT): a metric family mixing witnessed + observed values should
// name exactly one fault signal the help points at (the "only X>0 is our bug" pattern), so a
// reader knows which single signal means the fault is genuinely fak's.
func kpiFaultSignalIsolated(surfaces map[string][]string) scorecard.KPI {
	var soft []string
	for _, path := range sortedKeys(surfaces) {
		sid := lastSegment(path)
		blob := strings.Join(surfaces[path], " ")
		hasObserved := scorecard.HasAny(blob, externalValueTokens)
		hasWitnessed := scorecard.HasAny(blob, witnessedQualifiers)
		if hasObserved && hasWitnessed {
			low := strings.ToLower(blob)
			namesFault := faultSignalNamed.MatchString(blob) ||
				strings.Contains(low, "fak-fault") || strings.Contains(low, "prefix_mismatch")
			if !namesFault {
				soft = append(soft, sid+": mixes WITNESSED + OBSERVED values but names no single fak-fault signal -- a reader can't tell which signal means our bug")
			}
		}
	}
	score := 100.0
	detail := "fault signal isolated where families mix provenance"
	if len(soft) > 0 {
		// No "(s)" suffix here -- the Python detail was a bare count + phrase
		// (conflation_scorecard.py:204), unlike the false-attribution detail which had "(s)".
		detail = fmt.Sprintf("%d mixed family without an isolated fault signal", len(soft))
		score = 70.0
	}
	return scorecard.KPI{
		Key: "fault_signal_isolated", Group: "honesty", Score: score,
		Detail: detail, Soft: soft,
	}
}

// kpiCacheHeadlineProvenance (HARD): docs and CLAIMS.md may use compact cache
// headlines only when the same line names BOTH a provenance marker and an owner/plane.
// Bare "99% cache-hit", "cache win", or even "OBSERVED cache win" makes a provider
// rebate read like a fak-owned trust/value claim.
func kpiCacheHeadlineProvenance(surfaces map[string][]cacheHeadlineLine) scorecard.KPI {
	var defects []string
	total := 0
	for _, path := range sortedCacheSurfaceKeys(surfaces) {
		for _, line := range surfaces[path] {
			total++
			hasProvenance := scorecard.HasAny(line.Text, cacheHeadlineProvenanceQualifiers)
			hasOwner := scorecard.HasAny(line.Text, cacheHeadlineOwnerQualifiers)
			if !hasProvenance || !hasOwner {
				defects = append(defects, fmt.Sprintf("%s:%d cache headline omits owner/plane/provenance: %q",
					filepath.ToSlash(path), line.Line, scorecard.Clip(line.Text, 90)))
			}
		}
	}
	if len(surfaces) == 0 {
		defects = append(defects, "ZERO_SURFACE_EXAMINED: 0 cache-headline doc surfaces scanned (0/0 vacuous pass refused)")
		return scorecard.KPI{
			Key: "cache_headline_provenance", Group: "honesty", Score: 0.0,
			Detail:  detailCounts(0, 0, "cache headline claims carry owner/plane/provenance"),
			Defects: defects,
		}
	}
	score := 100.0
	if len(defects) > 0 {
		denom := total
		if denom < 1 {
			denom = 1
		}
		score = 100.0 * (1 - float64(len(defects))/float64(denom))
		if score < 0 {
			score = 0
		}
	}
	return scorecard.KPI{
		Key: "cache_headline_provenance", Group: "honesty", Score: score,
		Detail:  detailCounts(total-len(defects), total, "cache headline claims carry owner/plane/provenance"),
		Defects: defects,
	}
}

// isCacheDollarClaim reports whether s emits a fak cache/compaction saving in DOLLARS (a "$" or
// USD amount in cache-savings context), as opposed to a raw token-equivalent count or an
// unrelated dollar (a budget envelope, an env-var reference). Only a dollar figure carries the
// 0.1x-vs-1.0x valuation stakes, so only it is held to the basis contract.
func isCacheDollarClaim(s string) bool {
	if !scorecard.HasAny(s, cacheSavingsContext) {
		return false
	}
	for _, re := range cacheDollarPhrases {
		if re.MatchString(s) {
			return true
		}
	}
	return false
}

// kpiValuationBasisLabeled (HARD): every reporting string that emits a fak cache/compaction
// value in DOLLARS must name the valuation basis it priced the shed token on (B3, #2796). A
// cache dollar with no basis hides whether it booked the token at 1.0x full-input or 0.1x
// cache-read marginal -- the 0.1x-vs-1.0x conflation #2794/#2798 exist to kill. This is basis
// honesty, distinct from the owner honesty kpiCacheHeadlineProvenance already enforces.
func kpiValuationBasisLabeled(surfaces map[string][]string) scorecard.KPI {
	var defects []string
	total := 0
	totalStrings := 0
	for _, path := range sortedKeys(surfaces) {
		sid := lastSegment(path)
		for _, s := range surfaces[path] {
			totalStrings++
			if !isCacheDollarClaim(s) {
				continue
			}
			total++
			if !scorecard.HasAny(s, valuationBasisQualifiers) {
				defects = append(defects, sid+": cache-value dollar emitted with no valuation_basis (1.0x full-input vs 0.1x cache-read marginal): \""+scorecard.Clip(s, 90)+"\"")
			}
		}
	}
	if len(surfaces) == 0 || totalStrings == 0 {
		defects = append(defects, "ZERO_SURFACE_EXAMINED: 0 reporting strings extracted across surfaces for valuation-basis audit (0/0 vacuous pass refused)")
		return scorecard.KPI{
			Key: "valuation_basis_labeled", Group: "honesty", Score: 0.0,
			Detail:  detailCounts(0, 0, "cache-value dollars name their valuation basis"),
			Defects: defects,
		}
	}
	score := 100.0
	if len(defects) > 0 {
		denom := total
		if denom < 1 {
			denom = 1
		}
		score = 100.0 * (1 - float64(len(defects))/float64(denom))
		if score < 0 {
			score = 0
		}
	}
	return scorecard.KPI{
		Key: "valuation_basis_labeled", Group: "honesty", Score: score,
		Detail:  detailCounts(total-len(defects), total, "cache-value dollars name their valuation basis"),
		Defects: defects,
	}
}

func cacheHeadlineClaim(line string) bool {
	for _, re := range cacheHeadlineClaimPhrases {
		if re.MatchString(line) {
			return true
		}
	}
	return false
}

// Build reads the reporting surfaces, runs the conflation KPIs, and folds them into the
// control-pane payload via the shared kernel. root is the repo root.
func Build(root string) scorecard.Payload {
	discovered := discoverReportingSurfaces(root)
	surfaces := map[string][]string{}
	externalSeen := 0
	for _, rel := range discovered {
		text := scorecard.SafeRead(filepath.Join(root, filepath.FromSlash(rel)))
		strs := ExtractHelpStrings(text)
		surfaces[rel] = strs
		for _, s := range strs {
			if isExternalValueString(s) {
				externalSeen++
			}
		}
	}
	cacheDollarSeen := 0
	for _, rel := range discovered {
		for _, s := range surfaces[rel] {
			if isCacheDollarClaim(s) {
				cacheDollarSeen++
			}
		}
	}
	cacheSurfaces := cacheHeadlineSurfaces(root)
	cacheClaimsSeen := 0
	for _, lines := range cacheSurfaces {
		cacheClaimsSeen += len(lines)
	}
	kpis := []scorecard.KPI{
		kpiProvenanceLabeled(surfaces),
		kpiNoFalseAttribution(surfaces),
		kpiFaultSignalIsolated(surfaces),
		kpiValuationBasisLabeled(surfaces),
		kpiCacheHeadlineProvenance(cacheSurfaces),
	}
	debt := 0
	for _, k := range kpis {
		debt += len(k.Defects)
	}
	finding := "every reported fact labels its provenance and blames no provider-side miss on fak"
	next := "hold -- re-run after a new reporting surface lands"
	if debt > 0 {
		finding = scorecard.CountNoun(debt, "conflation defect") + ": a reported value is unlabeled, a cache dollar names no valuation basis, or a provider miss is attributed to a fak action"
		next = "fix " + worstKPI(kpis) + ": label external values OBSERVED / name the cache-dollar valuation basis / correct the attribution"
	}
	p := scorecard.Fold(Schema, kpis, DebtKey, nil, scorecard.Messages{
		Grade:           scorecard.GradeStrict,
		Finding:         finding,
		FindingClean:    finding,
		NextAction:      next,
		NextActionClean: next,
		ExtraCorpus: map[string]any{
			"surfaces":                   len(discovered),
			"external_values_seen":       externalSeen,
			"cache_headline_claims_seen": cacheClaimsSeen,
			"cache_dollar_claims_seen":   cacheDollarSeen,
		},
	})
	p.Workspace = root
	return p
}

func cacheHeadlineSurfaces(root string) map[string][]cacheHeadlineLine {
	out := map[string][]cacheHeadlineLine{}
	for _, rel := range CacheHeadlineRoots {
		full := filepath.Join(root, filepath.FromSlash(rel))
		info, err := os.Stat(full)
		if err != nil {
			continue
		}
		if !info.IsDir() {
			if strings.EqualFold(filepath.Ext(rel), ".md") {
				out[filepath.FromSlash(rel)] = extractCacheHeadlineLines(scorecard.SafeRead(full))
			}
			continue
		}
		_ = filepath.WalkDir(full, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.EqualFold(filepath.Ext(path), ".md") {
				return nil
			}
			relPath, err := filepath.Rel(root, path)
			if err != nil {
				relPath = path
			}
			out[relPath] = extractCacheHeadlineLines(scorecard.SafeRead(path))
			return nil
		})
	}
	return out
}

// --- small local helpers (string shaping unique to this card's prose) --------------------

func sortedKeys(m map[string][]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	// ReportingSurfaces order is the natural one; preserve it rather than alphabetizing so the
	// defect order matches the Python dict-insertion iteration.
	ordered := make([]string, 0, len(keys))
	seen := map[string]bool{}
	for _, rel := range ReportingSurfaces {
		if _, ok := m[rel]; ok {
			ordered = append(ordered, rel)
			seen[rel] = true
		}
	}
	restStart := len(ordered)
	for _, k := range keys {
		if !seen[k] {
			ordered = append(ordered, k)
		}
	}
	sort.Strings(ordered[restStart:])
	return ordered
}

func sortedCacheSurfaceKeys(m map[string][]cacheHeadlineLine) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	ordered := make([]string, 0, len(keys))
	seen := map[string]bool{}
	for _, root := range CacheHeadlineRoots {
		rel := filepath.FromSlash(root)
		if _, ok := m[rel]; ok {
			ordered = append(ordered, rel)
			seen[rel] = true
		}
	}
	restStart := len(ordered)
	for _, k := range keys {
		if !seen[k] {
			ordered = append(ordered, k)
		}
	}
	sort.Strings(ordered[restStart:])
	return ordered
}

func lastSegment(path string) string {
	if i := strings.LastIndexAny(path, "/\\"); i >= 0 {
		return path[i+1:]
	}
	return path
}

func detailCounts(have, total int, suffix string) string {
	return fmt.Sprintf("%d/%d %s", have, total, suffix)
}

// plural renders "N noun" with a trailing "(s)" when N != 1, matching the Python f-strings
// that wrote "{n} conflation defect(s)".

func worstKPI(kpis []scorecard.KPI) string {
	worst := kpis[0]
	for _, k := range kpis[1:] {
		if len(k.Defects) > len(worst.Defects) {
			worst = k
		}
	}
	return worst.Key
}
