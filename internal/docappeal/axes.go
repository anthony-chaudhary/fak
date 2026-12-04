package docappeal

import (
	"encoding/xml"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

const (
	SentLong            = 26
	SentOverlong        = 32
	SentRunonCommas     = 4
	ParaWallWords       = 80
	EmdashPer100WBudget = 0.35
	EmdashDefectCap     = 20
	NotXButYBudget      = 1
	BoldPer100WBudget   = 1.0
	BoldDefectCap       = 24
	LeadWindowLines     = 12
	DefMaxWords         = 20
	FirstActionMaxLine  = 18
	LeadDenseHard       = 180
	LeadDenseStep       = 100
	LeadDenseCap        = 3
	AnchorMaxContent    = 12
	FleschFloor         = 40.0
)

var AxisOrder = []string{"clarity", "priority", "voice", "scannability", "organization"}

var AxisWeights = map[string]float64{
	"clarity":      0.22,
	"priority":     0.24,
	"voice":        0.22,
	"scannability": 0.18,
	"organization": 0.14,
}

var clichePhrases = []string{
	"delve", "leverage", "seamless", "seamlessly", "robust", "game-changer",
	"game changer", "cutting-edge", "cutting edge", "state-of-the-art solution",
	"unlock the power", "harness the power", "in today's", "fast-paced",
	"ever-evolving", "ever-changing", "landscape of", "in the realm of",
	"tapestry", "testament to", "at the end of the day", "needless to say",
	"it's worth noting", "it is worth noting", "boasts", "plethora", "myriad",
	"dive into", "deep dive", "supercharge", "effortless", "effortlessly",
	"elevate your", "best-in-class", "world-class", "revolutionary", "paradigm shift",
	"synergy", "synergies", "holistic", "bespoke", "turnkey", "first-class citizen",
	"look no further", "rest assured", "without further ado",
}

var llmScaffoldPhrases = []string{
	"here's the thing", "here's the kicker", "the key insight", "the key takeaway",
	"the takeaway is", "at its core", "at the heart of", "make no mistake",
	"let's be clear", "let's be honest", "the beauty of", "the magic of",
	"in a nutshell", "the bottom line", "when it comes to", "the reality is",
	"the truth is", "it's important to note", "it is important to note",
}

var internalJargonPhrases = []string{
	"honest fence", "honest fences", "honest reference", "honest answer",
	"honest test", "shown honestly", "single-stream fence", "evidence fence",
	"sota-relative fence", "hardware-witnessed", "witness-gated",
	"witnessed receipt", "witnessed claim",
}

var hedgeWords = []string{
	"arguably", "essentially", "fundamentally", "basically", "simply put",
	"in essence", "of course", "obviously", "clearly", "needless to say",
	"in order to", "due to the fact", "it should be noted",
}

type phraseMatcher struct {
	phrase string
	re     *regexp.Regexp
}

var (
	clicheMatchers   = buildBoundaryMatchers(clichePhrases)
	scaffoldMatchers = buildApostropheMatchers(llmScaffoldPhrases)
	jargonMatchers   = buildBoundaryMatchers(internalJargonPhrases)
	hedgeMatchers    = buildBoundaryMatchers(hedgeWords)

	rePassive    = regexp.MustCompile(`(?i)\b(is|are|was|were|be|been|being|get|gets|got)\s+(\w+(?:ed|en|wn|ne|de|t))\b`)
	reNotXY      = regexp.MustCompile(`(?i)\bnot\s+(?:just\s+|merely\s+|only\s+|simply\s+)?[^,.;:—]{2,45}?[,—]\s*(?:it'?s|its|but|rather|instead)\b`)
	reXNotY      = regexp.MustCompile(`(?i)[,—]\s+not\s+(?:just\s+|merely\s+|only\s+|simply\s+|a\s+|the\s+|because\s+)?[A-Za-z][^,.;:—]{1,40}`)
	reBoldStar   = regexp.MustCompile(`\*\*[^*\n]+\*\*`)
	reBoldUnder  = regexp.MustCompile(`__[^_\n]+__`)
	reCmd        = regexp.MustCompile(`^\s*(?:\$\s*)?(go|fak|curl|make|python|pip|brew|docker|git|sh|npm|cargo)\b`)
	reTry        = regexp.MustCompile(`(?i)\b(try (it|the)|run (it|the|your)|live demo|demos?|quickstart|colab|notebook)\b`)
	reDef        = regexp.MustCompile(`(?i)\b(is|are)\s+(a|an|the|not)\b|\b(lets you|puts |sits between|turns |gives you|treats )`)
	reTLDR       = regexp.MustCompile(`(?i)\bTL;?DR\b|\bin short\b|\bin one line\b|\bone-liner\b`)
	reYou        = regexp.MustCompile(`(?i)\byou(r|'ll|'re|'ve)?\b`)
	reNameCase   = regexp.MustCompile(`\b(fak|Fak|FAK)\b`)
	reNonAlpha   = regexp.MustCompile(`[^a-z]`)
	reVowelGroup = regexp.MustCompile(`[aeiouy]+`)
	reAlphaWord  = regexp.MustCompile(`[A-Za-z]+`)
)

func buildBoundaryMatchers(phrases []string) []phraseMatcher {
	out := make([]phraseMatcher, len(phrases))
	for i, p := range phrases {
		out[i] = phraseMatcher{
			phrase: p,
			re:     regexp.MustCompile(`(?i)\b` + regexp.QuoteMeta(p) + `\b`),
		}
	}
	return out
}

func buildApostropheMatchers(phrases []string) []phraseMatcher {
	out := make([]phraseMatcher, len(phrases))
	for i, p := range phrases {
		pat := strings.ReplaceAll(regexp.QuoteMeta(p), "'", "['’]")
		out[i] = phraseMatcher{
			phrase: p,
			re:     regexp.MustCompile(`(?i)` + pat),
		}
	}
	return out
}

type AxisResult struct {
	Axis    string
	Score   int
	Detail  string
	Defects []string
	Soft    []string
}

func axisClarity(doc *Doc) AxisResult {
	var defects, soft []string
	var overlong, runon, longish int
	for _, sent := range doc.Sentences {
		w := wordCount(sent)
		if w == 0 {
			continue
		}
		if w >= SentOverlong {
			overlong++
			defects = append(defects, fmt.Sprintf("overlong sentence (%d words): “%s”", w, snip(sent, 56)))
		} else if w >= SentLong {
			longish++
		}
		if commas := strings.Count(sent, ","); commas >= SentRunonCommas {
			runon++
			defects = append(defects, fmt.Sprintf("run-on (%d commas): “%s”", commas, snip(sent, 56)))
		}
	}
	n := len(doc.Sentences)
	if n < 1 {
		n = 1
	}
	pctLong := 100.0 * float64(overlong+longish) / float64(n)
	passives := len(rePassive.FindAllStringIndex(doc.ProseText, -1))
	passiveDensity := float64(passives) / float64(n)
	fl := flesch(doc.ProseText)

	score := 100.0
	score -= math.Min(44, float64(4*overlong))
	score -= math.Min(18, 2.5*float64(runon))
	if pctLong > 18 {
		score -= math.Min(20, (pctLong-18)*0.6)
	}
	if fl < FleschFloor {
		score -= math.Min(18, (FleschFloor-fl)*0.6)
		soft = append(soft, fmt.Sprintf("reading-ease %.0f below %.0f (dense for a cold read)", fl, FleschFloor))
	}
	if passiveDensity > 0.25 {
		score -= math.Min(12, (passiveDensity-0.25)*100*0.4)
		soft = append(soft, fmt.Sprintf("passive-voice density %.0f%% of sentences", passiveDensity*100))
	}

	detail := fmt.Sprintf("%d sentences · %d overlong · %d run-on · %.0f%% long · Flesch %.0f",
		len(doc.Sentences), overlong, runon, pctLong, fl)
	return AxisResult{
		Axis:    "clarity",
		Score:   clampScore(score),
		Detail:  detail,
		Defects: defects,
		Soft:    soft,
	}
}

func axisPriority(doc *Doc) AxisResult {
	var defects, soft []string
	score := 100.0

	leadLimit := LeadWindowLines
	if len(doc.Content) < leadLimit {
		leadLimit = len(doc.Content)
	}
	crispLine := 0
	for _, ln := range doc.Content[:leadLimit] {
		if ln.Kind != "prose" && ln.Kind != "list" && ln.Kind != "quote" {
			continue
		}
		txt := stripInline(ln.Raw)
		for _, sent := range splitSentences(txt) {
			if reDef.MatchString(sent) && wordCount(sent) <= DefMaxWords {
				crispLine = ln.Number
				break
			}
		}
		if crispLine != 0 {
			break
		}
	}
	if crispLine == 0 {
		defects = append(defects, fmt.Sprintf("buried lead: no crisp one-line definition (<= %d words) in the first %d content lines",
			DefMaxWords, LeadWindowLines))
		score -= 22
	}

	headLimit := 40
	if len(doc.Lines) < headLimit {
		headLimit = len(doc.Lines)
	}
	headParts := make([]string, headLimit)
	for i := 0; i < headLimit; i++ {
		headParts[i] = doc.Lines[i].Raw
	}
	hasTLDR := reTLDR.MatchString(strings.Join(headParts, "\n")) || earlyBlockquote(doc)
	if !hasTLDR {
		defects = append(defects, "no TL;DR / one-line summary block above the fold (a skimmer's lift)")
		score -= 12
	}

	firstAction, hasAction := firstActionContentIndex(doc)
	if !hasAction {
		soft = append(soft, "no paste-able command or 'try it' link found")
		score -= 8
	} else if firstAction > FirstActionMaxLine {
		defects = append(defects, fmt.Sprintf("first paste-able action is deep (content line %d > %d) — early adopters want to *do* something sooner",
			firstAction, FirstActionMaxLine))
		score -= 16
	}

	foldWords := wordsBeforeFirstBreak(doc)
	if foldWords > LeadDenseHard {
		over := foldWords - LeadDenseHard
		units := 1 + minInt(LeadDenseCap-1, over/LeadDenseStep)
		for i := 0; i < units; i++ {
			defects = append(defects, fmt.Sprintf("dense lead: %d prose words before the first section break (> %d) — front-load the value, push the framing down",
				foldWords, LeadDenseHard))
		}
		score -= math.Min(40, float64(16+9*(units-1)))
	} else if foldWords > 120 {
		soft = append(soft, fmt.Sprintf("%d-word lead before the first section break (dense opener)", foldWords))
		score -= 6
	}

	crispStr := "MISSING"
	if crispLine != 0 {
		crispStr = fmt.Sprintf("at line %d", crispLine)
	}
	tldrStr := "no"
	if hasTLDR {
		tldrStr = "yes"
	}
	actionStr := "none"
	if hasAction {
		actionStr = fmt.Sprintf("%d", firstAction)
	}
	detail := fmt.Sprintf("crisp-def %s · tldr %s · first-action %s · lead %dw",
		crispStr, tldrStr, actionStr, foldWords)
	return AxisResult{
		Axis:    "priority",
		Score:   clampScore(score),
		Detail:  detail,
		Defects: defects,
		Soft:    soft,
	}
}

func axisVoice(doc *Doc, workspace, targetRel string) AxisResult {
	var defects, soft []string
	low := strings.ToLower(doc.ProseText)

	var clicheHits, scaffoldHits, jargonHits []string
	for _, m := range clicheMatchers {
		for range m.re.FindAllStringIndex(low, -1) {
			clicheHits = append(clicheHits, m.phrase)
		}
	}
	for _, ph := range clicheHits {
		defects = append(defects, fmt.Sprintf("cliché / AI-tell phrase: “%s”", ph))
	}

	for _, m := range scaffoldMatchers {
		for range m.re.FindAllStringIndex(low, -1) {
			scaffoldHits = append(scaffoldHits, m.phrase)
		}
	}
	for _, ph := range scaffoldHits {
		defects = append(defects, fmt.Sprintf("LLM scaffolding phrase: “%s” (empty framing — cut or say it plainly)", ph))
	}

	for _, m := range jargonMatchers {
		for range m.re.FindAllStringIndex(low, -1) {
			jargonHits = append(jargonHits, m.phrase)
		}
	}
	for _, ph := range jargonHits {
		defects = append(defects, fmt.Sprintf("internal/AI-slop phrase: “%s”", ph))
	}

	altHits := 0
	graphicHits := 0
	seenSVGs := make(map[string]bool)
	for _, img := range doc.Images {
		for _, hit := range scanPhraseGroups(img.Alt) {
			altHits++
			defects = append(defects, fmt.Sprintf("image alt: %s “%s”", hit[0], hit[1]))
		}
		if workspace != "" {
			if svgPath := resolveSVGForImage(img.Src, workspace, targetRel); svgPath != "" && !seenSVGs[svgPath] {
				seenSVGs[svgPath] = true
				if svgText := extractSVGText(svgPath); svgText != "" {
					relSVG := svgPath
					if absWS, err := filepath.Abs(workspace); err == nil {
						if rel, err := filepath.Rel(absWS, svgPath); err == nil && !strings.HasPrefix(rel, "..") {
							relSVG = filepath.ToSlash(rel)
						}
					}
					for _, hit := range scanPhraseGroups(svgText) {
						graphicHits++
						defects = append(defects, fmt.Sprintf("graphic (%s): %s “%s”", relSVG, hit[0], hit[1]))
					}
				}
			}
		}
	}

	nDash := strings.Count(doc.ProseText, "—")
	budget := maxInt(2, int(float64(doc.ProseWords)*EmdashPer100WBudget/100.0))
	over := maxInt(0, nDash-budget)
	capped := minInt(EmdashDefectCap, over)
	for i := 0; i < capped; i++ {
		defects = append(defects, "em-dash past budget (reads machine-generated — vary the punctuation)")
	}
	if over > capped {
		soft = append(soft, fmt.Sprintf("%d further em-dashes past budget (capped at %d)", over-capped, EmdashDefectCap))
	}

	notxy := len(reNotXY.FindAllStringIndex(doc.ProseText, -1)) + len(reXNotY.FindAllStringIndex(doc.ProseText, -1))
	for i := 0; i < maxInt(0, notxy-NotXButYBudget); i++ {
		defects = append(defects, "over-leaned 'not X / X, not Y' contrast frame (vary the sentence shape)")
	}

	boldSpans := countBoldSpans(doc.Text)
	boldBudget := maxInt(6, int(float64(doc.ProseWords)*BoldPer100WBudget/100.0))
	boldOver := maxInt(0, boldSpans-boldBudget)
	boldDebt := minInt(BoldDefectCap, boldOver)
	for i := 0; i < boldDebt; i++ {
		defects = append(defects, fmt.Sprintf("bold-emphasis past budget (%d spans, budget %d) — a phrase bolded in nearly every line reads machine-generated; cut to the few that truly guide the eye",
			boldSpans, boldBudget))
	}
	if boldOver > boldDebt {
		soft = append(soft, fmt.Sprintf("%d further bold spans past budget (capped at %d)", boldOver-boldDebt, BoldDefectCap))
	}

	hedges := 0
	for _, m := range hedgeMatchers {
		hedges += len(m.re.FindAllStringIndex(low, -1))
	}
	if hedges > maxInt(2, doc.ProseWords/400) {
		soft = append(soft, fmt.Sprintf("%d hedging/filler phrases (trim for a confident voice)", hedges))
	}

	var lens []float64
	for _, s := range doc.Sentences {
		if w := wordCount(s); w > 0 {
			lens = append(lens, float64(w))
		}
	}
	if len(lens) >= 6 {
		if sd := pstdev(lens); sd < 5 {
			soft = append(soft, fmt.Sprintf("low sentence-length variety (σ=%.1f) — monotone rhythm", sd))
		}
	}

	if doc.ProseWords > 200 && !reYou.MatchString(low) {
		soft = append(soft, "never addresses the reader directly ('you') in a 200+ word doc")
	}

	score := 100.0
	score -= float64(2 * len(clicheHits))
	score -= float64(2 * len(scaffoldHits))
	score -= float64(2 * len(jargonHits))
	score -= float64(2 * altHits)
	score -= float64(2 * graphicHits)
	score -= 1.5 * float64(capped)
	score -= float64(4 * maxInt(0, notxy-NotXButYBudget))
	score -= 1.7 * float64(boldDebt)
	score -= float64(3 * len(soft))

	detail := fmt.Sprintf("%d cliché · %d scaffold · %d em-dashes (budget %d) · %d contrast-frame · %d bold (budget %d) · %d hedges",
		len(clicheHits), len(scaffoldHits), nDash, budget, notxy, boldSpans, boldBudget, hedges)
	if len(jargonHits) > 0 || altHits > 0 || graphicHits > 0 {
		detail += fmt.Sprintf(" · %d jargon · %d alt · %d graphic", len(jargonHits), altHits, graphicHits)
	}
	return AxisResult{
		Axis:    "voice",
		Score:   clampScore(score),
		Detail:  detail,
		Defects: defects,
		Soft:    soft,
	}
}

func axisScannability(doc *Doc) AxisResult {
	var defects, soft []string
	score := 100.0

	walls := 0
	for _, b := range doc.ProseBlocks {
		if doc.ListBlocks[b.StartLine] {
			continue
		}
		if w := wordCount(b.Text); w > ParaWallWords {
			walls++
			defects = append(defects, fmt.Sprintf("wall-of-text paragraph (line %d, %d words) — break it up", b.StartLine, w))
		}
	}
	score -= math.Min(54, float64(8*walls))

	nContent := len(doc.Content)
	nHead := len(doc.Headings)
	if nContent > 40 && nHead < maxInt(3, nContent/40) {
		soft = append(soft, fmt.Sprintf("sparse headings (%d for %d content lines) — hard to skim", nHead, nContent))
		score -= 10
	}

	hasTable := false
	hasList := false
	for _, ln := range doc.Lines {
		if ln.Kind == "table" {
			hasTable = true
		} else if ln.Kind == "list" {
			hasList = true
		}
	}
	if nContent > 40 && !(hasTable || hasList) {
		soft = append(soft, "no tables or lists — nothing for a skimmer to lift")
		score -= 8
	}

	variantSet := make(map[string]bool)
	for _, m := range reNameCase.FindAllString(doc.ProseText, -1) {
		variantSet[m] = true
	}
	if len(variantSet) > 1 {
		variants := make([]string, 0, len(variantSet))
		for k := range variantSet {
			variants = append(variants, k)
		}
		sort.Strings(variants)
		quoted := make([]string, len(variants))
		for i, v := range variants {
			quoted[i] = "'" + v + "'"
		}
		soft = append(soft, fmt.Sprintf("inconsistent product-name casing in prose: [%s]", strings.Join(quoted, ", ")))
		score -= 6
	}

	detail := fmt.Sprintf("%d wall(s) · %d headings / %d content lines · tables=%s lists=%s",
		walls, nHead, nContent, pyBool(hasTable), pyBool(hasList))
	return AxisResult{
		Axis:    "scannability",
		Score:   clampScore(score),
		Detail:  detail,
		Defects: defects,
		Soft:    soft,
	}
}

func axisOrganization(doc *Doc) AxisResult {
	var defects, soft []string
	score := 100.0

	var h1s []Heading
	var h2Lines []int
	for _, h := range doc.Headings {
		if h.Level == 1 {
			h1s = append(h1s, h)
		} else if h.Level == 2 {
			h2Lines = append(h2Lines, h.LineNo)
		}
	}
	if len(h1s) == 0 {
		defects = append(defects, "no H1 title (a '# Title' line)")
		score -= 25
	} else if len(h1s) > 1 {
		defects = append(defects, fmt.Sprintf("%d H1 titles (expected exactly one)", len(h1s)))
		score -= 12
	}

	skips := 0
	prev := 0
	for _, h := range doc.Headings {
		if prev != 0 && h.Level > prev+1 {
			skips++
			defects = append(defects, fmt.Sprintf("skipped heading level (H%d→H%d) at line %d: “%s”",
				prev, h.Level, h.LineNo, snip(h.Text, 40)))
		}
		prev = h.Level
	}
	score -= math.Min(24, float64(12*skips))

	if len(h2Lines) > 0 {
		minH2 := h2Lines[0]
		for _, ln := range h2Lines[1:] {
			if ln < minH2 {
				minH2 = ln
			}
		}
		beforeFirstH2 := 0
		for _, ln := range doc.Content {
			if ln.Number < minH2 {
				beforeFirstH2++
			}
		}
		if beforeFirstH2 > AnchorMaxContent {
			defects = append(defects, fmt.Sprintf("unanchored lead: %d content lines before the first H2 section anchor (> %d) — a skimmer's outline is blank until deep in; add an early anchor or lift a section up",
				beforeFirstH2, AnchorMaxContent))
			score -= 16
		}
	}

	counts := make(map[string]int)
	for _, h := range doc.Headings {
		counts[strings.ToLower(h.Text)]++
	}
	var dups []string
	for t, c := range counts {
		if c > 1 {
			dups = append(dups, t)
		}
	}
	sort.Strings(dups)
	if len(dups) > 0 {
		if len(dups) > 3 {
			dups = dups[:3]
		}
		quoted := make([]string, len(dups))
		for i, d := range dups {
			quoted[i] = "'" + d + "'"
		}
		soft = append(soft, fmt.Sprintf("duplicate heading text: [%s]", strings.Join(quoted, ", ")))
		score -= 5
	}

	dominance := sectionDominance(doc)
	if dominance > 0.45 {
		soft = append(soft, fmt.Sprintf("one section holds %.0f%% of the body (lopsided)", dominance*100))
		score -= 6
	}

	detail := fmt.Sprintf("%d H1 · %d headings · %d level-skip(s) · max-section %.0f%%",
		len(h1s), len(doc.Headings), skips, dominance*100)
	return AxisResult{
		Axis:    "organization",
		Score:   clampScore(score),
		Detail:  detail,
		Defects: defects,
		Soft:    soft,
	}
}

func earlyBlockquote(doc *Doc) bool {
	limit := 12
	if len(doc.Content) < limit {
		limit = len(doc.Content)
	}
	for _, ln := range doc.Content[:limit] {
		if ln.Kind == "quote" {
			return true
		}
	}
	return false
}

func firstActionContentIndex(doc *Doc) (int, bool) {
	firstCmd := 0
	for _, ln := range doc.Lines {
		if ln.Kind == "code" && reCmd.MatchString(ln.Raw) {
			if firstCmd == 0 || ln.Number < firstCmd {
				firstCmd = ln.Number
			}
		}
	}
	for idx, ln := range doc.Content {
		if reTry.MatchString(ln.Raw) && reLink.MatchString(ln.Raw) {
			return idx + 1, true
		}
	}
	if firstCmd != 0 {
		before := 0
		for _, ln := range doc.Content {
			if ln.Number < firstCmd {
				before++
			}
		}
		return before + 1, true
	}
	return 0, false
}

func wordsBeforeFirstBreak(doc *Doc) int {
	seenH1 := false
	total := 0
	for _, ln := range doc.Lines {
		if ln.Kind == "heading" {
			fields := strings.SplitN(strings.TrimSpace(ln.Raw), " ", 2)
			level := len(fields[0])
			if level == 1 && !seenH1 {
				seenH1 = true
				continue
			}
			if seenH1 {
				break
			}
		}
		if seenH1 && (ln.Kind == "prose" || ln.Kind == "list" || ln.Kind == "quote") {
			total += wordCount(stripInline(ln.Raw))
		}
	}
	return total
}

func sectionDominance(doc *Doc) float64 {
	if len(doc.Headings) == 0 {
		return 0.0
	}
	var hLines []int
	for _, h := range doc.Headings {
		if h.Level >= 2 {
			hLines = append(hLines, h.LineNo)
		}
	}
	if len(hLines) == 0 {
		return 0.0
	}
	sort.Ints(hLines)
	sizes := make(map[int]int, len(hLines))
	for _, b := range doc.ProseBlocks {
		owner := 0
		found := false
		for _, hln := range hLines {
			if hln < b.StartLine {
				owner = hln
				found = true
			} else {
				break
			}
		}
		if found {
			sizes[owner] += wordCount(b.Text)
		}
	}
	total := 0
	maxSize := 0
	for _, sz := range sizes {
		total += sz
		if sz > maxSize {
			maxSize = sz
		}
	}
	if total == 0 {
		return 0.0
	}
	return float64(maxSize) / float64(total)
}

func scanPhraseGroups(text string) [][2]string {
	low := strings.ToLower(text)
	var hits [][2]string
	for _, m := range clicheMatchers {
		for range m.re.FindAllStringIndex(low, -1) {
			hits = append(hits, [2]string{"cliché", m.phrase})
		}
	}
	for _, m := range scaffoldMatchers {
		for range m.re.FindAllStringIndex(low, -1) {
			hits = append(hits, [2]string{"scaffolding", m.phrase})
		}
	}
	for _, m := range jargonMatchers {
		for range m.re.FindAllStringIndex(low, -1) {
			hits = append(hits, [2]string{"internal/AI-slop", m.phrase})
		}
	}
	return hits
}

func resolveSVGForImage(srcPath, workspace, targetRel string) string {
	low := strings.ToLower(srcPath)
	if strings.HasPrefix(low, "http://") || strings.HasPrefix(low, "https://") || strings.HasPrefix(low, "data:") {
		return ""
	}
	clean := strings.SplitN(srcPath, "#", 2)[0]
	clean = strings.TrimSpace(strings.SplitN(clean, "?", 2)[0])
	if clean == "" {
		return ""
	}
	docDir := workspace
	if targetRel != "" {
		docDir = filepath.Dir(filepath.Join(workspace, targetRel))
	}
	cand := filepath.Join(docDir, clean)
	if _, err := os.Stat(cand); err != nil {
		cand = filepath.Join(workspace, clean)
	}
	absCand, err := filepath.Abs(cand)
	if err != nil {
		return ""
	}
	ext := strings.ToLower(filepath.Ext(absCand))
	if ext == ".svg" {
		if info, err := os.Stat(absCand); err == nil && !info.IsDir() {
			return absCand
		}
	}
	if ext == ".png" {
		sib := strings.TrimSuffix(absCand, filepath.Ext(absCand)) + ".svg"
		if info, err := os.Stat(sib); err == nil && !info.IsDir() {
			return sib
		}
	}
	return ""
}

func extractSVGText(svgPath string) string {
	f, err := os.Open(svgPath)
	if err != nil {
		return ""
	}
	defer f.Close()
	dec := xml.NewDecoder(f)
	var parts []string
	var stack []string
	var buf strings.Builder
	for {
		tok, err := dec.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			return ""
		}
		switch t := tok.(type) {
		case xml.StartElement:
			name := strings.ToLower(t.Name.Local)
			if len(stack) == 0 && (name == "title" || name == "desc" || name == "text") {
				buf.Reset()
				stack = append(stack, name)
			} else if len(stack) > 0 {
				stack = append(stack, name)
			}
		case xml.CharData:
			if len(stack) > 0 {
				buf.Write(t)
			}
		case xml.EndElement:
			if len(stack) > 0 {
				stack = stack[:len(stack)-1]
				if len(stack) == 0 {
					if txt := strings.Join(strings.Fields(buf.String()), " "); txt != "" {
						parts = append(parts, txt)
					}
				}
			}
		}
	}
	return strings.Join(parts, " ")
}

func countBoldSpans(text string) int {
	count := len(reBoldStar.FindAllStringIndex(text, -1))
	for _, loc := range reBoldUnder.FindAllStringIndex(text, -1) {
		if loc[0] > 0 && text[loc[0]-1] == '_' {
			continue
		}
		if loc[1] < len(text) && text[loc[1]] == '_' {
			continue
		}
		count++
	}
	return count
}

func syllables(word string) int {
	w := reNonAlpha.ReplaceAllString(strings.ToLower(word), "")
	if w == "" {
		return 0
	}
	n := len(reVowelGroup.FindAllStringIndex(w, -1))
	if strings.HasSuffix(w, "e") && n > 1 {
		n--
	}
	if n < 1 {
		return 1
	}
	return n
}

func flesch(text string) float64 {
	sents := splitSentences(text)
	words := reAlphaWord.FindAllString(text, -1)
	if len(sents) == 0 || len(words) == 0 {
		return 100.0
	}
	syll := 0
	for _, w := range words {
		syll += syllables(w)
	}
	wps := float64(len(words)) / float64(len(sents))
	spw := float64(syll) / float64(len(words))
	return 206.835 - 1.015*wps - 84.6*spw
}

func pstdev(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	sum := 0.0
	for _, v := range vals {
		sum += v
	}
	mean := sum / float64(len(vals))
	var sq float64
	for _, v := range vals {
		d := v - mean
		sq += d * d
	}
	return math.Sqrt(sq / float64(len(vals)))
}

func clampScore(score float64) int {
	r := math.RoundToEven(score)
	if r < 0 {
		return 0
	}
	if r > 100 {
		return 100
	}
	return int(r)
}

func snip(s string, n int) string {
	s = strings.TrimSpace(s)
	runes := []rune(s)
	if len(runes) <= n {
		return s
	}
	return strings.TrimRight(string(runes[:n-1]), " \t\n\r") + "…"
}

func pyBool(b bool) string {
	if b {
		return "True"
	}
	return "False"
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
