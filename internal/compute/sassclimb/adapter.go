package sassclimb

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/sassaudit"
	"github.com/anthony-chaudhary/fak/internal/compute/sasscorpus"
	"github.com/anthony-chaudhary/fak/internal/compute/sassmodel"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
)

const (
	DefaultArch        = "sm_120"
	defaultBaseGain    = 0.10
	maxEmpiricalGain   = 5.0
	antiPatternPenalty = 0.50
	mitigationBoost    = 0.40
	preferredBoost     = 0.25
	maxPreferredBoost  = 1.00
)

var (
	ErrNilCorpus = errors.New("sassclimb: nil sasscorpus")

	_ climb.PriorScorer = (*Adapter)(nil)
	_ climb.StaticGate  = (*Adapter)(nil)
)

type Adapter struct {
	corpus *sasscorpus.Corpus
	arch   string
}

func NewAdapter(corpus *sasscorpus.Corpus, arch string) (*Adapter, error) {
	if corpus == nil {
		return nil, ErrNilCorpus
	}
	normArch := strings.TrimSpace(arch)
	if normArch == "" {
		normArch = DefaultArch
	}
	return &Adapter{
		corpus: corpus,
		arch:   normArch,
	}, nil
}

func NewEmbeddedAdapter(arch string) (*Adapter, error) {
	corpus, err := sasscorpus.LoadEmbedded()
	if err != nil {
		return nil, fmt.Errorf("sassclimb: load embedded corpus: %w", err)
	}
	return NewAdapter(corpus, arch)
}

func (a *Adapter) Score(ctx context.Context, cand climb.PriorCandidate) (climb.PriorScore, error) {
	if err := ctx.Err(); err != nil {
		return climb.PriorScore{}, err
	}
	arch := strings.TrimSpace(cand.Arch)
	if arch == "" {
		arch = a.arch
	}
	cost := cand.Cost
	if cost <= 0 || math.IsNaN(cost) || math.IsInf(cost, 0) {
		cost = 1.0
	}

	rootCausePipe := ""
	modelBonus := 0.0
	if kn := strings.TrimSpace(cand.KernelName); kn != "" {
		if pred, err := sassmodel.PredictFromCorpusKernel(a.corpus, kn, arch); err == nil {
			rootCausePipe = predictionPipe(pred)
			if pred.I2FU64Penalty != nil && pred.I2FU64Penalty.PredictedSpeedup > 1.0 {
				modelBonus = math.Min(pred.I2FU64Penalty.PredictedSpeedup-1.0, maxEmpiricalGain) * 0.25
			}
		}
	}
	if rootCausePipe == "" && strings.TrimSpace(cand.Disasm) != "" {
		if prof, err := sassmodel.ArchProfileFromCorpus(a.corpus, arch); err == nil {
			if pred, err := sassmodel.PredictSASS(prof, cand.Disasm); err == nil {
				rootCausePipe = predictionPipe(pred)
			}
		}
	}

	candText := buildCandidateText(cand)
	candTextLower := strings.ToLower(candText)
	disasmUpper := strings.ToUpper(cand.Disasm)
	candTextUpper := strings.ToUpper(candText)
	hasMitigation := hasMitigationVerb(candTextLower)

	var matchedPairs []string
	seenPairs := make(map[string]bool)
	bestClimbGain := 0.0
	extraClimbGain := 0.0
	for _, cl := range a.corpus.Climbs {
		weight := matchClimbPair(cl, cand, candTextLower, candTextUpper, rootCausePipe)
		if weight <= 0 {
			continue
		}
		if !seenPairs[cl.ID] {
			seenPairs[cl.ID] = true
			matchedPairs = append(matchedPairs, cl.ID)
		}
		if rootCausePipe == "" && cl.RootCausePipe != "" && weight >= 1.0 {
			rootCausePipe = cl.RootCausePipe
		}
		gain := parseEmpiricalGain(cl) * weight
		if gain > bestClimbGain {
			if bestClimbGain > 0 {
				extraClimbGain += bestClimbGain * 0.1
			}
			bestClimbGain = gain
		} else {
			extraClimbGain += gain * 0.1
		}
	}
	if extraClimbGain > 1.0 {
		extraClimbGain = 1.0
	}

	var matchedAnti []string
	seenAnti := make(map[string]bool)
	loweringDelta := 0.0
	totalPreferredBoost := 0.0
	for _, lw := range a.corpus.Lowering {
		if !loweringMatchesArch(lw.SMArches, arch) {
			continue
		}
		antiInDisasm := disasmUpper != "" && matchesAnySASSToken(disasmUpper, lw.AntiPatternSASS)
		antiInText := matchesAnySASSToken(candTextUpper, lw.AntiPatternSASS)
		prefInDisasm := disasmUpper != "" && matchesAnySASSToken(disasmUpper, lw.PreferredSASS)
		prefInText := matchesAnySASSToken(candTextUpper, lw.PreferredSASS)

		if antiInDisasm {
			loweringDelta -= antiPatternPenalty
			if !seenAnti[lw.ID] {
				seenAnti[lw.ID] = true
				matchedAnti = append(matchedAnti, lw.ID)
			}
			if rootCausePipe == "" && lw.TargetPipe != "" {
				rootCausePipe = lw.TargetPipe
			}
		} else if antiInText {
			if !seenAnti[lw.ID] {
				seenAnti[lw.ID] = true
				matchedAnti = append(matchedAnti, lw.ID)
			}
			if hasMitigation || prefInText || prefInDisasm {
				loweringDelta += mitigationBoost
			} else {
				loweringDelta -= antiPatternPenalty
			}
			if rootCausePipe == "" && lw.TargetPipe != "" {
				rootCausePipe = lw.TargetPipe
			}
		}

		if (prefInDisasm || prefInText) && !antiInDisasm && totalPreferredBoost < maxPreferredBoost {
			boost := preferredBoost
			if totalPreferredBoost+boost > maxPreferredBoost {
				boost = maxPreferredBoost - totalPreferredBoost
			}
			totalPreferredBoost += boost
			loweringDelta += boost
		}
	}

	expectedGain := defaultBaseGain + modelBonus + bestClimbGain + extraClimbGain + loweringDelta
	score := expectedGain / cost

	reasonParts := make([]string, 0, 4)
	if rootCausePipe != "" {
		reasonParts = append(reasonParts, "pipe="+rootCausePipe)
	}
	if len(matchedPairs) > 0 {
		reasonParts = append(reasonParts, fmt.Sprintf("climb_pairs=%d", len(matchedPairs)))
	}
	if len(matchedAnti) > 0 {
		reasonParts = append(reasonParts, fmt.Sprintf("anti_patterns=%d", len(matchedAnti)))
	}
	if len(reasonParts) == 0 {
		reasonParts = append(reasonParts, "default_prior")
	}

	return climb.PriorScore{
		ExpectedGain:        expectedGain,
		Cost:                cost,
		Score:               score,
		RootCausePipe:       rootCausePipe,
		MatchedClimbPairs:   matchedPairs,
		MatchedAntiPatterns: matchedAnti,
		Reason:              strings.Join(reasonParts, " "),
	}, nil
}

func (a *Adapter) Check(ctx context.Context, in climb.StaticCheckInput) (climb.StaticGateResult, error) {
	if err := ctx.Err(); err != nil {
		return climb.StaticGateResult{}, err
	}
	arch := strings.TrimSpace(in.Arch)
	if arch == "" {
		arch = a.arch
	}
	cfg := sassaudit.AuditConfigFromCorpus(a.corpus, arch)
	kernelName := strings.TrimSpace(in.KernelName)
	if kernelName != "" && (in.RegCount > 0 || in.LocalSizeBytes > 0) {
		cfg.Attributes = map[string]sassaudit.KernelAttributes{
			kernelName: {
				RegCount:       in.RegCount,
				LocalSizeBytes: in.LocalSizeBytes,
			},
		}
	}

	if strings.TrimSpace(in.Disasm) != "" {
		report, err := sassaudit.AuditDisasm(in.Disasm, cfg)
		if err != nil {
			return climb.StaticGateResult{}, fmt.Errorf("sassclimb: audit disasm: %w", err)
		}
		findings := make([]string, 0, len(report.Findings))
		for _, f := range report.Findings {
			if f.Waived {
				continue
			}
			findings = append(findings, fmt.Sprintf("[%s] %s kernel=%s op=%s: %s",
				f.Severity, f.RuleID, f.Kernel, f.Opcode, f.Message))
		}
		reason := ""
		if !report.Passed {
			reason = fmt.Sprintf("sassaudit failed: %d error(s), %d warning(s)", report.ErrorCount, report.WarningCount)
		}
		return climb.StaticGateResult{
			Passed:   report.Passed,
			Reason:   reason,
			Findings: findings,
		}, nil
	}

	if kernelName != "" {
		if base, ok := cfg.Baselines[kernelName]; ok {
			var findings []string
			if base.MaxRegs > 0 && in.RegCount > base.MaxRegs {
				findings = append(findings, fmt.Sprintf("[error] %s kernel=%s op=REGCOUNT: register count %d exceeds baseline budget %d",
					sassaudit.RuleRegCountBudget, kernelName, in.RegCount, base.MaxRegs))
			}
			if in.LocalSizeBytes > base.MaxLocalBytes {
				findings = append(findings, fmt.Sprintf("[error] %s kernel=%s op=CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: local memory spill size %d bytes exceeds budget %d bytes",
					sassaudit.RuleZeroLocalSpill, kernelName, in.LocalSizeBytes, base.MaxLocalBytes))
			}
			if len(findings) > 0 {
				return climb.StaticGateResult{
					Passed:   false,
					Reason:   fmt.Sprintf("sassaudit static baseline failed: %d error(s)", len(findings)),
					Findings: findings,
				}, nil
			}
		}
	}

	return climb.StaticGateResult{Passed: true}, nil
}

type corpusWinnerPairSink struct {
	inner *climb.JSONLWinnerPairSink
}

func NewCorpusWinnerPairSink(w io.Writer) climb.WinnerPairSink {
	return &corpusWinnerPairSink{inner: climb.NewJSONLWinnerPairSink(w)}
}

func NewCorpusFileWinnerPairSink(path string) climb.WinnerPairSink {
	return &corpusWinnerPairSink{inner: climb.NewFileWinnerPairSink(path)}
}

func (s *corpusWinnerPairSink) RecordWinnerPair(ctx context.Context, pair climb.WinnerClimbPair) error {
	pair.Schema = sasscorpus.ClimbPairSchema
	if strings.TrimSpace(pair.ID) == "" {
		suffix := strings.TrimSpace(pair.KernelAfter)
		if suffix == "" {
			suffix = "winner"
		}
		pair.ID = "climb:" + suffix
	}
	if strings.TrimSpace(pair.Backend) == "" {
		pair.Backend = "cuda"
	}
	if strings.TrimSpace(pair.TargetArch) == "" {
		pair.TargetArch = DefaultArch
	}
	if strings.TrimSpace(pair.OpFamily) == "" {
		pair.OpFamily = "unknown"
	}
	if strings.TrimSpace(pair.SourceRef) == "" {
		pair.SourceRef = "fak-climb"
	}
	switch strings.ToLower(strings.TrimSpace(pair.ProvenanceTag)) {
	case "measured", "source", "derived":
		pair.ProvenanceTag = strings.ToLower(strings.TrimSpace(pair.ProvenanceTag))
	default:
		if strings.TrimSpace(pair.LessonOrCommit) == "" && strings.TrimSpace(pair.ProvenanceTag) != "" {
			pair.LessonOrCommit = strings.TrimSpace(pair.ProvenanceTag)
		}
		pair.ProvenanceTag = "measured"
	}
	if pair.BeforeSASSOrIR == nil {
		pair.BeforeSASSOrIR = []string{}
	}
	if pair.AfterSASSOrIR == nil {
		pair.AfterSASSOrIR = []string{}
	}
	return s.inner.RecordWinnerPair(ctx, pair)
}

func predictionPipe(pred sassmodel.Prediction) string {
	if pred.DominantPipe != "" {
		return string(pred.DominantPipe)
	}
	if pred.Diagnosis != "" {
		return string(pred.Diagnosis)
	}
	return string(pred.Dominant)
}

func buildCandidateText(cand climb.PriorCandidate) string {
	parts := []string{
		cand.Name,
		cand.Description,
		cand.Hypothesis,
		cand.KernelName,
		cand.OpFamily,
	}
	for k, v := range cand.Config {
		parts = append(parts, k, v)
	}
	return strings.Join(parts, " ")
}

func hasMitigationVerb(lower string) bool {
	for _, v := range []string{
		"eliminate", "eliminat", "remove", "remov", "avoid", "replace", "replac",
		"fix", "without", "zero ", "0 ", "no ", "bypass", "prevent", "reduce", "reduc",
	} {
		if strings.Contains(lower, v) {
			return true
		}
	}
	return false
}

func matchClimbPair(cl sasscorpus.ClimbPairRecord, cand climb.PriorCandidate, candTextLower, candTextUpper, rootCausePipe string) float64 {
	weight := 0.0

	if op := strings.ToLower(strings.TrimSpace(cand.OpFamily)); op != "" {
		clOp := strings.ToLower(strings.TrimSpace(cl.OpFamily))
		if clOp != "" {
			if clOp == op {
				weight += 0.5
			} else if strings.Contains(clOp, op) || strings.Contains(op, clOp) {
				weight += 0.35
			}
		}
	}

	if rootCausePipe != "" && cl.RootCausePipe != "" {
		rp := strings.ToLower(rootCausePipe)
		cp := strings.ToLower(cl.RootCausePipe)
		if strings.Contains(cp, rp) || strings.Contains(rp, cp) {
			weight += 0.8
		}
	}

	if cl.RootCausePipe != "" {
		for _, tok := range splitDistinctiveTokens(cl.RootCausePipe) {
			if strings.Contains(candTextLower, tok) {
				weight += 0.6
				break
			}
		}
	}

	if matchesAnySASSToken(candTextUpper, cl.BeforeSASSOrIR) || matchesAnySASSToken(candTextUpper, cl.AfterSASSOrIR) {
		weight += 0.8
	}

	if cl.KernelBefore != "" && matchesKernelKeyword(candTextLower, cl.KernelBefore) {
		weight += 0.5
	}
	if cl.KernelAfter != "" && matchesKernelKeyword(candTextLower, cl.KernelAfter) {
		weight += 0.5
	}

	if weight > 1.5 {
		weight = 1.5
	}
	return weight
}

func splitDistinctiveTokens(s string) []string {
	parts := strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
		return r == '_' || r == ' ' || r == '/' || r == '-' || r == ',' || r == '(' || r == ')'
	})
	var out []string
	for _, p := range parts {
		if len(p) < 3 {
			continue
		}
		switch p {
		case "pipe", "alu", "unit", "and", "the", "for", "per", "with", "from", "into":
			continue
		}
		out = append(out, p)
		if strings.Contains(p, ".") {
			out = append(out, strings.ReplaceAll(p, ".", "_"))
		}
	}
	return out
}

func matchesKernelKeyword(candTextLower, kernelField string) bool {
	first := strings.ToLower(strings.TrimSpace(kernelField))
	if idx := strings.IndexAny(first, " <(/:"); idx > 0 {
		first = first[:idx]
	}
	return len(first) >= 4 && strings.Contains(candTextLower, first)
}

func parseEmpiricalGain(cl sasscorpus.ClimbPairRecord) float64 {
	note := cl.SpeedupNote
	best := 0.0

	for _, tok := range strings.Fields(note) {
		clean := strings.Trim(tok, "(),;:+")
		lower := strings.ToLower(clean)
		if strings.HasSuffix(lower, "x") && len(lower) > 1 {
			if v, err := strconv.ParseFloat(lower[:len(lower)-1], 64); err == nil && v > 1.0 {
				g := v - 1.0
				if g > best {
					best = g
				}
			}
		} else if strings.HasSuffix(lower, "%") && len(lower) > 1 {
			numStr := strings.TrimPrefix(lower[:len(lower)-1], "-")
			if v, err := strconv.ParseFloat(numStr, 64); err == nil && v > 0 {
				g := v / 100.0
				if g > best {
					best = g
				}
			}
		}
	}

	if best <= 0 {
		if strings.EqualFold(cl.ProvenanceTag, "measured") {
			best = 0.35
		} else {
			best = 0.20
		}
	}
	if best > maxEmpiricalGain {
		best = maxEmpiricalGain
	}
	if strings.EqualFold(cl.ProvenanceTag, "measured") {
		best *= 1.15
	}
	return best
}

func loweringMatchesArch(smArches []string, arch string) bool {
	if len(smArches) == 0 {
		return true
	}
	norm := strings.ToLower(strings.TrimSpace(arch))
	if !strings.HasPrefix(norm, "sm_") {
		return true
	}
	base := stripSMArchSuffix(norm)
	for _, a := range smArches {
		la := strings.ToLower(strings.TrimSpace(a))
		if la == norm || stripSMArchSuffix(la) == base {
			return true
		}
	}
	return false
}

func stripSMArchSuffix(arch string) string {
	if !strings.HasPrefix(arch, "sm_") {
		return arch
	}
	rest := arch[3:]
	end := len(rest)
	for end > 0 && (rest[end-1] < '0' || rest[end-1] > '9') {
		end--
	}
	if end == 0 {
		return arch
	}
	return "sm_" + rest[:end]
}

func matchesAnySASSToken(upperText string, patterns []string) bool {
	if upperText == "" || len(patterns) == 0 {
		return false
	}
	for _, raw := range patterns {
		tok := extractSASSToken(raw)
		if tok == "" {
			continue
		}
		if containsOpcodeToken(upperText, tok) {
			return true
		}
		if strings.Contains(tok, ".") {
			if containsSnakeToken(upperText, strings.ReplaceAll(tok, ".", "_")) {
				return true
			}
		}
	}
	return false
}

func extractSASSToken(raw string) string {
	s := strings.ToUpper(strings.TrimSpace(raw))
	if s == "" {
		return ""
	}
	fields := strings.Fields(s)
	if len(fields) == 0 {
		return ""
	}
	tok := strings.Trim(fields[0], "(),;:")
	if len(tok) < 3 {
		return ""
	}
	hasAlpha := false
	for i := 0; i < len(tok); i++ {
		c := tok[i]
		if c >= 'A' && c <= 'Z' {
			hasAlpha = true
		}
		if !((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_') {
			return ""
		}
	}
	if !hasAlpha {
		return ""
	}
	switch tok {
	case "BYTES", "SCALAR", "MANUAL", "UNINTENDED", "UNRECONVERGED", "REDUNDANT", "SPURIOUS", "SINGLE", "DEFAULT", "SHARED":
		return ""
	}
	return tok
}

func containsOpcodeToken(upperText, opcode string) bool {
	start := 0
	for {
		idx := strings.Index(upperText[start:], opcode)
		if idx < 0 {
			return false
		}
		pos := start + idx
		end := pos + len(opcode)
		leftOK := pos == 0 || !isOpcodeChar(upperText[pos-1])
		rightOK := end == len(upperText) || !isOpcodeChar(upperText[end])
		if leftOK && rightOK {
			return true
		}
		start = pos + 1
	}
}

func isOpcodeChar(b byte) bool {
	return (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_' || b == '.'
}

func containsSnakeToken(upperText, token string) bool {
	start := 0
	for {
		idx := strings.Index(upperText[start:], token)
		if idx < 0 {
			return false
		}
		pos := start + idx
		end := pos + len(token)
		leftOK := pos == 0 || !isAlphaNum(upperText[pos-1])
		rightOK := end == len(upperText) || !isAlphaNum(upperText[end])
		if leftOK && rightOK {
			return true
		}
		start = pos + 1
	}
}

func isAlphaNum(b byte) bool {
	return (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}
