package epistemicscore

import (
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

const (
	DefectUngroundedMultiplier  = "UNGROUNDED_MULTIPLIER_CLAIM"
	DefectMissingPhysicsCeiling = "MISSING_PHYSICS_CEILING"
	DefectMissingNominalRef     = "MISSING_NOMINAL_REF"
	DefectMissingPerfRegime     = "MISSING_PERF_REGIME"
	DefectSubNominalUnmarked    = "SUB_NOMINAL_REGIME_UNMARKED"
)

var (
	reMultiplier2xPlus      = regexp.MustCompile(`(?i)(?:^|[^0-9a-z_.])([2-9]|\d{2,})(?:\.\d+)?\s*(?:×|x\b)`)
	reHighNativeMultiplier  = regexp.MustCompile(`(?i)(?:^|[^0-9a-z_.])([5-9]|\d{2,})(?:\.\d+)?\s*(?:×|x\b)`)
	reNativePerfPhaseCue    = regexp.MustCompile(`(?i)\b(?:prefill|decode|pp\d+|tg\d+|tok/s)\b`)
	reLeadingFloat          = regexp.MustCompile(`^\s*~?([0-9]+(?:\.[0-9]+)?)`)
	reMarkdownTableKV       = regexp.MustCompile(`^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|`)
	reColonKV               = regexp.MustCompile(`^\s*(?:[-*]\s+)?(?:\*\*|` + "`" + `)?([A-Za-z][A-Za-z0-9_ -]{1,48})(?:\*\*|` + "`" + `)?\s*[:=]\s*(.+?)\s*$`)
	validPerfRegimeTokens   = []string{"EARLY_BRINGUP", "SUB_NOMINAL", "APPROACHING_NOMINAL", "NOMINAL", "NEAR_ROOFLINE", "EXCEEDS_PHYSICS_CEILING"}
	physicsCeilingFieldKeys = []string{
		"physics_ceiling", "physics_ceiling_tok_s", "roofline_tok_s",
		"roofline_attainment_pct", "physics_attainment_pct",
		"decode_physics_ceiling_tok_s", "decode_roofline_attainment_pct",
		"prefill_physics_ceiling_tok_s", "prefill_roofline_attainment_pct",
	}
	nominalRefFieldKeys = []string{
		"nominal_ref", "nominal_ref_tok_s", "nominal_tok_s",
		"oss_baseline", "nominal_attainment_pct",
		"decode_nominal_ref_tok_s", "decode_nominal_attainment_pct",
		"prefill_nominal_ref_tok_s", "prefill_nominal_attainment_pct",
	}
)

func CheckPhysicsAndNominalGrounding(relPath, content string) []string {
	rel := filepath.ToSlash(strings.TrimSpace(relPath))
	if path.Base(rel) != "RESULTS.md" || !strings.Contains(content, "[HW-WITNESSED]") {
		return nil
	}

	fields := parseReceiptFields(content)
	hasPhysics := hasValidAnchorOrNA(fields, physicsCeilingFieldKeys...)
	hasNominal := hasValidAnchorOrNA(fields, nominalRefFieldKeys...)
	hasRegime := hasPerfRegimeLabel(fields, content)

	var defects []string
	if hasMultiplier(content, reMultiplier2xPlus) && (!hasPhysics || !hasNominal || !hasRegime) {
		var missing []string
		if !hasPhysics {
			missing = append(missing, "physics_ceiling")
		}
		if !hasNominal {
			missing = append(missing, "nominal_ref")
		}
		if !hasRegime {
			missing = append(missing, "perf_regime")
		}
		defects = append(defects, fmt.Sprintf("%s: %s: relative multiplier missing %s", rel, DefectUngroundedMultiplier, strings.Join(missing, ", ")))
	}
	if !hasPhysics {
		defects = append(defects, fmt.Sprintf("%s: %s: missing physics_ceiling_tok_s or roofline_attainment_pct (or N/A (<reason>))", rel, DefectMissingPhysicsCeiling))
	}
	if !hasNominal {
		defects = append(defects, fmt.Sprintf("%s: %s: missing nominal_ref_tok_s or oss_baseline (or N/A (<reason>))", rel, DefectMissingNominalRef))
	}
	if !hasRegime {
		defects = append(defects, fmt.Sprintf("%s: %s: missing explicit perf_regime classification (EARLY_BRINGUP|SUB_NOMINAL|APPROACHING_NOMINAL|NOMINAL|NEAR_ROOFLINE|EXCEEDS_PHYSICS_CEILING)", rel, DefectMissingPerfRegime))
	}
	if isSubNominalFields(fields) && !hasSubNominalLabel(fields, content) {
		defects = append(defects, fmt.Sprintf("%s: %s: attainment below 35%% physics or 50%% nominal without EARLY_BRINGUP or SUB_NOMINAL regime label", rel, DefectSubNominalUnmarked))
	}
	return defects
}

func hasMultiplier(text string, re *regexp.Regexp) bool {
	for _, loc := range re.FindAllStringIndex(text, -1) {
		rest := strings.TrimLeft(text[loc[1]:], " \t")
		if len(rest) > 0 && rest[0] >= '0' && rest[0] <= '9' {
			continue
		}
		return true
	}
	return false
}

func checkLineMultiplierGrounding(rel string, lineNo int, trimmed, low string) string {
	isHWWitnessed := strings.Contains(trimmed, "[HW-WITNESSED]")
	isHighNative := hasMultiplier(trimmed, reHighNativeMultiplier) && reNativePerfPhaseCue.MatchString(trimmed) &&
		(strings.Contains(low, "speedup") || strings.Contains(low, "faster") || strings.Contains(low, "gain") || strings.Contains(low, "prefill") || strings.Contains(low, "decode"))
	if !(isHWWitnessed && hasMultiplier(trimmed, reMultiplier2xPlus)) && !isHighNative {
		return ""
	}
	if strings.Contains(low, "vs naive") || strings.Contains(low, "vs cpu") ||
		strings.Contains(low, "radixattention") || strings.Contains(low, "prefix reuse") ||
		strings.Contains(low, "cache reuse") || strings.Contains(low, "session value-add") ||
		strings.Contains(low, "spawned") || strings.Contains(low, "not wall-clock") ||
		strings.Contains(low, "no gpu") || strings.Contains(low, "verify-pass") ||
		strings.Contains(low, "prefill-token ratio") || strings.Contains(low, "prefill_tokens") ||
		strings.Contains(low, "a_over_c") || strings.Contains(low, "a/c") ||
		strings.Contains(low, "cpu lead") || strings.Contains(low, "cpu wins") ||
		strings.Contains(low, "slower than") || strings.Contains(low, "the gpu") {
		return ""
	}

	hasPhysics := strings.Contains(low, "physics_ceiling") || strings.Contains(low, "roofline") || strings.Contains(low, "% physics") || strings.Contains(low, "% of physics")
	hasNominal := strings.Contains(low, "nominal_ref") || strings.Contains(low, "nominal_attainment") || strings.Contains(low, "% nominal") || strings.Contains(low, "% of nominal") || strings.Contains(low, "oss_baseline")
	hasRegime := hasPerfRegimeToken(trimmed)
	if hasPhysics && hasNominal && hasRegime {
		return ""
	}

	var missing []string
	if !hasPhysics {
		missing = append(missing, "physics_ceiling")
	}
	if !hasNominal {
		missing = append(missing, "nominal_ref")
	}
	if !hasRegime {
		missing = append(missing, "perf_regime")
	}
	return fmt.Sprintf("%s:%d: %s: high-multiplier native perf claim missing %s", rel, lineNo, DefectUngroundedMultiplier, strings.Join(missing, ", "))
}

func collectHWResultsDocs(root string) []string {
	benchDir := filepath.Join(root, "docs", "benchmarks")
	if _, err := os.Stat(benchDir); err != nil {
		return nil
	}
	var out []string
	_ = filepath.WalkDir(benchDir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == ".worktrees" {
				return filepath.SkipDir
			}
			return nil
		}
		if d.Name() == "RESULTS.md" {
			if rel, relErr := filepath.Rel(root, p); relErr == nil {
				out = append(out, filepath.ToSlash(rel))
			}
		}
		return nil
	})
	sort.Strings(out)
	return out
}

func parseReceiptFields(content string) map[string]string {
	fields := map[string]string{}
	for _, raw := range strings.Split(content, "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if m := reMarkdownTableKV.FindStringSubmatch(line); m != nil {
			k := normalizeFieldKey(m[1])
			v := cleanFieldValue(m[2])
			if k != "" && v != "" && !strings.HasPrefix(k, "-") && !strings.HasPrefix(v, "-") {
				if _, exists := fields[k]; !exists {
					fields[k] = v
				}
			}
			continue
		}
		if m := reColonKV.FindStringSubmatch(line); m != nil {
			k := normalizeFieldKey(m[1])
			v := cleanFieldValue(m[2])
			if k != "" && v != "" {
				if _, exists := fields[k]; !exists {
					fields[k] = v
				}
			}
		}
	}
	return fields
}

func normalizeFieldKey(raw string) string {
	s := strings.TrimSpace(strings.Trim(raw, "*` "))
	s = strings.ToLower(s)
	s = strings.ReplaceAll(s, "-", "_")
	s = strings.ReplaceAll(s, " ", "_")
	return s
}

func cleanFieldValue(raw string) string {
	s := strings.TrimSpace(raw)
	s = strings.Trim(s, "`")
	return strings.TrimSpace(s)
}

func hasValidAnchorOrNA(fields map[string]string, keys ...string) bool {
	val := ""
	for _, k := range keys {
		if v := strings.TrimSpace(fields[k]); v != "" {
			val = v
			break
		}
	}
	if val == "" {
		return false
	}
	low := strings.ToLower(val)
	if strings.HasPrefix(low, "n/a") {
		rest := strings.TrimSpace(val[3:])
		if !strings.HasPrefix(rest, "(") {
			return false
		}
		closeIdx := strings.IndexByte(rest, ')')
		if closeIdx <= 1 {
			return false
		}
		return strings.TrimSpace(rest[1:closeIdx]) != ""
	}
	return true
}

func hasPerfRegimeToken(text string) bool {
	upper := strings.ToUpper(text)
	for _, tok := range validPerfRegimeTokens {
		if strings.Contains(upper, tok) {
			return true
		}
	}
	return false
}

func hasPerfRegimeLabel(fields map[string]string, content string) bool {
	for _, k := range []string{"perf_regime", "regime"} {
		if v := strings.TrimSpace(fields[k]); v != "" && hasPerfRegimeToken(v) {
			return true
		}
	}
	return hasPerfRegimeToken(content)
}

func hasSubNominalLabel(fields map[string]string, content string) bool {
	for _, k := range []string{"perf_regime", "regime"} {
		up := strings.ToUpper(fields[k])
		if strings.Contains(up, "EARLY_BRINGUP") || strings.Contains(up, "SUB_NOMINAL") {
			return true
		}
	}
	up := strings.ToUpper(content)
	return strings.Contains(up, "EARLY_BRINGUP") || strings.Contains(up, "SUB_NOMINAL")
}

func isSubNominalFields(fields map[string]string) bool {
	for _, k := range []string{"roofline_attainment_pct", "physics_attainment_pct", "decode_roofline_attainment_pct", "prefill_roofline_attainment_pct"} {
		if pct, ok := parseLeadingFloat(fields[k]); ok && pct < 35.0 {
			return true
		}
	}
	for _, k := range []string{"nominal_attainment_pct", "decode_nominal_attainment_pct", "prefill_nominal_attainment_pct"} {
		if pct, ok := parseLeadingFloat(fields[k]); ok && pct < 50.0 {
			return true
		}
	}
	return false
}

func parseLeadingFloat(raw string) (float64, bool) {
	m := reLeadingFloat.FindStringSubmatch(raw)
	if m == nil {
		return 0, false
	}
	v, err := strconv.ParseFloat(m[1], 64)
	if err != nil {
		return 0, false
	}
	return v, true
}
