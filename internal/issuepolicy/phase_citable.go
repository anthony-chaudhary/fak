package issuepolicy

import (
	"regexp"
	"strings"
)

// PhaseCitable guards the compute-claim ladder row 2 (prefill phase / decode
// phase): a throughput figure measured in one phase must not be cited as the
// other phase or as end-to-end agentic throughput. See
// docs/serving/COMPUTE-CLAIM-TAXONOMY.md ("Citing phase-tagged throughput").

var (
	phaseTokPerSec = regexp.MustCompile(`(?i)\b\d+(?:\.\d+)?\s*(?:tok(?:en)?s?\s*(?:/|per)\s*s(?:ec(?:ond)?)?)\b`)
	phasePrefill   = regexp.MustCompile(`(?i)\bprefill|prompt[- ]ingest|prompt[- ]processing|n_gen\s*=\s*0\b`)
	phaseDecodeish = regexp.MustCompile(`(?i)\bdecode\b|\bgeneration\b|\bagentic\b|\bend[- ]to[- ]end\b|\be2e\b|\bserving throughput\b`)
)

// PhaseCitable reports whether a throughput citation is phase-honest. A
// sentence with a tok/s figure must name its phase (prefill or decode); a
// sentence that ties a prefill-labelled figure to decode, agentic or
// end-to-end throughput is refused unless it explicitly disclaims the
// conflation ("not decode", "not agentic", ...). The reason is empty on pass.
func PhaseCitable(citation string) (bool, string) {
	for _, s := range splitPhaseSentences(citation) {
		if !phaseTokPerSec.MatchString(s) {
			continue
		}
		prefill := phasePrefill.MatchString(s)
		decodeish := phaseDecodeish.MatchString(s)
		switch {
		case !prefill && !decodeish:
			return false, "UNTAGGED_PHASE: tok/s figure names neither prefill nor decode: " + strings.TrimSpace(s)
		case prefill && decodeish && !phaseDisclaims(s):
			return false, "PREFILL_AS_DECODE: prefill figure cited as decode/agentic/end-to-end throughput: " + strings.TrimSpace(s)
		}
	}
	return true, ""
}

var phaseDisclaimer = regexp.MustCompile(`(?i)\bnot\b[^.;]{0,40}\b(decode|agentic|end[- ]to[- ]end|e2e|generation)\b|\bdoes not measure\b|\bn_gen\s*=\s*0\b`)

func phaseDisclaims(s string) bool { return phaseDisclaimer.MatchString(s) }

func splitPhaseSentences(text string) []string {
	return strings.FieldsFunc(text, func(r rune) bool { return r == '\n' || r == ';' })
}
