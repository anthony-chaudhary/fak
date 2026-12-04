package gateway

import (
	"fmt"
	"net/http"
)

// Adapted from SGLang's sampling-parameter normalization at
// Licensed under the Apache License, Version 2.0
// (https://www.apache.org/licenses/LICENSE-2.0). License and notices:
// THIRD_PARTY_NOTICES.md ("SGLang"). The Go cardinality adaptation does not
// port stop-regex limits; the separate literal byte policy below is local.
const maxStopSequences = 32

// maxStopSequenceBytes is Fak's explicit local policy from #12406. SGLang's
// referenced PR bounds stop-regex bytes, not literal-stop bytes; this is not a
// claim of upstream literal-stop behavior.
const maxStopSequenceBytes = 256

// rejectStopLimits runs before dispatch and streaming headers on each generation
// wire accepting stop strings. Count entries without filtering or deduplicating,
// then measure decoded string bytes (not runes or JSON-escaped wire bytes).
// Accepted requests retain exact stop bytes, ordering and semantics.
// #12406 remains partial: guided regexes are not bounded here.
func rejectStopLimits(w http.ResponseWriter, stops []string) bool {
	if err := ValidateStopLimits(stops); err != nil {
		writeErrCode(w, http.StatusBadRequest, "parameter_out_of_range", err.Error())
		return true
	}
	return false
}

// ValidateStopLimits checks the count and decoded byte length of stop strings.
func ValidateStopLimits(stops []string) error {
	if len(stops) > maxStopSequences {
		return fmt.Errorf("at most %d stop strings are allowed, got %d", maxStopSequences, len(stops))
	}
	for i, stop := range stops {
		if len(stop) > maxStopSequenceBytes {
			return fmt.Errorf("stop string %d is %d bytes, over the %d-byte limit", i, len(stop), maxStopSequenceBytes)
		}
	}
	return nil
}
