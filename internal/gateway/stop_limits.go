package gateway

import (
	"fmt"
	"net/http"
)

const maxStopSequences = 32

const maxStopSequenceBytes = 256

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
