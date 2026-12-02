package agent

import (
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
)

// v41CoalesceGapCap bounds the opt-in V4.1 batching window. A larger window
// would add queueing latency to every V4.1 decode step.
const v41CoalesceGapCap = 25 * time.Millisecond

// v41CoalesceGapFromEnv reads FAK_V41_COALESCE_GAP_MS for the V4.1 coordinator
// only. Unset, zero, or invalid values keep the default of 0 (Gosched only, no
// batching window). Positive values are capped at v41CoalesceGapCap.
func v41CoalesceGapFromEnv() time.Duration {
	raw := strings.TrimSpace(os.Getenv("FAK_V41_COALESCE_GAP_MS"))
	if raw == "" {
		return 0
	}
	ms, err := strconv.Atoi(raw)
	if err != nil || ms <= 0 {
		return 0
	}
	gap := time.Duration(ms) * time.Millisecond
	if gap > v41CoalesceGapCap {
		gap = v41CoalesceGapCap
	}
	return gap
}

// cohortWaitBurst is the admission window seam. Production uses cohortbatch.WaitBurst;
// tests substitute it to observe the configured gap without sleeping.
var cohortWaitBurst = cohortbatch.WaitBurst
